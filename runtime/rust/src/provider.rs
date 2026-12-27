use std::env;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::config::{ModelBinding, PrivacyMode, RuntimeConfig};

const NVIDIA_DEFAULT_URL: &str = "https://integrate.api.nvidia.com/v1";
const OPENAI_DEFAULT_URL: &str = "https://api.openai.com/v1";
const ANTHROPIC_DEFAULT_URL: &str = "https://api.anthropic.com";
const GEMINI_OPENAI_URL: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
const DEEPSEEK_DEFAULT_URL: &str = "https://api.deepseek.com";
const MAX_SERVICE_UNAVAILABLE_RETRIES: usize = 2;

#[derive(Clone, Debug, Serialize)]
pub struct ModelReply {
    pub model_id: String,
    pub content: String,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub finish_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct ModelClient {
    binding: ModelBinding,
    api_key: Option<Zeroizing<String>>,
}

impl ModelClient {
    pub fn from_env(config: &RuntimeConfig) -> Result<Self> {
        ensure!(
            config.privacy_mode == PrivacyMode::RemoteAllowed
                || config
                    .model
                    .as_ref()
                    .is_some_and(|model| model.provider == "local"),
            "a remote model is blocked by BRAIN_PRIVACY_MODE=local_only"
        );
        let binding = config
            .model
            .clone()
            .context("no language model is configured")?;
        Self::new(binding)
    }

    pub fn new(binding: ModelBinding) -> Result<Self> {
        ensure!(
            matches!(
                binding.provider.as_str(),
                "nvidia"
                    | "openai"
                    | "anthropic"
                    | "gemini"
                    | "deepseek"
                    | "openai_compatible"
                    | "local"
            ),
            "unsupported language model provider"
        );
        let api_key = if binding.provider == "local" {
            None
        } else {
            env::var("BRAIN_MODEL_API_KEY")
                .ok()
                .filter(|key| !key.is_empty())
                .map(Zeroizing::new)
        };
        if binding.provider != "local" && api_key.is_none() {
            bail!("BRAIN_MODEL_API_KEY is required for this provider");
        }
        let base_url = binding
            .base_url
            .as_deref()
            .unwrap_or(match binding.provider.as_str() {
                "nvidia" => NVIDIA_DEFAULT_URL,
                "openai" => OPENAI_DEFAULT_URL,
                "anthropic" => ANTHROPIC_DEFAULT_URL,
                "gemini" => GEMINI_OPENAI_URL,
                "deepseek" => DEEPSEEK_DEFAULT_URL,
                _ => "",
            });
        validate_endpoint(&binding.provider, base_url)?;
        Ok(Self { binding, api_key })
    }

    pub fn model_id(&self) -> &str {
        &self.binding.model_id
    }

    pub fn provider(&self) -> &str {
        &self.binding.provider
    }

    pub fn developer(&self) -> Option<&str> {
        self.binding.developer.as_deref()
    }

    pub fn complete(&self, messages: &[ChatMessage], max_tokens: u32) -> Result<ModelReply> {
        ensure!(
            max_tokens > 0 && max_tokens <= 4096,
            "max_tokens must be between 1 and 4096"
        );
        ensure!(
            !messages.is_empty(),
            "model request needs at least one message"
        );
        if self.binding.provider == "anthropic" {
            return self.complete_anthropic(messages, max_tokens);
        }
        let base_url = self
            .binding
            .base_url
            .as_deref()
            .unwrap_or(match self.binding.provider.as_str() {
                "nvidia" => NVIDIA_DEFAULT_URL,
                "openai" => OPENAI_DEFAULT_URL,
                "gemini" => GEMINI_OPENAI_URL,
                "deepseek" => DEEPSEEK_DEFAULT_URL,
                _ => "",
            })
            .trim_end_matches('/');
        let endpoint = format!("{base_url}/chat/completions");
        let body = json!({
            "model": self.binding.model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "stream": false
        });
        let api_key = self.api_key.as_ref().map(|key| key.as_str()).unwrap_or("");
        let payload = send_chat_request(&endpoint, api_key, &body)?;
        let choice = payload["choices"]
            .get(0)
            .context("configured model returned no choices")?;
        let content = choice["message"]["content"]
            .as_str()
            .context("configured model returned no text content")?
            .to_string();
        let model_id = payload["model"]
            .as_str()
            .unwrap_or(&self.binding.model_id)
            .to_string();
        Ok(ModelReply {
            model_id,
            content,
            prompt_tokens: payload["usage"]["prompt_tokens"].as_u64(),
            completion_tokens: payload["usage"]["completion_tokens"].as_u64(),
            total_tokens: payload["usage"]["total_tokens"].as_u64(),
            finish_reason: choice["finish_reason"].as_str().map(str::to_string),
        })
    }

    fn complete_anthropic(&self, messages: &[ChatMessage], max_tokens: u32) -> Result<ModelReply> {
        let base_url = self
            .binding
            .base_url
            .as_deref()
            .unwrap_or(ANTHROPIC_DEFAULT_URL)
            .trim_end_matches('/');
        let system = messages
            .iter()
            .filter(|message| message.role == "system")
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let conversation = messages
            .iter()
            .filter(|message| message.role != "system")
            .map(|message| {
                ensure!(
                    message.role == "user" || message.role == "assistant",
                    "Claude Messages API only accepts user and assistant conversation roles"
                );
                Ok(json!({"role": message.role, "content": message.content}))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            conversation.iter().any(|message| message["role"] == "user"),
            "Claude Messages API request needs a user message"
        );
        let mut body = json!({
            "model": self.binding.model_id,
            "max_tokens": max_tokens,
            "messages": conversation,
        });
        if !system.is_empty() {
            body["system"] = json!(system);
        }
        let api_key = self.api_key.as_ref().map(|key| key.as_str()).unwrap_or("");
        let payload = send_anthropic_request(&format!("{base_url}/v1/messages"), api_key, &body)?;
        let text = payload["content"]
            .as_array()
            .context("Claude response returned no content blocks")?
            .iter()
            .filter(|block| block["type"] == "text")
            .filter_map(|block| block["text"].as_str())
            .collect::<Vec<_>>()
            .join("");
        ensure!(!text.is_empty(), "Claude response returned no text content");
        let prompt_tokens = payload["usage"]["input_tokens"].as_u64();
        let completion_tokens = payload["usage"]["output_tokens"].as_u64();
        Ok(ModelReply {
            model_id: payload["model"]
                .as_str()
                .unwrap_or(&self.binding.model_id)
                .to_string(),
            content: text,
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens
                .zip(completion_tokens)
                .map(|(input, output)| input + output),
            finish_reason: payload["stop_reason"].as_str().map(str::to_string),
        })
    }
}

fn send_chat_request(endpoint: &str, api_key: &str, body: &Value) -> Result<Value> {
    let mut retries = 0;
    loop {
        let mut request = ureq::post(endpoint).header("Accept", "application/json");
        if !api_key.is_empty() {
            request = request.header("Authorization", &format!("Bearer {api_key}"));
        }
        let result = request.send_json(body.clone());
        match result {
            Ok(response) => {
                return response
                    .into_body()
                    .read_json()
                    .context("configured model returned invalid JSON");
            }
            Err(error @ ureq::Error::StatusCode(503))
                if retries < MAX_SERVICE_UNAVAILABLE_RETRIES =>
            {
                let delay_ms = 500u64 * (1u64 << retries);
                retries += 1;
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                drop(error);
            }
            Err(error) => return Err(provider_request_error(error)),
        }
    }
}

fn send_anthropic_request(endpoint: &str, api_key: &str, body: &Value) -> Result<Value> {
    ensure!(
        !api_key.is_empty(),
        "BRAIN_MODEL_API_KEY is required for Claude"
    );
    match ureq::post(endpoint)
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .header("Accept", "application/json")
        .send_json(body.clone())
    {
        Ok(response) => response
            .into_body()
            .read_json()
            .context("Claude Messages API returned invalid JSON"),
        Err(error) => Err(provider_request_error(error)),
    }
}

fn provider_request_error(error: ureq::Error) -> anyhow::Error {
    match error {
        ureq::Error::StatusCode(status) => anyhow::anyhow!(
            "configured model request failed with HTTP status {status}; response body and credentials were suppressed"
        ),
        _ => anyhow::anyhow!(
            "configured model transport failed; response details and credentials were suppressed"
        ),
    }
}

fn validate_endpoint(provider: &str, endpoint: &str) -> Result<()> {
    ensure!(
        !endpoint.is_empty(),
        "BRAIN_MODEL_BASE_URL is required for the selected provider"
    );
    if provider == "nvidia" {
        ensure!(
            endpoint.trim_end_matches('/') == NVIDIA_DEFAULT_URL,
            "NVIDIA provider must use the official integrate.api.nvidia.com endpoint"
        );
        return Ok(());
    }
    let is_https = endpoint.starts_with("https://");
    let is_local = is_loopback_endpoint(endpoint);
    if provider == "local" {
        ensure!(
            endpoint.starts_with("http://") && is_local,
            "local model endpoint must use loopback HTTP"
        );
        return Ok(());
    }
    ensure!(
        is_https || is_local,
        "model endpoint must use HTTPS, except for a loopback local model"
    );
    Ok(())
}

fn is_loopback_endpoint(endpoint: &str) -> bool {
    let Some((scheme, authority_and_path)) = endpoint.split_once("://") else {
        return false;
    };
    if !matches!(scheme, "http" | "https") {
        return false;
    }
    let authority = authority_and_path
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        let Some((host, _)) = bracketed.split_once(']') else {
            return false;
        };
        host
    } else {
        authority.split(':').next().unwrap_or_default()
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_provider_endpoint_rejects_plain_http() {
        let result = validate_endpoint("openai_compatible", "http://model.example/v1");
        assert!(result.is_err());
    }

    #[test]
    fn local_loopback_endpoint_is_accepted() -> Result<()> {
        validate_endpoint("openai_compatible", "http://127.0.0.1:11434/v1")
    }

    #[test]
    fn supported_provider_defaults_are_secure_and_local_is_loopback_only() -> Result<()> {
        validate_endpoint("anthropic", ANTHROPIC_DEFAULT_URL)?;
        validate_endpoint("gemini", GEMINI_OPENAI_URL)?;
        validate_endpoint("deepseek", DEEPSEEK_DEFAULT_URL)?;
        validate_endpoint("openai", OPENAI_DEFAULT_URL)?;
        validate_endpoint("local", "http://127.0.0.1:1234/v1")?;
        validate_endpoint("local", "http://[::1]:1234/v1")?;
        assert!(validate_endpoint("local", "https://model.example/v1").is_err());
        assert!(validate_endpoint("local", "http://localhost.attacker/v1").is_err());
        assert!(validate_endpoint("local", "http://127.0.0.1.attacker/v1").is_err());
        Ok(())
    }

    #[test]
    fn local_model_client_uses_openai_compatible_loopback_without_forwarding_a_key() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let base_url = format!("http://{}/v1", listener.local_addr()?);
        let server = std::thread::spawn(move || -> std::io::Result<String> {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(std::time::Duration::from_secs(2)))?;
            let mut request = Vec::new();
            loop {
                let mut chunk = [0; 1024];
                let read = stream.read(&mut chunk)?;
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&chunk[..read]);
                if let Some(headers_end) = request
                    .windows(4)
                    .position(|window| window == b"\r\n\r\n")
                    .map(|position| position + 4)
                {
                    let headers = String::from_utf8_lossy(&request[..headers_end]);
                    let body_len = headers
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|value| value.trim().to_string())
                        })
                        .and_then(|value| value.parse::<usize>().ok())
                        .unwrap_or(0);
                    if request.len() >= headers_end + body_len {
                        break;
                    }
                }
            }
            let request_text = String::from_utf8_lossy(&request).to_string();
            let body = r#"{"model":"mock-local","choices":[{"message":{"content":"local text"}}],"usage":{"prompt_tokens":8,"completion_tokens":2}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes())?;
            stream.flush()?;
            Ok(request_text)
        });

        let client = ModelClient::new(ModelBinding {
            provider: "local".into(),
            model_id: "mock-local".into(),
            developer: None,
            base_url: Some(base_url),
            api_key_configured: false,
        })?;
        let reply = client.complete(
            &[ChatMessage {
                role: "user".into(),
                content: "hello".into(),
            }],
            64,
        )?;
        assert_eq!(reply.content, "local text");
        assert_eq!(reply.model_id, "mock-local");
        let request = server.join().expect("mock local model server")?;
        assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(!request.to_ascii_lowercase().contains("authorization:"));
        Ok(())
    }

    #[test]
    fn provider_http_error_reports_status_without_response_body() {
        let message = provider_request_error(ureq::Error::StatusCode(429)).to_string();
        assert!(message.contains("HTTP status 429"));
        assert!(message.contains("response body and credentials were suppressed"));
    }

    #[test]
    fn retries_temporary_service_unavailable_once_before_success() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let endpoint = format!("http://{}/chat/completions", listener.local_addr()?);
        let server = std::thread::spawn(move || -> std::io::Result<usize> {
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept()?;
                stream.set_read_timeout(Some(std::time::Duration::from_secs(2)))?;
                let mut request = Vec::new();
                loop {
                    let mut chunk = [0; 1024];
                    let read = stream.read(&mut chunk)?;
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&chunk[..read]);
                    if let Some(headers_end) = request
                        .windows(4)
                        .position(|window| window == b"\r\n\r\n")
                        .map(|position| position + 4)
                    {
                        let headers = String::from_utf8_lossy(&request[..headers_end]);
                        let body_len = headers
                            .lines()
                            .find_map(|line| {
                                line.strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                            })
                            .and_then(|value| value.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        if request.len() >= headers_end + body_len {
                            break;
                        }
                    }
                }
                let body = if attempt == 0 {
                    String::new()
                } else {
                    r#"{"model":"synthetic","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#.into()
                };
                let status = if attempt == 0 {
                    "503 Service Unavailable"
                } else {
                    "200 OK"
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes())?;
                stream.flush()?;
            }
            Ok(2)
        });

        let payload = send_chat_request(&endpoint, "test-only", &json!({"messages": []}))?;
        assert_eq!(payload["choices"][0]["message"]["content"], "ok");
        assert_eq!(server.join().expect("mock server thread")?, 2);
        Ok(())
    }

    #[test]
    fn anthropic_messages_request_uses_native_headers_and_returns_text() -> Result<()> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let endpoint = format!("http://{}/v1/messages", listener.local_addr()?);
        let server = std::thread::spawn(move || -> std::io::Result<String> {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(std::time::Duration::from_secs(2)))?;
            let mut request = Vec::new();
            loop {
                let mut chunk = [0; 1024];
                let read = stream.read(&mut chunk)?;
                if read == 0 {
                    break;
                }
                request.extend_from_slice(&chunk[..read]);
                if let Some(headers_end) = request
                    .windows(4)
                    .position(|window| window == b"\r\n\r\n")
                    .map(|position| position + 4)
                {
                    let headers = String::from_utf8_lossy(&request[..headers_end]);
                    let body_len = headers
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|value| value.trim().to_string())
                        })
                        .and_then(|value| value.parse::<usize>().ok())
                        .unwrap_or(0);
                    if request.len() >= headers_end + body_len {
                        break;
                    }
                }
            }
            let request_text = String::from_utf8_lossy(&request).to_string();
            let body = r#"{"id":"msg-test","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"model":"claude-test","usage":{"input_tokens":3,"output_tokens":2}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes())?;
            stream.flush()?;
            Ok(request_text)
        });

        let payload = send_anthropic_request(
            &endpoint,
            "test-key",
            &json!({"model":"claude-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}),
        )?;
        assert_eq!(payload["content"][0]["text"], "ok");
        let request = server.join().expect("mock provider server")?;
        assert!(request.starts_with("POST /v1/messages HTTP/1.1"));
        assert!(request.to_ascii_lowercase().contains("x-api-key: test-key"));
        assert!(
            request
                .to_ascii_lowercase()
                .contains("anthropic-version: 2023-06-01")
        );
        assert!(
            !request
                .to_ascii_lowercase()
                .contains("authorization: bearer")
        );
        Ok(())
    }
}
