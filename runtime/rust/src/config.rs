use std::env;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct RuntimeConfig {
    pub environment_id: String,
    pub database_path: PathBuf,
    pub embedding_model_dir: PathBuf,
    pub privacy_mode: PrivacyMode,
    pub chat_memory_mode: ChatMemoryMode,
    pub task_memory_mode: TaskMemoryMode,
    pub model: Option<ModelBinding>,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyMode {
    LocalOnly,
    RemoteAllowed,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ChatMemoryMode {
    Off,
    UserEpisodes,
}

impl ChatMemoryMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::UserEpisodes => "user_episodes",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "off" => Ok(Self::Off),
            "user_episodes" => Ok(Self::UserEpisodes),
            _ => bail!("BRAIN_CHAT_MEMORY_MODE must be off or user_episodes, got {value}"),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskMemoryMode {
    Off,
    HostEvents,
}

impl TaskMemoryMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::HostEvents => "host_events",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "off" => Ok(Self::Off),
            "host_events" => Ok(Self::HostEvents),
            _ => bail!("BRAIN_TASK_MEMORY_MODE must be off or host_events, got {value}"),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelBinding {
    pub provider: String,
    pub model_id: String,
    pub developer: Option<String>,
    pub base_url: Option<String>,
    pub api_key_configured: bool,
}

impl RuntimeConfig {
    pub fn from_env() -> Result<Self> {
        let local_brain = crate::workspace_root().join("local/brain");
        let environment_id = env::var("BRAIN_ENVIRONMENT").unwrap_or_else(|_| "local".into());
        validate_id("BRAIN_ENVIRONMENT", &environment_id)?;
        let database_path = env::var_os("BRAIN_MEMORY_DB")
            .map(PathBuf::from)
            .unwrap_or_else(|| local_brain.join("runtime/brain-memory.sqlite3"));
        let embedding_model_dir = env::var_os("BRAIN_EMBEDDING_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| local_brain.join("runtime/fastembed-cache/models--Qdrant--paraphrase-multilingual-MiniLM-L12-v2-onnx-Q/snapshots/faf4aa4225822f3bc6376869cb1164e8e3feedd0"));
        let privacy_mode = match env::var("BRAIN_PRIVACY_MODE")
            .unwrap_or_else(|_| "local_only".into())
            .as_str()
        {
            "local_only" => PrivacyMode::LocalOnly,
            "remote_allowed" => PrivacyMode::RemoteAllowed,
            value => bail!("BRAIN_PRIVACY_MODE must be local_only or remote_allowed, got {value}"),
        };
        let chat_memory_mode = ChatMemoryMode::parse(
            &env::var("BRAIN_CHAT_MEMORY_MODE").unwrap_or_else(|_| "off".into()),
        )?;
        let task_memory_mode = TaskMemoryMode::parse(
            &env::var("BRAIN_TASK_MEMORY_MODE").unwrap_or_else(|_| "off".into()),
        )?;
        let provider = env::var("BRAIN_MODEL_PROVIDER")
            .ok()
            .filter(|value| !value.trim().is_empty());
        let model_id = env::var("BRAIN_MODEL_ID")
            .ok()
            .filter(|value| !value.trim().is_empty());
        let developer = env::var("BRAIN_MODEL_DEVELOPER")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        if let Some(value) = &developer {
            ensure!(
                value.len() <= 128,
                "BRAIN_MODEL_DEVELOPER exceeds 128 bytes"
            );
            ensure!(
                !value.chars().any(char::is_control),
                "BRAIN_MODEL_DEVELOPER cannot contain control characters"
            );
        }
        let base_url = env::var("BRAIN_MODEL_BASE_URL")
            .ok()
            .filter(|value| !value.trim().is_empty());
        let api_key_configured =
            env::var_os("BRAIN_MODEL_API_KEY").is_some_and(|value| !value.is_empty());
        let model = match (provider, model_id) {
            (None, None) if base_url.is_none() && !api_key_configured && developer.is_none() => {
                None
            }
            (Some(provider), Some(model_id)) => {
                if !matches!(
                    provider.as_str(),
                    "nvidia"
                        | "openai"
                        | "anthropic"
                        | "gemini"
                        | "deepseek"
                        | "openai_compatible"
                        | "local"
                ) {
                    bail!(
                        "BRAIN_MODEL_PROVIDER must be nvidia, openai, anthropic, gemini, deepseek, openai_compatible, or local"
                    );
                }
                if privacy_mode == PrivacyMode::LocalOnly && provider != "local" {
                    bail!("remote model provider is blocked by BRAIN_PRIVACY_MODE=local_only");
                }
                if provider != "local" && !api_key_configured {
                    bail!("BRAIN_MODEL_API_KEY is required for the configured remote model");
                }
                let base_url = base_url.or_else(|| match provider.as_str() {
                    "nvidia" => Some("https://integrate.api.nvidia.com/v1".to_string()),
                    "openai" => Some("https://api.openai.com/v1".to_string()),
                    "anthropic" => Some("https://api.anthropic.com".to_string()),
                    "gemini" => {
                        Some("https://generativelanguage.googleapis.com/v1beta/openai".to_string())
                    }
                    "deepseek" => Some("https://api.deepseek.com".to_string()),
                    _ => None,
                });
                if provider == "local" {
                    let endpoint = base_url
                        .as_deref()
                        .context("BRAIN_MODEL_BASE_URL is required for a local model server")?;
                    ensure!(
                        is_loopback_http_endpoint(endpoint),
                        "local model endpoint must use loopback"
                    );
                }
                Some(ModelBinding {
                    provider,
                    model_id,
                    developer,
                    base_url,
                    api_key_configured,
                })
            }
            _ => bail!(
                "configure BRAIN_MODEL_PROVIDER and BRAIN_MODEL_ID together; only one model binding is accepted"
            ),
        };
        Ok(Self {
            environment_id,
            database_path,
            embedding_model_dir,
            privacy_mode,
            chat_memory_mode,
            task_memory_mode,
            model,
        })
    }
}

fn is_loopback_http_endpoint(endpoint: &str) -> bool {
    let Some((scheme, authority_and_path)) = endpoint.split_once("://") else {
        return false;
    };
    if scheme != "http" {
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

pub fn validate_id(name: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._:/-".contains(&byte))
    {
        bail!("{name} must be 1..128 ASCII letters, digits, or . _ : / -");
    }
    Ok(())
}

pub fn ensure_parent(path: &std::path::Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("could not create database directory {}", parent.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ChatMemoryMode, TaskMemoryMode, is_loopback_http_endpoint};

    #[test]
    fn chat_memory_mode_is_explicit_and_off_is_the_default_value() {
        assert_eq!(ChatMemoryMode::parse("off").unwrap(), ChatMemoryMode::Off);
        assert_eq!(
            ChatMemoryMode::parse("user_episodes").unwrap(),
            ChatMemoryMode::UserEpisodes
        );
        assert!(ChatMemoryMode::parse("always_think").is_err());
        assert_eq!(TaskMemoryMode::parse("off").unwrap(), TaskMemoryMode::Off);
        assert_eq!(
            TaskMemoryMode::parse("host_events").unwrap(),
            TaskMemoryMode::HostEvents
        );
        assert!(TaskMemoryMode::parse("automatic").is_err());
    }

    #[test]
    fn local_inference_endpoint_requires_an_exact_loopback_host() {
        assert!(is_loopback_http_endpoint("http://localhost:11434/v1"));
        assert!(is_loopback_http_endpoint("http://127.0.0.1:11434/v1"));
        assert!(is_loopback_http_endpoint("http://[::1]:11434/v1"));
        assert!(!is_loopback_http_endpoint("http://localhost.attacker/v1"));
        assert!(!is_loopback_http_endpoint("http://127.0.0.1.attacker/v1"));
        assert!(!is_loopback_http_endpoint("https://localhost/v1"));
        assert!(!is_loopback_http_endpoint("http://user@localhost/v1"));
    }
}
