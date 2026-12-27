"""Small model gateway for controlled, cost-accounted synthetic experiments."""
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
import time
from datetime import date
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class ModelError(RuntimeError):
    def __init__(self, kind, message, *, retryable=False, status_code=None, request_id=None):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.status_code = status_code
        self.request_id = request_id


class TextModelAdapter(Protocol):
    def complete(self, request: 'CompletionRequest', budget: 'ExperimentBudget') -> 'ModelResult':
        """Return text and provider-reported usage for one bounded call."""


def _decimal(value):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError('invalid decimal amount') from exc
    if not result.is_finite() or result < 0:
        raise ValueError('amount must be finite and non-negative')
    return result


@dataclass(frozen=True)
class PriceCard:
    provider: str
    model: str
    price_as_of: str
    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    cached_input_usd_per_million: Decimal | None = None
    cache_write_usd_per_million: Decimal | None = None
    billing_basis: str = 'usd_per_million'

    def __post_init__(self):
        if not self.provider or not self.model or not self.price_as_of:
            raise ValueError('provider, exact model name, and price date are required')
        try:
            date.fromisoformat(self.price_as_of)
        except ValueError as exc:
            raise ValueError('price_as_of must be an ISO date') from exc
        object.__setattr__(self, 'input_usd_per_million', _decimal(self.input_usd_per_million))
        object.__setattr__(self, 'output_usd_per_million', _decimal(self.output_usd_per_million))
        cached = self.input_usd_per_million if self.cached_input_usd_per_million is None else _decimal(self.cached_input_usd_per_million)
        cache_write = self.input_usd_per_million if self.cache_write_usd_per_million is None else _decimal(self.cache_write_usd_per_million)
        object.__setattr__(self, 'cached_input_usd_per_million', cached)
        object.__setattr__(self, 'cache_write_usd_per_million', cache_write)
        if self.billing_basis not in {'usd_per_million', 'unbilled_local'}:
            raise ValueError('unsupported billing basis')
        rates = (self.input_usd_per_million, self.output_usd_per_million, cached, cache_write)
        if self.billing_basis == 'usd_per_million' and min(rates) <= 0:
            raise ValueError('priced endpoints require positive rates for every token bucket')
        if self.billing_basis == 'unbilled_local' and any(rate != 0 for rate in rates):
            raise ValueError('unbilled_local requires zero monetary rates')


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    input: str
    max_output_tokens: int
    experiment_id: str

    def __post_init__(self):
        if not self.model or not self.experiment_id or not isinstance(self.input, str):
            raise ValueError('model, experiment_id, and text input are required')
        if not 1 <= len(self.input.encode('utf-8')) <= 1_000_000:
            raise ValueError('input must be 1 byte–1 MB')
        if type(self.max_output_tokens) is not int or not 1 <= self.max_output_tokens <= 32_000:
            raise ValueError('max_output_tokens must be from 1 to 32000')


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0

    def __post_init__(self):
        values = (self.input_tokens, self.output_tokens, self.reasoning_tokens,
                  self.cached_input_tokens, self.cache_write_tokens)
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError('token usage fields must be non-negative integers')
        if (self.reasoning_tokens > self.output_tokens or
                self.cached_input_tokens + self.cache_write_tokens > self.input_tokens):
            raise ValueError('token usage details exceed totals')


@dataclass(frozen=True)
class ModelResult:
    provider: str
    requested_model: str
    returned_model: str
    response_id: str
    request_id: str | None
    text: str
    usage: Usage | None
    latency_ms: float
    usage_source: str = 'provider'
    estimated_cost_usd: Decimal | None = None
    prompt_fingerprint: str = ''


@dataclass
class _Reservation:
    amount: Decimal
    state: str = 'pending'


@dataclass
class ExperimentBudget:
    """Reservation-based experiment guard; input preflight is not a billing guarantee."""
    max_calls: int
    max_cost_usd: Decimal
    price_card: PriceCard
    max_output_tokens: int
    input_overhead_tokens: int = 512
    calls_started: int = 0
    actual_cost_usd: Decimal = Decimal('0')
    unknown_cost_reserve_usd: Decimal = Decimal('0')
    _reservations: list[_Reservation] = field(default_factory=list, repr=False)

    def __post_init__(self):
        if type(self.max_calls) is not int or self.max_calls < 1:
            raise ValueError('max_calls must be positive')
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ValueError('max_output_tokens must be positive')
        if type(self.input_overhead_tokens) is not int or self.input_overhead_tokens < 0:
            raise ValueError('input_overhead_tokens must be non-negative')
        self.max_cost_usd = _decimal(self.max_cost_usd)
        if self.max_cost_usd < 0:
            raise ValueError('max_cost_usd must be non-negative')
        if self.price_card.billing_basis == 'usd_per_million' and self.max_cost_usd <= 0:
            raise ValueError('priced endpoints require a positive USD cap')
        if self.price_card.billing_basis == 'unbilled_local' and self.max_cost_usd != 0:
            raise ValueError('unbilled_local requires a zero USD cap')

    def _estimate(self, request):
        if request.model != self.price_card.model:
            raise ModelError('configuration', 'request model does not match the configured price card')
        if request.max_output_tokens > self.max_output_tokens:
            raise ModelError('budget_exceeded', 'requested output limit exceeds the experiment budget')
        # UTF-8 bytes plus fixed protocol overhead form a reservation proxy,
        # not a provider tokenizer result or a substitute for reported usage.
        input_bound = len(request.input.encode('utf-8')) + self.input_overhead_tokens
        max_input_rate = max(self.price_card.input_usd_per_million,
                             self.price_card.cached_input_usd_per_million,
                             self.price_card.cache_write_usd_per_million)
        in_cost = Decimal(input_bound) * max_input_rate
        out_cost = Decimal(request.max_output_tokens) * self.price_card.output_usd_per_million
        return (in_cost + out_cost) / Decimal(1_000_000)

    def reserve(self, request):
        if self.calls_started + len(self._reservations) >= self.max_calls:
            raise ModelError('budget_exceeded', 'experiment call limit reached')
        amount = self._estimate(request)
        reserved = sum((r.amount for r in self._reservations), Decimal('0'))
        if self.actual_cost_usd + self.unknown_cost_reserve_usd + reserved + amount > self.max_cost_usd:
            raise ModelError('budget_exceeded', 'preflight cost would exceed the experiment cap')
        reservation = _Reservation(amount)
        self._reservations.append(reservation)
        return reservation

    def mark_started(self, reservation):
        if reservation.state != 'pending':
            raise RuntimeError('invalid reservation state')
        reservation.state = 'started'
        self.calls_started += 1

    def cancel_before_send(self, reservation):
        if reservation.state == 'pending':
            self._reservations.remove(reservation)
            reservation.state = 'cancelled'

    def reconcile(self, reservation, usage):
        if reservation.state != 'started':
            raise RuntimeError('invalid reservation state')
        uncached = usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens
        cost = (Decimal(uncached) * self.price_card.input_usd_per_million
                + Decimal(usage.cached_input_tokens) * self.price_card.cached_input_usd_per_million
                + Decimal(usage.cache_write_tokens) * self.price_card.cache_write_usd_per_million
                + Decimal(usage.output_tokens) * self.price_card.output_usd_per_million) / Decimal(1_000_000)
        self._reservations.remove(reservation)
        reservation.state = 'reconciled'
        self.actual_cost_usd += cost
        if self.actual_cost_usd + self.unknown_cost_reserve_usd > self.max_cost_usd:
            raise ModelError('budget_overrun', 'reported usage exceeded the configured experiment cap')
        return cost

    def reconcile_unpriced_without_usage(self, reservation):
        """Release a zero-price local reservation without inventing token counts."""
        rates = (self.price_card.input_usd_per_million,
                 self.price_card.output_usd_per_million,
                 self.price_card.cached_input_usd_per_million,
                 self.price_card.cache_write_usd_per_million)
        if self.price_card.billing_basis != 'unbilled_local' or any(rate != 0 for rate in rates):
            raise RuntimeError('missing token usage cannot be reconciled for a priced model')
        if reservation.state != 'started':
            raise RuntimeError('invalid reservation state')
        self._reservations.remove(reservation)
        reservation.state = 'reconciled_without_usage'
        return Decimal('0')

    def retain_unknown(self, reservation):
        if reservation.state == 'started':
            self._reservations.remove(reservation)
            reservation.state = 'unknown'
            self.unknown_cost_reserve_usd += reservation.amount


class OpenAIResponsesAdapter:
    """Text-only Responses API adapter. Network access is injectable for offline runs."""
    endpoint = 'https://api.openai.com/v1/responses'

    def __init__(self, timeout_seconds=30, transport=None, api_key_env='OPENAI_API_KEY'):
        if not 0 < timeout_seconds <= 300:
            raise ValueError('timeout must be between 0 and 300 seconds')
        self.timeout_seconds = timeout_seconds
        self.transport = transport or self._send
        self.api_key_env = api_key_env

    @staticmethod
    def _send(request, timeout_seconds):
        with urlopen(request, timeout=timeout_seconds) as response:
            return response.status, dict(response.headers.items()), response.read()

    def complete(self, request: CompletionRequest, budget: ExperimentBudget) -> ModelResult:
        if budget.price_card.billing_basis != 'usd_per_million':
            raise ModelError('configuration', 'OpenAI Responses requires a priced USD rate card')
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise ModelError('configuration', f'{self.api_key_env} is not configured')
        reservation = budget.reserve(request)
        body = json.dumps({
            'model': request.model,
            'input': request.input,
            'max_output_tokens': request.max_output_tokens,
            'store': False,
        }, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        http_request = Request(self.endpoint, data=body, method='POST', headers={
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
        })
        start = time.perf_counter()
        budget.mark_started(reservation)
        try:
            status, headers, raw = self.transport(http_request, self.timeout_seconds)
        except HTTPError as exc:
            budget.retain_unknown(reservation)
            status = exc.code
            request_id = exc.headers.get('x-request-id') if exc.headers else None
            kind = 'rate_limit' if status == 429 else 'authentication' if status in (401, 403) else 'http_error'
            raise ModelError(kind, 'model provider rejected the request',
                             retryable=(status == 429 or status >= 500),
                             status_code=status, request_id=request_id) from None
        except TimeoutError:
            budget.retain_unknown(reservation)
            raise ModelError('timeout', 'model request timed out; spend is unknown', retryable=True) from None
        except URLError:
            budget.retain_unknown(reservation)
            raise ModelError('network', 'model request failed; spend is unknown', retryable=True) from None
        except Exception:
            budget.retain_unknown(reservation)
            raise ModelError('transport', 'model transport failed; spend is unknown') from None

        request_id = next((v for k, v in headers.items() if k.lower() == 'x-request-id'), None)
        if status < 200 or status >= 300:
            budget.retain_unknown(reservation)
            raise ModelError('http_error', 'model provider returned an unsuccessful status',
                             retryable=(status == 429 or status >= 500),
                             status_code=status, request_id=request_id)
        try:
            payload = json.loads(raw)
            usage_raw = payload['usage']
            input_details = usage_raw.get('input_tokens_details') or {}
            output_details = usage_raw.get('output_tokens_details') or {}
            usage = Usage(
                input_tokens=usage_raw['input_tokens'], output_tokens=usage_raw['output_tokens'],
                reasoning_tokens=output_details.get('reasoning_tokens', 0),
                cached_input_tokens=input_details.get('cached_tokens', 0),
                cache_write_tokens=input_details.get('cache_write_tokens', 0),
            )
            chunks = []
            for item in payload['output']:
                if item.get('type') == 'message':
                    chunks.extend(c['text'] for c in item.get('content', [])
                                  if c.get('type') == 'output_text' and isinstance(c.get('text'), str))
            refusals = [c.get('refusal') for item in payload['output'] if item.get('type') == 'message'
                        for c in item.get('content', []) if c.get('type') == 'refusal']
            if not isinstance(payload.get('id'), str) or not isinstance(payload.get('model'), str):
                raise ValueError('missing response fields')
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            budget.retain_unknown(reservation)
            raise ModelError('invalid_response', 'model provider returned an unusable response; spend is unknown',
                             request_id=request_id) from None

        cost = budget.reconcile(reservation, usage)
        if usage.output_tokens > request.max_output_tokens:
            raise ModelError('usage_violation', 'provider usage exceeded the requested output token cap',
                             request_id=request_id)
        if payload.get('status') != 'completed':
            raise ModelError('incomplete', 'model response did not complete; usage was reconciled',
                             request_id=request_id)
        if not chunks:
            kind = 'refusal' if refusals else 'empty_response'
            raise ModelError(kind, 'model response contains no usable planner text; usage was reconciled',
                             request_id=request_id)
        return ModelResult(
            provider=budget.price_card.provider, requested_model=request.model,
            returned_model=payload['model'], response_id=payload['id'], request_id=request_id,
            text=''.join(chunks), usage=usage, latency_ms=(time.perf_counter()-start)*1000,
            usage_source='provider', estimated_cost_usd=cost,
            prompt_fingerprint=sha256(request.input.encode('utf-8')).hexdigest(),
        )


class OpenAICompatibleChatAdapter:
    """Explicit-endpoint, text-only adapter for Chat Completions-compatible servers.

    This does not select a provider or assume that a vendor's endpoint is fully
    compatible. The caller supplies the exact URL, model, credentials and price
    card. Local unpriced servers may omit usage; missing counts remain unknown.
    """

    def __init__(self, endpoint, timeout_seconds=60, transport=None,
                 api_key_env=None, provider_name=None):
        if not 0 < timeout_seconds <= 300:
            raise ValueError('timeout must be between 0 and 300 seconds')
        parsed = urlsplit(endpoint) if isinstance(endpoint, str) else None
        if (not parsed or parsed.scheme not in {'http', 'https'} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError('endpoint must be an explicit HTTP(S) URL without credentials, query, or fragment')
        if parsed.scheme != 'https' and parsed.hostname not in {'localhost', '127.0.0.1', '::1'}:
            raise ValueError('remote model endpoints must use HTTPS')
        if not parsed.path.rstrip('/').endswith('/chat/completions'):
            raise ValueError('endpoint path must end with /chat/completions')
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env):
            raise ValueError('api_key_env must be a non-empty environment variable name or None')
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.transport = transport or OpenAIResponsesAdapter._send
        self.api_key_env = api_key_env
        self.provider_name = provider_name
        self.local_endpoint = parsed.hostname in {'localhost', '127.0.0.1', '::1'}

    @staticmethod
    def _usage(payload):
        raw = payload.get('usage')
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError('usage must be an object')
        input_tokens = raw.get('prompt_tokens', raw.get('input_tokens'))
        output_tokens = raw.get('completion_tokens', raw.get('output_tokens'))
        if input_tokens is None or output_tokens is None:
            raise ValueError('usage is missing total token counts')
        prompt_details = raw.get('prompt_tokens_details') or raw.get('input_tokens_details') or {}
        completion_details = raw.get('completion_tokens_details') or raw.get('output_tokens_details') or {}
        return Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=completion_details.get('reasoning_tokens', 0),
            cached_input_tokens=prompt_details.get('cached_tokens', 0),
            cache_write_tokens=prompt_details.get('cache_write_tokens', 0),
        )

    def complete(self, request: CompletionRequest, budget: ExperimentBudget) -> ModelResult:
        if self.provider_name and budget.price_card.provider != self.provider_name:
            raise ModelError('configuration', 'adapter provider does not match the configured price card')
        if budget.price_card.billing_basis == 'unbilled_local' and not self.local_endpoint:
            raise ModelError('configuration', 'unbilled_local pricing is restricted to a loopback endpoint')
        api_key = None
        if self.api_key_env:
            api_key = os.environ.get(self.api_key_env)
            if not api_key:
                raise ModelError('configuration', f'{self.api_key_env} is not configured')
        reservation = budget.reserve(request)
        body = json.dumps({
            'model': request.model,
            'messages': [{'role': 'user', 'content': request.input}],
            'max_tokens': request.max_output_tokens,
            'stream': False,
        }, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        headers = {'Content-Type': 'application/json'}
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'
        http_request = Request(self.endpoint, data=body, method='POST', headers=headers)
        start = time.perf_counter()
        budget.mark_started(reservation)
        try:
            status, response_headers, raw = self.transport(http_request, self.timeout_seconds)
        except HTTPError as exc:
            budget.retain_unknown(reservation)
            status = exc.code
            request_id = exc.headers.get('x-request-id') if exc.headers else None
            kind = 'rate_limit' if status == 429 else 'authentication' if status in (401, 403) else 'http_error'
            raise ModelError(kind, 'model provider rejected the request',
                             retryable=(status == 429 or status >= 500),
                             status_code=status, request_id=request_id) from None
        except TimeoutError:
            budget.retain_unknown(reservation)
            raise ModelError('timeout', 'model request timed out; spend is unknown', retryable=True) from None
        except URLError:
            budget.retain_unknown(reservation)
            raise ModelError('network', 'model request failed; spend is unknown', retryable=True) from None
        except Exception:
            budget.retain_unknown(reservation)
            raise ModelError('transport', 'model transport failed; spend is unknown') from None

        request_id = next((v for k, v in response_headers.items() if k.lower() in {'x-request-id', 'request-id'}), None)
        if status < 200 or status >= 300:
            budget.retain_unknown(reservation)
            raise ModelError('http_error', 'model provider returned an unsuccessful status',
                             retryable=(status == 429 or status >= 500),
                             status_code=status, request_id=request_id)
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict) or not isinstance(payload.get('id'), str) or not isinstance(payload.get('model'), str):
                raise ValueError('missing response fields')
            choices = payload.get('choices')
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError('missing completion choice')
            message = choices[0].get('message') or {}
            content = message.get('content')
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = ''.join(part.get('text', '') for part in content
                               if isinstance(part, dict) and isinstance(part.get('text'), str))
            else:
                text = ''
            usage = self._usage(payload)
            if usage is not None:
                cost = budget.reconcile(reservation, usage)
                usage_source = 'provider'
                if usage.output_tokens > request.max_output_tokens:
                    raise ModelError('usage_violation', 'provider usage exceeded the requested output token cap',
                                     request_id=request_id or payload.get('id'))
            else:
                if any(rate != 0 for rate in (
                    budget.price_card.input_usd_per_million,
                    budget.price_card.output_usd_per_million,
                    budget.price_card.cached_input_usd_per_million,
                    budget.price_card.cache_write_usd_per_million,
                )):
                    budget.retain_unknown(reservation)
                    raise ModelError('usage_missing', 'priced provider omitted token usage; spend is unknown',
                                     request_id=request_id or payload.get('id'))
                cost = budget.reconcile_unpriced_without_usage(reservation)
                usage_source = 'unavailable'
        except ModelError:
            raise
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            if reservation.state == 'started':
                budget.retain_unknown(reservation)
            raise ModelError('invalid_response', 'model provider returned an unusable response; spend is unknown',
                             request_id=request_id) from None
        if not text:
            raise ModelError('empty_response', 'model response contains no usable text; usage was reconciled',
                             request_id=request_id or payload.get('id'))
        return ModelResult(
            provider=budget.price_card.provider, requested_model=request.model,
            returned_model=payload['model'], response_id=payload['id'], request_id=request_id,
            text=text, usage=usage, latency_ms=(time.perf_counter()-start)*1000,
            usage_source=usage_source, estimated_cost_usd=cost,
            prompt_fingerprint=sha256(request.input.encode('utf-8')).hexdigest(),
        )
