"""Explicitly gated smoke test for a user-configured Chat Completions server.

Running this file alone is a dry run. Network access requires --execute plus an
explicit endpoint, exact model/provider, price card, and budget configuration.
Only a synthetic planning task is sent; prompts and outputs are never written.
"""
import argparse
from datetime import date
from decimal import Decimal
import json
import os
from pathlib import Path
import sys

from experiments.baselines.v04.brain.agenda import plan_with_model
from experiments.baselines.v04.brain.core import Scope
from experiments.baselines.v04.brain.models import (
    CompletionRequest, ExperimentBudget, ModelError,
    OpenAICompatibleChatAdapter, PriceCard,
)


DEFAULT_OUTPUT = (
    Path(os.getenv(
        'BRAIN_EXPERIMENT_DIR',
        str(Path(__file__).resolve().parents[4] / 'local' / 'experiments'),
    ))
    / 'brain-model-smoke-result.json'
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='perform exactly one model request')
    parser.add_argument('--endpoint', help='exact /chat/completions HTTPS URL (or loopback HTTP)')
    parser.add_argument('--provider', help='provider label for this run; no vendor default')
    parser.add_argument('--model', help='exact model identifier or snapshot')
    parser.add_argument('--price-as-of', help='ISO date for the supplied rate card')
    parser.add_argument('--input-usd-per-million', default='0')
    parser.add_argument('--output-usd-per-million', default='0')
    parser.add_argument('--cached-input-usd-per-million')
    parser.add_argument('--cache-write-usd-per-million')
    parser.add_argument('--max-cost-usd', default='0')
    parser.add_argument('--max-output-tokens', type=int, default=128)
    parser.add_argument('--max-calls', type=int, default=1)
    parser.add_argument('--api-key-env', help='environment variable name; omit for unauthenticated local server')
    parser.add_argument('--unbilled-local', action='store_true',
                        help='explicit zero-USD billing basis; valid only for a loopback endpoint')
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT),
                        help='metadata-only result path')
    return parser


def _decimal(value, name):
    try:
        return Decimal(value)
    except Exception as exc:
        raise ValueError(f'{name} must be a decimal string') from exc


def run(args):
    if not args.execute:
        return {'status': 'dry_run', 'network_calls': 0,
                'message': 'No model call made. Configure the exact endpoint/model/rate card and pass --execute.'}
    required = {'endpoint': args.endpoint, 'provider': args.provider,
                'model': args.model, 'price_as_of': args.price_as_of}
    missing = sorted(name for name, value in required.items() if not value)
    if missing:
        raise ValueError('missing explicit run configuration: ' + ', '.join(missing))
    rates = {
        'input_usd_per_million': _decimal(args.input_usd_per_million, 'input rate'),
        'output_usd_per_million': _decimal(args.output_usd_per_million, 'output rate'),
        'cached_input_usd_per_million': None if args.cached_input_usd_per_million is None
            else _decimal(args.cached_input_usd_per_million, 'cached input rate'),
        'cache_write_usd_per_million': None if args.cache_write_usd_per_million is None
            else _decimal(args.cache_write_usd_per_million, 'cache write rate'),
    }
    cap = _decimal(args.max_cost_usd, 'max_cost_usd')
    card = PriceCard(provider=args.provider, model=args.model,
                     price_as_of=args.price_as_of,
                     billing_basis='unbilled_local' if args.unbilled_local else 'usd_per_million',
                     **rates)
    budget = ExperimentBudget(args.max_calls, cap, card, args.max_output_tokens)
    adapter = OpenAICompatibleChatAdapter(
        endpoint=args.endpoint, api_key_env=args.api_key_env,
        provider_name=args.provider,
    )
    scope = Scope('synthetic-owner', frozenset({'synthetic-lab'}))
    try:
        agenda, result = plan_with_model(
            'Tarefa sintética de laboratório: proponha lacunas mínimas para identificar '
            'o estado de um componente e a evidência que verificaria esse estado. '
            'Não responda à tarefa e não invente fatos.',
            scope, adapter, budget, args.model, 'e15-model-smoke',
            max_output_tokens=args.max_output_tokens,
        )
    except ModelError as exc:
        output = {
            'experiment': 'E15-model-smoke', 'status': 'failed',
            'error_kind': exc.kind, 'response_id': exc.request_id,
            'network_calls': budget.calls_started,
            'actual_cost_usd': str(budget.actual_cost_usd),
            'unknown_cost_reserve_usd': str(budget.unknown_cost_reserve_usd),
            'response_text_persisted': False,
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
        return output
    output = {
        'experiment': 'E15-model-smoke',
        'status': 'completed_and_schema_validated',
        'network_calls': budget.calls_started,
        'provider': result.provider,
        'requested_model': result.requested_model,
        'returned_model': result.returned_model,
        'response_id': result.response_id,
        'request_id': result.request_id,
        'agenda_requirement_count': len(agenda.requirements),
        'agenda_schema_version': agenda.version,
        'usage_source': result.usage_source,
        'input_tokens': None if result.usage is None else result.usage.input_tokens,
        'output_tokens': None if result.usage is None else result.usage.output_tokens,
        'reasoning_tokens': None if result.usage is None else result.usage.reasoning_tokens,
        'latency_ms': round(result.latency_ms, 3),
        'estimated_cost_usd': None if result.estimated_cost_usd is None else str(result.estimated_cost_usd),
        'price_as_of': card.price_as_of,
        'configured_cap_usd': str(cap),
        'prompt_fingerprint': result.prompt_fingerprint,
        'response_text_persisted': False,
        'billing_limit_note': 'Preflight uses a byte-based proxy; it is not a hard provider billing guarantee.',
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    return output


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        output = run(args)
    except ModelError as exc:
        output = {'experiment': 'E15-model-smoke', 'status': 'failed',
                  'error_kind': exc.kind, 'request_id': exc.request_id,
                  'network_calls': 0 if exc.kind in {'configuration', 'budget_exceeded'} else None}
        if args.execute:
            Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 2
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 2 if output.get('status') == 'failed' else 0


if __name__ == '__main__':
    sys.exit(main())
