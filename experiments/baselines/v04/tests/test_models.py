import json
import os
import unittest
from decimal import Decimal
from unittest.mock import patch

from experiments.baselines.v04.brain.models import (
    CompletionRequest, ExperimentBudget, ModelError, OpenAICompatibleChatAdapter,
    OpenAIResponsesAdapter, PriceCard, Usage,
)


class ModelAdapterTests(unittest.TestCase):
    def setUp(self):
        self.card = PriceCard('openai', 'test-model-snapshot', '2026-12-15',
                              Decimal('1'), Decimal('2'))

    def budget(self, cap='0.01'):
        return ExperimentBudget(2, Decimal(cap), self.card, max_output_tokens=100)

    def response_body(self):
        return json.dumps({
            'id': 'resp_fixture',
            'status': 'completed',
            'model': 'test-model-snapshot',
            'output': [{'type': 'message', 'content': [
                {'type': 'output_text', 'text': '{"version":1,"requirements":[]}'}]}],
            'usage': {'input_tokens': 12, 'output_tokens': 7,
                      'input_tokens_details': {'cached_tokens': 2},
                      'output_tokens_details': {'reasoning_tokens': 3}},
        }).encode()

    def test_fake_transport_parses_output_usage_and_store_false(self):
        seen = {}

        def transport(request, timeout):
            seen['body'] = json.loads(request.data.decode())
            seen['authorization'] = request.get_header('Authorization')
            seen['timeout'] = timeout
            return 200, {'x-request-id': 'req_fixture'}, self.response_body()

        with patch.dict(os.environ, {'BRAIN_TEST_API_KEY': 'offline-dummy'}):
            result = OpenAIResponsesAdapter(transport=transport, api_key_env='BRAIN_TEST_API_KEY').complete(
                CompletionRequest('test-model-snapshot', 'synthetic task', 64, 'e02-offline'), self.budget())
        self.assertEqual(seen['body']['store'], False)
        self.assertEqual(set(seen['body']), {'model', 'input', 'max_output_tokens', 'store'})
        self.assertNotIn('offline-dummy', json.dumps(seen['body']))
        self.assertEqual(result.text, '{"version":1,"requirements":[]}')
        self.assertEqual(result.usage.input_tokens, 12)
        self.assertEqual(result.usage.output_tokens, 7)
        self.assertEqual(result.usage.reasoning_tokens, 3)
        self.assertEqual(result.usage.cached_input_tokens, 2)
        self.assertEqual(result.request_id, 'req_fixture')
        self.assertEqual(result.usage_source, 'provider')
        self.assertEqual(result.estimated_cost_usd, Decimal('0.000026'))
        self.assertEqual(seen['timeout'], 30)

    def test_missing_key_fails_before_budget_or_transport(self):
        calls = []
        budget = self.budget()
        with patch.dict(os.environ, {'BRAIN_TEST_API_KEY': ''}):
            with self.assertRaises(ModelError) as raised:
                OpenAIResponsesAdapter(transport=lambda *args: calls.append(args),
                                       api_key_env='BRAIN_TEST_API_KEY').complete(
                    CompletionRequest('test-model-snapshot', 'synthetic task', 64, 'offline'), budget)
        self.assertEqual(raised.exception.kind, 'configuration')
        self.assertEqual(calls, [])
        self.assertEqual(budget.calls_started, 0)

    def test_cost_cap_blocks_call_before_transport(self):
        calls = []
        budget = self.budget('0.00000001')
        with patch.dict(os.environ, {'BRAIN_TEST_API_KEY': 'offline-dummy'}):
            with self.assertRaises(ModelError) as raised:
                OpenAIResponsesAdapter(transport=lambda *args: calls.append(args),
                                       api_key_env='BRAIN_TEST_API_KEY').complete(
                    CompletionRequest('test-model-snapshot', 'synthetic task', 64, 'offline'), budget)
        self.assertEqual(raised.exception.kind, 'budget_exceeded')
        self.assertEqual(calls, [])
        self.assertEqual(budget.calls_started, 0)

    def test_model_price_card_mismatch_is_rejected(self):
        with patch.dict(os.environ, {'BRAIN_TEST_API_KEY': 'offline-dummy'}):
            with self.assertRaises(ModelError) as raised:
                OpenAIResponsesAdapter(transport=lambda *args: self.fail('must not send'),
                                       api_key_env='BRAIN_TEST_API_KEY').complete(
                    CompletionRequest('different-model', 'synthetic task', 64, 'offline'), self.budget())
        self.assertEqual(raised.exception.kind, 'configuration')

    def test_timeout_keeps_reserved_amount_and_marks_spend_unknown(self):
        budget = self.budget()
        with patch.dict(os.environ, {'BRAIN_TEST_API_KEY': 'offline-dummy'}):
            with self.assertRaises(ModelError) as raised:
                OpenAIResponsesAdapter(transport=lambda *args: (_ for _ in ()).throw(TimeoutError()),
                                       api_key_env='BRAIN_TEST_API_KEY').complete(
                    CompletionRequest('test-model-snapshot', 'synthetic task', 64, 'offline'), budget)
        self.assertEqual(raised.exception.kind, 'timeout')
        self.assertEqual(budget.calls_started, 1)
        self.assertGreater(budget.unknown_cost_reserve_usd, Decimal('0'))

    def test_cache_and_reasoning_usage_are_accounted_in_the_right_token_buckets(self):
        card = PriceCard('openai', 'test-model-snapshot', '2026-12-15',
                         Decimal('1'), Decimal('2'), Decimal('0.1'), Decimal('3'))
        budget = ExperimentBudget(1, Decimal('0.01'), card, max_output_tokens=100)
        request = CompletionRequest('test-model-snapshot', 'synthetic task', 64, 'offline-cost')
        reservation = budget.reserve(request)
        budget.mark_started(reservation)
        cost = budget.reconcile(reservation, Usage(12, 7, 3, 2, 1))
        self.assertEqual(cost, Decimal('0.0000262'))

    def test_chat_completions_compatible_contract_and_usage_accounting(self):
        seen = {}
        payload = {
            'id': 'chat_fixture', 'model': 'test-model-snapshot',
            'choices': [{'message': {'content': '{"version":1,"requirements":[]}'}}],
            'usage': {'prompt_tokens': 12, 'completion_tokens': 7,
                      'prompt_tokens_details': {'cached_tokens': 2},
                      'completion_tokens_details': {'reasoning_tokens': 3}},
        }

        def transport(request, timeout):
            seen['body'] = json.loads(request.data.decode())
            seen['authorization'] = request.get_header('Authorization')
            return 200, {'x-request-id': 'req_chat_fixture'}, json.dumps(payload).encode()

        with patch.dict(os.environ, {'BRAIN_TEST_CHAT_KEY': 'offline-dummy'}):
            result = OpenAICompatibleChatAdapter(
                'https://models.example/v1/chat/completions', transport=transport,
                api_key_env='BRAIN_TEST_CHAT_KEY', provider_name='openai-compatible',
            ).complete(CompletionRequest('test-model-snapshot', 'synthetic task', 64, 'e14-offline'),
                       ExperimentBudget(1, Decimal('0.01'),
                           PriceCard('openai-compatible', 'test-model-snapshot', '2026-12-15',
                                     Decimal('1'), Decimal('2')), 100))
        self.assertEqual(set(seen['body']), {'model', 'messages', 'max_tokens', 'stream'})
        self.assertEqual(seen['body']['stream'], False)
        self.assertEqual(seen['body']['messages'], [{'role': 'user', 'content': 'synthetic task'}])
        self.assertEqual(seen['authorization'], 'Bearer offline-dummy')
        self.assertEqual(result.text, '{"version":1,"requirements":[]}')
        self.assertEqual((result.usage.input_tokens, result.usage.output_tokens), (12, 7))
        self.assertEqual(result.estimated_cost_usd, Decimal('0.000026'))
        self.assertEqual(result.request_id, 'req_chat_fixture')

    def test_local_chat_endpoint_can_omit_usage_without_inventing_tokens(self):
        card = PriceCard('qwen-local', 'qwen-test', '2026-12-15',
                         Decimal('0'), Decimal('0'), billing_basis='unbilled_local')
        budget = ExperimentBudget(1, Decimal('0'), card, max_output_tokens=64)
        payload = {'id': 'local_fixture', 'model': 'qwen-test',
                   'choices': [{'message': {'content': 'ok'}}]}
        result = OpenAICompatibleChatAdapter(
            'http://127.0.0.1:11434/v1/chat/completions', transport=lambda *_: (
                200, {}, json.dumps(payload).encode()), provider_name='qwen-local',
        ).complete(CompletionRequest('qwen-test', 'synthetic', 32, 'e14-local'), budget)
        self.assertIsNone(result.usage)
        self.assertEqual(result.usage_source, 'unavailable')
        self.assertEqual(result.estimated_cost_usd, Decimal('0'))
        self.assertEqual(budget.calls_started, 1)

    def test_missing_usage_on_priced_endpoint_fails_closed(self):
        payload = {'id': 'priced_fixture', 'model': 'test-model-snapshot',
                   'choices': [{'message': {'content': 'ok'}}]}
        budget = self.budget()
        with patch.dict(os.environ, {'BRAIN_TEST_API_KEY': 'offline-dummy'}):
            with self.assertRaises(ModelError) as raised:
                OpenAICompatibleChatAdapter(
                    'https://models.example/v1/chat/completions',
                    transport=lambda *_: (200, {}, json.dumps(payload).encode()),
                    api_key_env='BRAIN_TEST_API_KEY', provider_name='openai',
                ).complete(CompletionRequest('test-model-snapshot', 'synthetic', 32, 'e14-missing-usage'), budget)
        self.assertEqual(raised.exception.kind, 'usage_missing')
        self.assertGreater(budget.unknown_cost_reserve_usd, Decimal('0'))

    def test_chat_adapter_rejects_remote_plain_http_and_credentialed_urls(self):
        with self.assertRaises(ValueError):
            OpenAICompatibleChatAdapter('http://models.example/v1/chat/completions')
        with self.assertRaises(ValueError):
            OpenAICompatibleChatAdapter('https://user:secret@models.example/v1/chat/completions')

    def test_zero_rates_cannot_masquerade_as_a_priced_remote_api(self):
        with self.assertRaises(ValueError):
            PriceCard('nvidia', 'model', '2026-12-15', Decimal('0'), Decimal('0'))
        card = PriceCard('local', 'model', '2026-12-15', Decimal('0'), Decimal('0'),
                         billing_basis='unbilled_local')
        budget = ExperimentBudget(1, Decimal('0'), card, 64)
        with self.assertRaises(ModelError) as raised:
            OpenAICompatibleChatAdapter('https://model.example/v1/chat/completions',
                                        provider_name='local').complete(
                CompletionRequest('model', 'synthetic', 32, 'e15'), budget)
        self.assertEqual(raised.exception.kind, 'configuration')


if __name__ == '__main__':
    unittest.main()
