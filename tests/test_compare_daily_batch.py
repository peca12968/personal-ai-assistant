from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from assistant.engine import EngineError
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning.compare_daily_batch import ObservedEngine, summarize, turn


class DailyBatchComparisonTests(unittest.TestCase):
    def test_preserves_saved_delivery_and_unformatted_model_output(self):
        case = dict(id='number', group='control', history=[], question='取貨數是多少？只輸出整數。', answer='472')
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / 'assistant.sqlite3')
            engine = ObservedEngine(tmp, active=True, recover_chat_budget=True)
            with patch.object(LocalEngine, '_answer', return_value=('答案是 472。', None)):
                row = turn(store, engine, case)
            self.assertEqual(store.messages(row['session'], 1)[0]['content'], '472')
            self.assertEqual(row['model_outputs'], ['答案是 472。'])
            self.assertEqual(summarize([case], [row])['control'], {
                'total': 1, 'delivered_exact': 1, 'single_model_output_exact': 0, 'errors': 0})
            with patch.object(LocalEngine, '_answer', side_effect=EngineError('已停止', 'cancelled')):
                failed = turn(store, engine, case)
            self.assertEqual(failed['error'], 'cancelled')
            self.assertEqual(failed['model_outputs'], [])
            self.assertEqual(summarize([case], [failed])['control']['errors'], 1)
