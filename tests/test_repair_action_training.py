import unittest

from assistant import local_models
from scripts.learning import measure_repair_action_cascade as cascade
from scripts.learning import repair_action_cases as cases, train_repair_actions as study


class RepairActionTrainingTests(unittest.TestCase):
    def test_quote_keeps_source_action_and_field_as_separate_gates(self):
        selection=local_models.select()
        rows=list(cases.senses.rows(cases.senses.FRESH,'fresh',selection))
        source=next(row for row in rows if row['id']=='fresh/window/0/reverse')
        extracted=cases.extract(source,selection)
        self.assertEqual(extracted['source'],2)
        self.assertEqual(cascade.accepted_quote(extracted,extracted['expected']),extracted['clue'])
        wrong='{"evidence":1,"action":"劃給每人一段可報到時間"}'
        self.assertIsNone(cascade.accepted_quote(extracted,wrong))
        short='{"evidence":2,"action":"玻璃內側"}'
        self.assertEqual(cascade.accepted_quote(extracted,short),'玻璃內側')
        self.assertFalse(study.grade(extracted,short)['action'])
        rendered=cases.render({**source,'wording':'direct'},selection)
        self.assertTrue(study.grade(rendered,'{"phrase":"the viewing window code"}')['complete'])
        self.assertFalse(study.grade(rendered,'{"phrase":"the check-in window code"}')['complete'])
        missing=cases.extract(next(row for row in rows if row['id']=='fresh/window/missing/direct'),selection)
        self.assertIsNone(cascade.accepted_quote(missing,extracted['expected']))
