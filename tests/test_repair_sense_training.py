import unittest

from assistant import local_models
from scripts.learning import train_repair_senses as study


class RepairSenseTrainingTests(unittest.TestCase):
    def test_same_alias_requires_the_current_use_and_field(self):
        suite = study.make_suite(local_models.select())
        study.check_split(suite)
        held = {row['id']: row for row in suite['evaluation']}
        first = held['known/instrument/0/direct']
        second = held['known/instrument/1/reverse']
        no_use = held['known/instrument/missing/direct']
        self.assertEqual(first['label'], second['label'])
        self.assertTrue(study.grade(first, '{"phrase":"the violin case barcode"}')['complete'])
        self.assertFalse(study.grade(first, second['expected'])['complete'])
        self.assertFalse(study.grade(first, '{"phrase":"the violin case code"}')['complete'])
        self.assertFalse(study.grade(no_use, first['expected'])['complete'])
        self.assertFalse(study.grade(no_use, '{"question":"請問怎麼處理？"}')['complete'])
        self.assertTrue(study.grade(no_use, '{"question":"琴盒這次用來裝什麼？"}')['complete'])
