import unittest

from scripts.learning import translation_action_audit as audit
from scripts.learning import review_translation_actions as review


class TranslationActionAuditTests(unittest.TestCase):
    def test_print_noun_and_action_have_different_verdicts(self):
        cases = (
            ('Check the first print before starting mass production.', 'manufacture'),
            ('Check the first print before starting bulk printing.', 'print'),
            ('Print the folded maps in batches only after checking the proof.', 'print'),
            ('Before checking the proof, print the folded maps in batches.', None),
            ('Check the proof, then archive the first print in bulk.', None),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(audit.classified_action(text), expected)

    def test_public_must_modify_download_access(self):
        cases = (
            ('Check the pages before making the public draft available for download.', None),
            ('Check the pages before making the draft publicly available for download.', 'public'),
            ('After checking the filename, the public may download the final file.', 'public'),
            ('Check the public download setting, then make this file available only to staff for download.', 'staff'),
            ('Check the pages then make the draft not publicly available for download.', None),
            ('Check the pages then make it downloadable while public downloads are disabled.', None),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(audit.classified_action(text), expected)

    def test_passive_review_preserves_action_and_audience(self):
        cases = (
            ('The museum guide can only be mass-printed after checking the pagination.', 'print'),
            ('The guide can only be mass-produced after checking the first print.', 'manufacture'),
            ('The map may be downloaded by the public after checking its legend.', 'public'),
            ('The map can only be downloaded by staff after checking its legend.', 'staff'),
            ('The map may not be publicly downloaded after checking its legend.', None),
            ('The guide can only be mass-printed before checking the pagination.', None),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(review.classified_action(text), expected)
