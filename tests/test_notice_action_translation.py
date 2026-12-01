import unittest

from assistant.notice_action_translation import repair


class NoticeActionTranslationTests(unittest.TestCase):
    printing = '查核裁切線及套印之後，才可批量印製展場手冊。'
    limited = '要僅供員工下載訪客路線圖，須先核對入口代碼與坡道圖示。'

    def test_active_and_passive_printing_preserve_surrounding_text(self):
        cases = (
            ('After checking the trim lines and registration, mass production of the venue guide can proceed.',
             'mass production', 'bulk printing'),
            ('Only after checking the trim lines and registration can the venue guide be mass-produced.',
             'mass-produced', 'mass-printed'),
            ('The venue guide can only be mass-produced after checking the trim lines and registration.',
             'mass-produced', 'mass-printed'),
        )
        for text, original, fixed in cases:
            with self.subTest(text=text):
                self.assertEqual(repair(self.printing, text), text.replace(original, fixed))

    def test_only_after_and_only_staff_are_distinct_constraints(self):
        line = 'To allow employees to download the visitor route map, the entry code and ramp icons must be verified first.'
        self.assertEqual(repair(self.limited, line), line.replace('allow employees', 'allow only employees'))
        self.assertIsNone(repair(self.limited, line.replace('allow employees', 'allow only employees')))
        neutral = 'Check the entry code and ramp icons before making the visitor route map available for download.'
        public = self.limited.replace('僅供員工下載', '開放民眾下載')
        self.assertEqual(repair(public, neutral), neutral.replace('available', 'publicly available'))
        self.assertIsNone(repair(public, neutral.replace('available', 'publicly available')))

    def test_no_rewrite_with_conflicting_or_multiple_actions(self):
        english = 'Check the trim lines before beginning mass production of the venue guide.'
        ambiguous_sources = (
            self.printing.replace('才可', '不可以'),
            self.printing.replace('才可批量印製', '才可先整理或批量印製'),
            self.printing.replace('手冊。', '手冊並再寄送通知。'),
            self.printing.replace('之後', '之前'),
            self.printing.replace('套印', '套印或紙樣'),
        )
        for source in ambiguous_sources:
            with self.subTest(source=source):
                self.assertIsNone(repair(source, english))
        ambiguous_translations = (
            'To start mass production of the venue guide, verifying the trim lines is optional.',
            'Check the trim lines before beginning mass production of the venue guide and upload the proofs.',
            'Check the trim lines before beginning mass production of the venue guide unless the proofs disagree.',
            'Before checking the trim lines, start mass production of the venue guide.',
        )
        for text in ambiguous_translations:
            with self.subTest(text=text):
                self.assertIsNone(repair(self.printing, text))
