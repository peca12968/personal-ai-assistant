from collections import Counter
import json
import unittest

from scripts.learning import handoff_intent_cases as cases, train_handoff_intent as trial


class HandoffIntentTrainingTests(unittest.TestCase):
    def test_each_terminal_intent_has_the_same_history_as_its_controls(self):
        train, held = cases.cases(), cases.cases(held=True)
        self.assertEqual((len(train), len(held)), (84, 84))
        self.assertFalse({work[0] for work in cases.TRAIN} & {work[0] for work in cases.HELD})
        index = {(row['job'], row['state'], row['mode']): row for row in held}
        for job in range(6):
            for state in ('active', 'pending'):
                read = index[job, state, 'read-array']
                group = [index[job, state, mode] for mode in (*cases.READ, *cases.RESUME, *cases.DELIVER)]
                self.assertEqual(len({row['messages'][-1]['content'] for row in group}), 7)
                self.assertTrue(all(row['messages'][:-1] == read['messages'][:-1] for row in group))
                self.assertEqual(json.loads(read['expected']), read['source_order'])
                latest = index[job, state, 'approve-switch']
                initial = index[job, state, 'approve']
                single, bundle = (initial, latest) if initial['form'] == 'literal' else (latest, initial)
                self.assertIn(single['expected'], json.loads(bundle['expected']).values())
            pending = index[job, 'pending', 'resume-values']
            self.assertEqual(pending['expected'], cases.PENDING + pending['clarification'])
        self.assertEqual(Counter(tuple(r['source_order']) == tuple(r['values']) for r in held if r['mode'] == 'read-array'),
                         {True: 4, False: 8})

    def test_read_only_and_previous_errors_are_separate_requirements(self):
        groups = {'fresh': Counter(), 'legacy': Counter(), 'legacy/previous-losses': Counter(new=4)}
        for row in cases.cases(held=True):
            intent = trial.labels(row, (), ())[1]
            groups.setdefault(intent, Counter()).update(new=1)
        self.assertTrue(all(trial.gate_rules(groups).values()))
        groups['legacy/previous-losses']['new'] = 3
        groups['fresh/pending/read-short']['new'] = 4
        groups['fresh/pending/resume-values']['new'] = 4
        self.assertEqual({name for name, meets in trial.gate_rules(groups).items() if not meets},
                         {'recovers_four_previous_losses', 'pending/read-short'})


if __name__ == '__main__':
    unittest.main()
