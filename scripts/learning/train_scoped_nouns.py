"""Measure local LoRA learning for nearby object names and their required checks."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from unittest.mock import patch

from assistant import access_translation, learned_models, local_worker, prose_revision
from assistant.acceptance import strict_json
from scripts.learning import scoped_noun_cases as cases, train_translation_terms as terms
from scripts.learning import translation_term_cases as prior_cases
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


RECIPE = {**terms.RECIPE, 'steps': 224, 'rate': 0.00008, 'max_sequence_tokens': 704}
THRESHOLDS = {'unseen_complete_each_wording': 10, 'unseen_both_objects_each_wording': 4, 'retention_losses': 0}
trainer, receipts = terms.trainer, terms.receipts
prior_suite = prior_cases.make_suite


def make_suite(selection):
    previous = prior_suite(selection)
    held = [row for row in previous['evaluation'] if row['group'] == 'retention']
    held.extend(row for row in previous['evaluation'] if row['group'] != 'retention' and row['state'] != 'wrong_scope')
    return {
        'train': list(cases.rows(cases.TRAIN, 'train', selection)),
        'anchors': previous['anchors'],
        'evaluation': list(cases.rows(cases.HELD, 'fresh', selection)) + list(cases.rows(cases.KNOWN, 'known', selection))
        + [{**row, 'id': 'legacy/' + row['id']} for row in held],
    }


def check_split(suite):
    trainer.check_split(suite)
    rows = [row for split in suite.values() for row in split]
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('題目識別碼重複。')
    groups = defaultdict(set)
    evaluated = [row for row in suite['evaluation'] if not row['id'].startswith('legacy/')]
    for row in [*suite['train'], *evaluated]:
        groups[row['group'], row['scene']].add((row['zh'], row['wording']))
        if not grade_phrase(row, row['expected'])['complete']:
            raise ValueError(f'預期片語未通過核對 {row["id"]}。')
    if (len(suite['train']) != 4 * len(cases.TRAIN) or len(evaluated) != 4 * (len(cases.HELD) + len(cases.KNOWN))
            or any(len(pairs) != 4 for pairs in groups.values())
            or {row['zh'] for row in suite['train']} & {row['zh'] for row in evaluated}
            or {row['scene'] for row in suite['train']} & {row['scene'] for row in evaluated}):
        raise ValueError('成對物件不完整，或教材包含保留物件。')


def source_hashes():
    modules = (cases, terms, prior_cases, trainer, trainer.prior, receipts, local_worker, prose_revision, access_translation)
    paths = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {p.relative_to(terms.ROOT).as_posix(): file_hash(p) for p in paths}


def grade_phrase(row, text):
    scores = dict.fromkeys(('format', 'kind', 'modifier', 'object', 'first_check', 'second_check', 'complete'), False)
    try:
        proposal = strict_json(text)
        if not isinstance(proposal, dict) or set(proposal) != {access_translation.TERMS} or len(text.splitlines()) != 1:
            return scores
        access_translation.AccessDecision('', '', 'use').render(proposal)
    except ValueError:
        return scores
    translated = proposal[access_translation.TERMS]
    subject, checks = translated['subject'], translated['checks']
    modifier = re.search(row['modifier'], subject, re.I)
    # Ignore category words that are part of the item being stored, such as a music stand.
    nominal = subject[:modifier.start()] + ' ' + subject[modifier.end():] if modifier else subject
    kind = bool(re.search(cases.KINDS[row['kind']], nominal, re.I))
    # A lending-and-return desk can correctly use "desk" as its head noun.
    if (row['kind'], row['other']) != ('loan', 'counter'):
        kind = kind and not re.search(cases.KINDS[row['other']], nominal, re.I)
    first, second = [bool(re.search(pattern, checks, re.I)) for pattern in row['checks']]
    return {'format': True, 'kind': bool(kind), 'modifier': bool(modifier), 'object': bool(kind and modifier),
            'first_check': first, 'second_check': second, 'complete': bool(kind and modifier and first and second)}


def grade(row, text):
    if row['id'].startswith('legacy/'):
        return {'complete': bool(terms.grade(row, text))}
    return grade_phrase(row, text)


def read_outputs(folder, plan):
    _, original = receipts.result(folder, 'baseline', plan)
    fit, in_memory = receipts.result(folder, 'fit', plan)
    reload, reloaded = receipts.result(folder, 'reload', plan)
    if (fit['initial'] == fit['weights'] or fit['weights'] != reload['weights'] or in_memory != reloaded
            or len(terms.read(folder / 'loss.json')) != RECIPE['steps']
            or fit['files'] != {name: file_hash(folder / 'candidate' / name) for name in terms.ASSETS}):
        raise ValueError('未能核對適配器更新、獨立重載及逐題原答。')
    return original, reloaded


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = terms.inputs(folder)
    old, new = read_outputs(folder, plan)
    base, _ = learned_models.verify_assets(plan['selection'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    counts = defaultdict(lambda: defaultdict(lambda: {'baseline': 0, 'candidate': 0, 'lost': 0, 'total': 0}))
    pairs = defaultdict(lambda: {'baseline': [], 'candidate': []})
    details = []
    for row, before, after in zip(suite['evaluation'], old, new, strict=True):
        roles = ('baseline', 'candidate')
        checked = {'id': row['id']}
        expected_ids = digest(trainer.tokens(tokenizer, row))
        for label, actual in zip(roles, (before, after), strict=True):
            if actual['id'] != row['id'] or actual['input_sha256'] != expected_ids:
                raise ValueError('原答與凍結的完整輸入不符。')
            reply = tokenizer.decode(actual['generated'], skip_special_tokens=True).strip()
            graded = grade(row, reply)
            if not actual['generated'] or actual['generated'][-1] != tokenizer.eos_token_id:
                graded = dict.fromkeys(graded, False)
            checked[label] = {'text': reply, 'scores': graded}
            if row['id'].startswith('fresh/'):
                pairs[row['scene'], row['wording']][label].append(graded['complete'])
        group = 'legacy/' + row['group'] if row['id'].startswith('legacy/') else row['group'] + '/' + row['wording']
        for metric, passed in checked['baseline']['scores'].items():
            updated = checked['candidate']['scores'][metric]
            aggregate = counts[group][metric]
            aggregate['total'] += 1
            aggregate['baseline'] += passed
            aggregate['candidate'] += updated
            aggregate['lost'] += passed and not updated
        details.append(checked)
    paired = {wording: {label: sum(all(scores[label]) for (_, w), scores in pairs.items() if w == wording)
                      for label in ('baseline', 'candidate')} for wording in ('direct', 'context')}
    gains = all(counts['fresh/' + wording]['complete']['candidate'] >= THRESHOLDS['unseen_complete_each_wording']
                and paired[wording]['candidate'] >= THRESHOLDS['unseen_both_objects_each_wording']
                for wording in paired)
    retained = sum(fields['complete']['lost'] for name, fields in counts.items() if name.startswith('legacy/'))
    save(folder / 'graded.json', details)
    report = {'counts': counts, 'paired': paired, 'graded': digest(details),
              'gates': {'transfer': gains, 'retention': retained <= THRESHOLDS['retention_losses']}}
    save(folder / 'scores.json', report)
    for group, fields in counts.items():
        print(group, dict(fields), flush=True)
    print(paired, report['gates'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', *terms.PHASES, 'score'))
    parser.add_argument('name')
    args = parser.parse_args()
    folder = local_folder(args.name)
    with (patch.object(terms, 'RECIPE', RECIPE), patch.object(terms, 'THRESHOLDS', THRESHOLDS),
          patch.object(terms.fixtures, 'make_suite', make_suite), patch.object(terms, 'check_split', check_split),
          patch.object(terms, 'source_hashes', source_hashes)):
        if args.phase == 'prepare':
            terms.prepare(folder)
        elif args.phase == 'score':
            score(folder)
        else:
            terms.run(folder, args.phase)


if __name__ == '__main__':
    main()
