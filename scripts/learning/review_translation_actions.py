"""A separate review of common passive forms in the frozen action experiment."""
import argparse
from collections import defaultdict
import re

from assistant.acceptance import strict_json
from scripts.learning import train_full_use_translation as study
from scripts.learning import translation_action_audit as original
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest


_PASSIVE = {
    'print': re.compile(r'\b(?:can|may|should|must) (?:only )?be (?:mass[- ]printed|batch[- ]printed|'
                        r'printed (?:in (?:bulk|batches|large runs)))\b',re.I),
    'manufacture': re.compile(r'\b(?:can|may|should|must) (?:only )?be (?:mass[- ]produced|'
                              r'(?:manufactured|produced) in bulk)\b',re.I),
    'public': re.compile(r'\b(?:(?:can|may|must|should) be (?:publicly downloaded|publicly downloadable|'
                         r'downloaded by (?:the )?(?:general )?public|made publicly available for download)|'
                         r'is publicly downloadable)\b',re.I),
    'staff': re.compile(r'\b(?:can|may|must|should) (?:only be downloaded by (?:authorized )?staff|'
                        r'be downloaded by (?:authorized )?staff only)\b',re.I),
}


def classified_action(text):
    active_form = original.classified_action(text)
    if active_form:
        return active_form
    action = original.delivered_action(text)
    if original._UNRESOLVED.search(action):
        return None
    matched = [kind for kind, pattern in _PASSIVE.items() if pattern.search(action)]
    return matched[0] if len(matched)==1 else None


def translation(text):
    try:
        value = strict_json(text)
    except ValueError:
        return None
    line = value.get('translation') if isinstance(value, dict) and set(value) == {'translation'} else None
    if isinstance(line, str) and len(line.splitlines()) == 1:
        return line
    return None


def review(row, text, previous):
    line = translation(text)
    if row['kind'] == 'action':
        action = row['action']
        required = list(row['required'])
        if row['scene'] == 'museum':
            required[0] = r'page.{0,16}(?:order|sequence)|pagination'
            required[2] = r'museum.*(?:guide|booklet|brochure|pamphlet)|(?:guide|booklet|brochure|pamphlet).*museum'
            required.append(r'first (?:print|edition)')
        details = bool(line and all(re.search(item, line, re.I) for item in required))
    else:
        action = study.AUDITS[row['id'].removeprefix('retest/')]
        details = previous['historical']
    passed = bool(line and classified_action(line) == action)
    return {'action': passed, 'details': details, 'complete': passed and details}


def run(folder):
    from transformers import AutoTokenizer

    plan, suite = study.inputs(folder)
    scored = study.read(folder / 'scores.json')
    raw = study.read(folder / 'graded.json')
    if digest(raw) != scored['graded']:
        raise ValueError('逐題保存結果與證據不同。')
    base, _ = study.learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    outputs = {}
    for stage, phase in (('before', 'baseline'), ('after', 'reload')):
        _, answers = study.continuation.result(folder, phase, plan)
        outputs[stage] = {answer['id']: answer for answer in answers}
    indexed = {record['id']: record for record in raw}
    report = []
    by_kind = defaultdict(lambda: {'total': 0, 'before': 0, 'after': 0, 'lost': 0})
    for row in suite['evaluation']:
        if row['kind'] != 'action' and row['id'].removeprefix('retest/') not in study.AUDITS:
            continue
        record = indexed[row['id']]
        measured = {}
        prompt_hash = digest(study.trainer.tokens(tokenizer, row))
        for stage, answers in outputs.items():
            answer = answers[row['id']]
            ids = answer['generated']
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            if answer['input_sha256'] != prompt_hash or text != record[stage]['text']:
                raise ValueError('比對的輸入或原答與固定題本不同。')
            measured[stage] = review(row, text, record[stage]['scores'])
            if not ids or ids[-1] != tokenizer.eos_token_id:
                measured[stage] = dict.fromkeys(measured[stage], False)
        totals = by_kind[row['kind']]
        totals['total'] += 1
        totals['before'] += measured['before']['complete']
        totals['after'] += measured['after']['complete']
        totals['lost'] += measured['before']['complete'] and not measured['after']['complete']
        report.append({'id': row['id'], 'review': measured, 'original': record})
    save(folder / 'review.json', {'plan': digest(plan), 'original': scored['graded'], 'groups': by_kind, 'rows': report})
    print(dict(by_kind), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    args = parser.parse_args()
    run(local_folder(args.name))
