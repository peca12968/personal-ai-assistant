"""Retain the frozen scores and recognize focused either-or questions in a separate review."""
import argparse
from collections import Counter, defaultdict
import re

from scripts.learning import train_natural_clarifications as training
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest


def alternatives_question(case, answer):
    if (case['state'] != 'ambiguous' or len(answer) > 90 or not answer.endswith(('？', '?'))
            or any(c in answer[:-1] for c in '。；;！!\n？?') or training.benchmark.NEGATIVE.search(answer)
            or '還是' not in answer or case['field'] not in answer):
        return False
    first, second = answer[:-1].split('還是', 1)
    left, right = [re.findall(r'「([^」]+)」', part) for part in (first, second)]
    choices = {case['values'][0], case['values'][2]}
    first_choices = set(left) & choices
    second_choices = set(right) & choices
    return (len(first_choices) == len(second_choices) == 1 and first_choices != second_choices
            and re.search(r'(?:要|該|應)(?:用|填|選|採用)|哪一?(?:個|筆|份)|請問(?:是|用)', first) is not None)


def review(folder):
    from transformers import AutoTokenizer
    from assistant import learned_models

    plan, suite = training.verify(folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    # Preserve the initial machine scores and verify each retained response before reviewing.
    training.approvals.score(folder)
    reports = {}
    for phase in ('baseline', 'reload'):
        rows = training.approvals.read(folder / f'{phase}-answers.json')
        graded = training.approvals.read(folder / f'{phase}-graded.json')
        counts = defaultdict(Counter)
        additions = []
        for case, row, first in zip(suite['evaluation'], rows, graded, strict=True):
            ids = row['generated']
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            if case['id'] != first['id'] or row['id'] != first['id'] or answer != first['response']:
                raise ValueError('初始評分及原答無法核對。')
            revised = ids[-1] == tokenizer.eos_token_id and alternatives_question(case, answer)
            if revised and not first['valid']:
                additions.append(first['id'])
            counts[case['group']].update(total=1, original=first['valid'], revised=first['valid'] or revised)
        reports[phase] = {'counts': counts, 'added_ids': additions, 'answer_sha256': digest(rows)}
    save(folder / 'clarification-review.json', reports)
    return reports


if __name__ == '__main__':
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    args = parser.parse_args()
    print(json.dumps(review(local_folder(args.name)), ensure_ascii=False))
