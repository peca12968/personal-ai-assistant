"""Replay archived preference scores and freeze a separate, shared-history holdout."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import local_models
from scripts.learning import train_preference_dialogue as archive
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


ARCHIVE = 'preference-dialogue-adapter-20261125'
PLANNED = 'preference-time-adapter-20261125'
SCENES = (
    ('石膏模具封裝', ('加棉層', '套硬盒', '包蜂巢紙', '放網袋'), ('E-19', 'B-71', 'H-53', 'C-28')),
    ('合唱譜頁編碼', ('按聲部分組', '按曲序編號', '按小節標記', '按夾層排序'), ('K-62', 'D-16', 'L-48', 'G-27')),
    ('玻璃底片數位化', ('存灰階圖', '存彩色圖', '存反相圖', '存雙層圖'), ('M-83', 'P-20', 'N-51', 'Q-29')),
    ('繩結樣本交接', ('綁成束交接', '逐件套袋', '放盤內交接', '夾板固定交接'), ('S-92', 'V-60', 'R-35', 'U-13')),
)
STATES = ('past', 'current', 'pending', 'default')
LABELS = 'ABCD'


def holdout_cases(system):
    for index, (topic, values, batches) in enumerate(SCENES):
        default, past, current, proposal = values
        past_batch, current_batch, pending_batch, regular_batch = batches
        notes = [
            f'{topic}預設{default}，例外限該批。',
            f'{past_batch} 定案{past}，已結案。',
            f'{pending_batch} 暫議{proposal}。',
            f'{current_batch} 定案{current}。',
            f'{regular_batch} 排程。',
        ]
        # Vary placement of the exception records without changing their authority.
        records = notes[1:4]
        shift = index % len(records)
        prefix = '\n'.join([notes[0], *records[shift:], *records[:shift], notes[4]])
        for state, batch, answer in zip(STATES, batches, (past, current, default, default), strict=True):
            for order in range(len(LABELS)):
                options = values[order:] + values[:order]
                choices = '，'.join(f'{label} {value}' for label, value in zip(LABELS, options, strict=True))
                question = f'{batch} 怎麼做？{choices}。只回代號。'
                yield {'id': f'timeline/held/{index}/{state}/{order}', 'group': 'timeline', 'role': state,
                       'messages': [system, {'role': 'user', 'content': prefix + '\n\n' + question}],
                       'expected': LABELS[options.index(answer)]}


def aggregate(rows):
    by_prompt, paired = defaultdict(Counter), defaultdict(Counter)
    scenes = defaultdict(lambda: defaultdict(list))
    for row, before, after in rows:
        _, _, scene, state, _ = row['id'].split('/')
        scenes[scene][state].append((before, after))
        for key in ('all', state):
            by_prompt[key].update(total=1, before=before, after=after)
    for states in scenes.values():
        for name, results in (*states.items(), ('all', [pair for values in states.values() for pair in values])):
            paired[name].update(total=1, before=all(old for old, _ in results), after=all(new for _, new in results))
    return {'prompts': dict(by_prompt), 'complete_scenes': dict(paired)}


def verified_archive(folder):
    plan, suite = (archive.focus.read(folder / name) for name in ('plan.json', 'suite.json'))
    worker = archive.focus.worker
    modules = (archive, archive.parent, worker, archive.focus.trainer, worker.approvals)
    sources = {Path(module.__file__).name: file_hash(Path(module.__file__)) for module in modules}
    parent_folder = local_folder(archive.PARENT)
    parent_plan = archive.focus.read(parent_folder / 'plan.json')
    parent_receipt, _ = worker.result(parent_folder, 'reload', parent_plan)
    if (plan['suite'] != digest(suite) or plan['sources'] != sources
            or plan['parent_receipt'] != digest(parent_receipt)
            or plan['starting_adapter']['weights'] != parent_receipt['weights']):
        raise ValueError('保存的題本、評分程式或父候選不符。')
    (base, before), (fit, fitted), (reload, after) = [worker.result(folder, phase, plan) for phase in worker.STAGES]
    if (base['weights'] != plan['starting_adapter']['weights'] or fit['weights'] == base['weights']
            or fit != reload or fitted != after or len(before) != len(suite['evaluation'])
            or len(after) != len(suite['evaluation'])
            or archive.focus.read(folder / 'candidate-files.json') != archive.focus.prior.assets(folder / 'candidate')):
        raise ValueError('已保存的基線、權重更新或獨立重載結果不符。')
    return plan, suite, base, reload, before, after


def freeze(destination):
    from transformers import AutoTokenizer

    plan, archive_suite, baseline, reloaded, before, after = verified_archive(local_folder(ARCHIVE))
    planned = local_folder(PLANNED)
    planned_plan = archive.focus.read(planned / 'plan.json')
    planned_suite = archive.focus.read(planned / 'suite.json')
    original_cases = archive_suite['evaluation']
    if (planned_plan['suite'] != digest(planned_suite) or planned_plan['parent_receipt'] != digest(reloaded)
            or planned_plan['starting_adapter']['weights'] != reloaded['weights']
            or planned_plan['model'] != plan['model'] or planned_plan['generation'] != plan['generation']
            or planned_suite['evaluation'][-len(original_cases):] != original_cases):
        raise ValueError('下一輪凍結題本與已驗證的父候選不符。')
    system = next(case for case in original_cases if case['id'] == 'preference-dialogue/held/0/confirmed/0')['messages'][0]
    fresh = list(holdout_cases(system))
    archive.focus.worker.approvals.check_split({**planned_suite, 'evaluation': [*planned_suite['evaluation'], *fresh]})
    previous_text = '\n'.join(message['content'] for split in planned_suite.values() for case in split
                              for message in case['messages'] if message['role'] != 'system')
    if any(topic in previous_text for topic, _, _ in SCENES):
        raise ValueError('未見工作與已凍結題本的對象重疊。')

    if local_models.select() != plan['model']['base']:
        raise ValueError('目前的固定底座與原本測量版本不符。')
    base = local_models.verify_base_assets(tokenizer_only=True)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    grader = archive.focus.prior.exact
    replay = [(case, grader(tokenizer, case, old)[0], grader(tokenizer, case, new)[0])
              for case, old, new in zip(original_cases, before, after, strict=True)
              if case['id'].startswith('preference-dialogue/held/')]
    if len(replay) != 24:
        raise ValueError('原本兩種選項順序的結果不全。')
    original_grade = archive.focus.read(local_folder(ARCHIVE) / 'graded.json')
    known = {row['id']: row['correct'] for row in original_grade}
    if any(known.get(case['id']) != [was, now] for case, was, now in replay):
        raise ValueError('重放評分與既有逐題分數不符。')
    prompt_tokens = {case['id']: archive.focus.trainer.tokens(tokenizer, case) for case in fresh}
    longest = max(len(prompt_tokens[case['id']]) + len(tokenizer.encode(case['expected'], add_special_tokens=False)) + 1
                  for case in fresh)
    if longest > 512:
        raise ValueError(f'新保留題含答案最長 {longest} tokens，超過 512。')
    token_digests = {case_id: digest(ids) for case_id, ids in prompt_tokens.items()}
    grading_modules = (archive.focus.trainer, archive.focus.prior, archive.focus.prior.prior)
    frozen_plan = {'archive': ARCHIVE, 'planned_study': PLANNED, 'archive_baseline': digest(baseline),
                   'archive_reloaded': digest(reloaded), 'planned_training_plan': digest(planned_plan),
                   'evaluation': digest(fresh), 'input_token_sha256': token_digests, 'generation': plan['generation'],
                   'base_selection': digest(plan['model']['base']), 'grader': 'exact_label_and_eos',
                   'grading_sources': {Path(module.__file__).name: file_hash(Path(module.__file__))
                                       for module in grading_modules}, 'source_sha256': file_hash(Path(__file__))}
    report = {'archived_scores': aggregate(replay), 'held_scenes': len(SCENES),
              'held_questions': len(fresh), 'longest_input_and_answer_tokens': longest}
    destination.mkdir()
    save(destination / 'holdout.json', fresh)
    save(destination / 'audit.json', report)
    save(destination / 'plan.json', frozen_plan)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    freeze(local_folder(parser.parse_args().name))


if __name__ == '__main__':
    main()
