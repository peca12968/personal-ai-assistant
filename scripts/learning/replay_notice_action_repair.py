"""Replay stored local-model answers through the normal notice delivery and backup path."""
import argparse
from contextlib import nullcontext
import json
from unittest.mock import patch

from assistant import artifacts, autonomy, backup, prose_revision
from assistant.acceptance import strict_json
from assistant.engine import Assistant
from assistant.store import Store
from scripts.learning import measure_notice_action_repair as trial
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest


class ReplayEngine:
    def __init__(self, *answers, prompt=None):
        self.answers = iter(answers)
        self.prompt = prompt

    def answer(self, prompt, cancel=None):
        if self.prompt is not None and self.prompt != prompt:
            raise ValueError('原答所用的提示與桌面入口不同。')
        return next(self.answers)


def artifact_action(tool, **args):
    return json.dumps({'tool': tool, 'args': args, 'note': '合成交付測試'}, ensure_ascii=False)


def evidence(folder):
    fixed = trial.read(folder / 'plan.json')
    generated = trial.read(folder / 'generated.json')
    if (fixed != trial.plan() or generated['plan_sha256'] != digest(fixed)
            or generated['rows'] != trial.read(folder / 'partial.json')):
        raise ValueError('固定題本、模型結果或來源不同。')
    pairs = {}
    for case, output in zip(fixed['rows'], generated['rows'], strict=True):
        if case['id'] != output['id'] or output['prompt_sha256'] != digest(case['prompt']) or not output['eos']:
            raise ValueError('模型原答的身分、完整提示或生成結束無法核對。')
        pairs[case['id']] = case, output['raw']
    return fixed['replay'], pairs


def file_case(area, case, raw, baseline):
    area.mkdir()
    store = Store(area / 'original/assistant.sqlite3')
    sid = store.new_session()
    name, target = '公告.txt', '雙語公告.txt'
    head, tail = '\ufeff' + case['source'], '\r\n工作代號 E-37。\t\r\n'
    original = autonomy.create_goal(store, sid, '建立合成原稿', file_delivery=True)
    source_engine = ReplayEngine(artifact_action('write_artifact', filename=name, content=head + tail),
                                 artifact_action('deliver', filenames=[name], report='已保存。'))
    if autonomy.run_goal(store, sid, original, source_engine)['status'] != 'report_ready':
        raise ValueError('無法交付合成原稿。')
    request = f'請用剛才交付的「{name}」。保留全部中文，只在第一行下方新增英文。另存為「{target}」。'
    Assistant(store, ReplayEngine('可接續這份公告。')).ask(sid, request)
    goal = autonomy.create_goal(store, sid, request, from_chat=True, file_delivery=True)
    guard = patch.object(prose_revision.Revision, 'repair_notice_action', return_value=None) if baseline else nullcontext()
    with guard:
        first = autonomy.run_goal(store, sid, goal, ReplayEngine(raw, prompt=case['prompt']), max_steps=1)
    step = first['steps'][0]
    result = {'id': case['id'], 'proposal': step['observation'].get(prose_revision.MARK, {}).get('proposal'),
              'status': first['status']}
    if step['action']['tool'] != 'write_artifact':
        return result
    saved = (artifacts.directory(store, goal) / target).read_bytes()
    prefix, suffix = (head + '\r\n').encode(), tail.encode()
    if not saved.startswith(prefix) or not saved.endswith(suffix):
        raise ValueError('存檔改動了原中文或行尾。')
    archive = backup.create_backup(store.path, area / 'draft.paibackup')['path']
    backup.restore_backup(archive, area / 'restored')
    restored = Store(area / 'restored/assistant.sqlite3')
    result['status'] = autonomy.run_goal(restored, sid, goal, ReplayEngine(), max_steps=1)['status']
    artifacts.rebuild(restored, sid, goal)
    if (artifacts.directory(restored, goal) / target).read_bytes() != saved:
        raise ValueError('還原交付與原存檔不同。')
    with restored.connect() as db:
        if artifacts.saved_delivery(db, sid, original, name)[1] != head + tail:
            raise ValueError('已交付原稿的證據不同。')
    backup.validate_database(restored.path)
    result['english'] = saved[len(prefix):-len(suffix)].decode()
    return result


def run(folder, phase):
    selected, pairs = evidence(folder)
    if phase == 'compare':
        compared = []
        for case, raw in pairs.values():
            value = strict_json(raw)
            english = value.get('translation') if isinstance(value, dict) else None
            changed = prose_revision.notice_action_translation.repair(case['source'], english)
            compared.append({'id': case['id'], 'group': case['group'], 'required': case['required_meaning'],
                             'action': case['action'], 'original': english, 'repair': changed})
        save(folder / 'compared.json', compared)
        print('notices', len(compared), 'changed', sum(row['repair'] is not None for row in compared), flush=True)
        return
    area = folder / ('files-' + phase)
    area.mkdir()
    results = []
    for cid in selected:
        case, raw = pairs[cid]
        result = file_case(area / cid.replace('/', '-'), case, raw, phase == 'before')
        results.append(result)
        save(area / 'partial.json', results)
        print(phase, cid, result['status'], flush=True)
    save(area / 'results.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('compare', 'before', 'after'))
    parser.add_argument('name')
    args = parser.parse_args()
    run(local_folder(args.name), args.phase)
