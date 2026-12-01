"""Compare live local-model notice revisions with the same explicit terminology decisions."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts, autonomy, backup, goal_guidance, goal_replies, learned_models, local_models, prose_revision
from assistant.engine import Assistant
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_notice_action_repair import read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


CASES = (
    ('clinic-walk', '核對現場收件時段與掛號科別欄之後，才可僅供員工下載門診掛號表。',
     '門診掛號表', 'the walk-in clinic registration form', '現場收件時段',
     'the desk intake hours', 'the walk-in intake hours', 'registration specialty field'),
    ('clinic-referral', '檢查轉診受理起日及來源科別欄之後，才可開放公眾下載門診掛號表。',
     '門診掛號表', 'the referral registration form', '轉診受理起日',
     'the referral opening date', 'the first day of referral registration', 'referring specialty field'),
    ('captions-staff', '比對播放起始時間和譯者標籤後，才可僅供員工下載字幕對照檔。',
     '字幕對照檔', 'the interpreter subtitle comparison file', '播放起始時間',
     'the playback opening time', 'the playback start time', 'translator label'),
    ('captions-public', '檢查畫面切點與語者代碼之後，才可公開下載字幕對照檔。',
     '字幕對照檔', 'the audience caption comparison file', '畫面切點',
     'the video edit points', 'the video cut points', 'speaker codes'),
    ('tags-print', '核對定期保養排程及巡檢歸檔碼後，才可批量印製維修作業標籤。',
     '維修作業標籤', 'the preventive maintenance work tags', '定期保養排程',
     'the scheduled servicing plan', 'the preventive maintenance schedule', 'inspection archive code'),
    ('tags-production', '確認故障申報起始日與夜間通報分機後，才可大量製作維修作業標籤。',
     '維修作業標籤', 'the breakdown reporting tags', '故障申報起始日',
     'the fault declaration opening date', 'the first day for fault reports', 'overnight reporting extension'),
)
HELD = (
    ('archive-public', '核對音軌版本與語音授權編號後，才可開放公眾下載導覽聲音檔。',
     '導覽聲音檔', 'the self-guided tour narration recording', '音軌版本', '',
     'the public narration track edition', 'voice license ID'),
    ('archive-staff', '核對課程起始日期與館員編號後，才可僅供員工下載導覽聲音檔。',
     '導覽聲音檔', 'the docent training audio recording', '課程起始日期',
     'the course opening date', 'the course start date', 'museum staff ID'),
    ('carrier-print', '核對試排紙樣折線及作廢批次代碼後，才可批量印製夜間交接標記卡。',
     '夜間交接標記卡', 'the pharmacy transfer marker cards', '試排紙樣折線',
     '', 'the proof fold marks', 'voided batch code'),
    ('carrier-production', '比對封存盒代碼與生效起日後，才可大量製作夜間交接標記卡。',
     '夜間交接標記卡', 'the overnight equipment handoff marker cards', '封存盒代碼',
     'the archive box code', 'the sealed-box ID', 'effective start date'),
)


def plan(cohort):
    sources = (Path(__file__), Path(prose_revision.__file__), Path(prose_revision.notice_terms.__file__),
               Path(prose_revision.notice_action_translation.__file__), Path(autonomy.__file__))
    cases = [dict(zip(('id', 'source', 'subject', 'subject_en', 'field', 'initial', 'correction', 'independent'),
                      case, strict=True)) for case in (CASES if cohort == 'known' else HELD)]
    return {'cases': cases, 'cohort': cohort, 'sources': {path.name: file_hash(path) for path in sources},
            'selection': learned_models.select(local_models.ROOT / 'data', active=True),
            'rubric': 'Exact approved object and field names at each edition; unchanged independent phrase, action, '
                      'audience and temporal order; real file restoration and preservation of original bytes.'}


class ObservedLocal:
    def __init__(self, engine):
        self.engine = engine
        self.turns = []

    def describe(self):
        return self.engine.describe()

    def answer(self, prompt, cancel=None):
        answer = self.engine.answer(prompt, cancel)
        self.turns.append({'prompt': prompt, 'raw': answer})
        return answer


def save_note(store, sid, goal, content):
    view = goal_guidance.snapshot(store, sid, goal)
    goal_guidance.save(store, sid, goal, content, expected_fingerprint=view['fingerprint'])


def bytes_of(store, goal, name):
    return (artifacts.directory(store, goal) / name).read_bytes()


def translated(data, source, tail):
    head = (source + '\r\n').encode()
    end = tail.encode()
    if not data.startswith(head) or not data.endswith(end):
        raise ValueError('原文、BOM 或換行位元組不同。')
    return data[len(head):-len(end)].decode()


def file_case(folder, case, engine, phase):
    folder.mkdir()
    store = Store(folder / 'initial/assistant.sqlite3')
    sid = store.new_session()
    source = '\ufeff' + case['source'] + ' \t'
    tail = '\r\n獨立原文。\t\r\n'
    initial_name, final_name = '雙語公告.txt', '雙語公告第二版.txt'
    original = autonomy.create_goal(store, sid, '合成原稿', file_delivery=True)
    publisher = ReplayEngine(artifact_action('write_artifact', filename='公告.txt', content=source + tail),
                             artifact_action('deliver', filenames=['公告.txt'], report='已保存。'))
    if autonomy.run_goal(store, sid, original, publisher)['status'] != 'report_ready':
        raise ValueError('合成原稿未交付。')
    request = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
               '另存為「雙語公告.txt」。')
    Assistant(store, ReplayEngine('可以譯這份公告。')).ask(sid, request)
    goal = autonomy.create_goal(store, sid, request, from_chat=True, file_delivery=True)
    initial = f'「{case["subject"]}」英譯用「{case["subject_en"]}」。'
    if case['initial']:
        initial += f'「{case["field"]}」英譯用「{case["initial"]}」。'
    save_note(store, sid, goal, initial)
    observed = ObservedLocal(engine)
    guard = patch.object(prose_revision.Revision, 'notice_decision', return_value=None) if phase == 'before' else nullcontext()
    result = {'id': case['id'], 'inferences': observed.turns}
    with guard:
        draft = autonomy.run_goal(store, sid, goal, observed, max_steps=1)
        if draft['steps'][0]['action']['tool'] != 'write_artifact':
            result.update(draft_status=draft['status'], steps=draft['steps'])
            return result
        prior = bytes_of(store, goal, initial_name)
        result['draft'] = translated(prior, source, tail)
        save_note(store, sid, goal, f'「{case["field"]}」英譯更正為「{case["correction"]}」。')
        wait = autonomy.run_goal(store, sid, goal, ReplayEngine())
        if wait['status'] != 'needs_input' or '新檔名' not in wait['question']:
            raise ValueError('更正後無法核對另存檔名。')
        notes = goal_replies.snapshot(store, sid, goal)
        goal_replies.save(store, sid, goal, f'另存為「{final_name}」', expected_fingerprint=notes['fingerprint'])
        archive = backup.create_backup(store.path, folder / 'pending.paibackup')['path']
        backup.restore_backup(archive, folder / 'restored')
        restored = Store(folder / 'restored/assistant.sqlite3')
        delivered = autonomy.run_goal(restored, sid, goal, observed, max_steps=2)
    result.update(status=delivered['status'], steps=delivered['steps'])
    if delivered['status'] == 'report_ready':
        saved = bytes_of(restored, goal, final_name)
        result['final'] = translated(saved, source, tail)
        artifacts.rebuild(restored, sid, goal)
        if bytes_of(restored, goal, final_name) != saved or bytes_of(restored, goal, initial_name) != prior:
            raise ValueError('還原後的雙語檔案或較早草稿不同。')
    with restored.connect() as db:
        if artifacts.saved_delivery(db, sid, original, '公告.txt')[1] != source + tail:
            raise ValueError('原交付檔案已改變。')
    backup.validate_database(restored.path)
    return result


def run(folder, phase):
    frozen = read(folder / 'plan.json')
    if frozen != plan(frozen['cohort']):
        raise ValueError('案例、程式或本機模型已變更。')
    engine = LocalEngine(local_models.ROOT / 'data', active=True, recover_chat_budget=True)
    if engine.selection != frozen['selection']:
        raise ValueError('實際使用的本機模型不同。')
    area = folder / phase
    area.mkdir()
    outcomes = []
    for case in frozen['cases']:
        result = file_case(area / case['id'], case, engine, phase)
        save(area / (case['id'] + '.json'), result)
        outcomes.append(result)
        print(phase, case['id'], result.get('status'), len(result['inferences']), flush=True)
    if frozen != plan(frozen['cohort']):
        raise ValueError('測試期間的程式、案例或本機模型已改變。')
    save(area / 'results.json', outcomes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'before', 'after'))
    parser.add_argument('name')
    parser.add_argument('--cohort', choices=('known', 'held'), default='known')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.phase == 'prepare':
        folder.mkdir()
        save(folder / 'plan.json', plan(args.cohort))
    else:
        run(folder, args.phase)
