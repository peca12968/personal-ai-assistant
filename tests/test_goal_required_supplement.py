import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from assistant import (artifacts, autonomy, goal_draft_cause_updates, goal_draft_explanation, goal_draft_gates, goal_draft_history, goal_draft_json,
                       goal_draft_rows, goal_guidance, goal_replies, goal_required_reads, goal_sources)
from assistant import goal_required_supplement
from assistant import goal_source_draft
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import EngineError
from assistant.store import Store
from test_autonomy import ScriptedEngine, action


class GoalRequiredSupplementTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = Store(self.root / 'state' / 'assistant.sqlite3')
        self.sid = self.store.new_session()

    def attach(self, path, content, *, sid=None):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding='utf-8')
        return self.store.attach_document(sid or self.sid, file)

    def waiting(self, *, named=False, delivery_request='交付清單 note.md。'):
        did = self.attach('register.txt', '工作桌：紫安桌。')
        directive = ('請完整讀取 register.txt 第 1 至 2 行。' if named
                     else f'請完整查讀 [D{did}:L1-L2]。')
        gid = autonomy.create_goal(self.store,self.sid,directive + delivery_request,file_delivery=True)
        history = ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=1),
            action('ask', question='register.txt 的匯入副本缺少第 2 行。請提供該行從第一字到最後一字的完整原文。',
                   partial_result=f'工作桌：紫安桌。[D{did}:L1]\n檢查動作：待查。'),
        )
        waiting = autonomy.run_goal(self.store,self.sid,gid,history,max_steps=2)
        self.assertEqual(waiting['status'],'needs_input')
        return did,gid,waiting

    def supplement(self,gid,old,new,*,missing=2,replacement=1,scope='目前問題'):
        view = goal_guidance.snapshot(self.store,self.sid,gid)
        content = f'補件 [D{old}:L{missing}] 改由 [D{new}:L{replacement}]\n請撤下{scope}。'
        return goal_guidance.save(self.store,self.sid,gid,content,expected_fingerprint=view['fingerprint'])

    def test_same_name_replacement_recovers_in_the_same_goal_and_restores_artifact(self):
        original,gid,pending = self.waiting(named=True)
        other = self.attach('unselected.txt','另案要求拆除樣本。')
        replacement = self.attach('supplement/register.txt','檢查動作：看封籤是否完整。')
        view = goal_guidance.snapshot(self.store,self.sid,gid)
        self.assertTrue(view['required_document_supplement'])
        self.assertFalse(view['sources_match'])
        self.supplement(gid,original,replacement)
        reopened = autonomy.get_goal(self.store,self.sid,gid,include_reply_positions=True)
        self.assertEqual(reopened['status'],'paused')
        self.assertEqual(reopened['steps'][:2], pending['steps'])
        self.assertEqual([row['document_id'] for row in reopened['sources']], [original,replacement])
        self.assertNotIn(other,[row['document_id'] for row in reopened['sources']])
        self.assertEqual(reopened['withdrawn_questions'][0]['question'],pending['question'])
        self.assertEqual(goal_required_reads.requirements(reopened),[(original,1,1),(replacement,1,1)])
        archive = create_backup(self.store.path,self.root/'before-reading.paibackup')
        restore_backup(archive['path'],self.root/'before-reading')
        copy = Store(self.root/'before-reading'/'assistant.sqlite3')
        self.assertEqual(autonomy.get_goal(copy,self.sid,gid),autonomy.get_goal(self.store,self.sid,gid))
        body = f'工作桌：紫安桌。[D{original}:L1]\n檢查動作：看封籤是否完整。[D{replacement}:L1] [更正#1]'
        engine = ScriptedEngine(
            action('write_artifact',filename='note.md',content='尚未讀取。'),
            action('write_artifact',filename='note.md',content=body),
            action('deliver',filenames=['note.md'],report='已交付。'),
        )
        finished = autonomy.run_goal(copy,self.sid,gid,engine,max_steps=3)
        self.assertEqual(finished['status'],'report_ready')
        self.assertEqual(finished['steps'][3]['action']['args']['ranges'],[
            {'document_id':replacement,'start_line':1,'end_line':1},
        ])
        self.assertEqual(finished['steps'][3]['observation']['required_read_recovery'],{'before_tool':'write_artifact'})
        done = create_backup(copy.path,self.root/'complete.paibackup')
        restore_backup(done['path'],self.root/'complete')
        restored = Store(self.root/'complete'/'assistant.sqlite3')
        artifacts.rebuild(restored,self.sid,gid)
        self.assertEqual((artifacts.directory(restored,gid)/'note.md').read_bytes(),body.encode('utf-8'))
        validate_database(restored.path)

    def test_partial_work_carries_another_missing_line_forward_with_separate_supplements(self):
        original = self.attach('notice.txt','工作桌：紫安桌。')
        gid = autonomy.create_goal(self.store,self.sid,f'完整查讀 [D{original}:L1-L3]。完成文字摘要。')
        before = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
            action('read',document_id=original,start_line=1,end_line=1),
            action('ask',question=f'請補上 D{original} 第2行的原文。'),
        ),max_steps=2)
        self.assertEqual(before['status'],'needs_input')
        first = self.attach('fix-a.txt','第一步：核對封籤。')
        self.supplement(gid,original,first)
        waiting = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
            action('ask',question=f'請補上 D{original} 第3行的原文。'),
            action('ask',question=f'請補上 D{original} 第3行的原文。',
                   partial_result=f'已知第一步核對封籤。[D{first}:L1] 工作桌紫安桌。[D{original}:L1]'),
        ),max_steps=2)
        self.assertEqual(waiting['status'],'needs_input')
        self.assertIn(f'[D{first}:L1]',waiting['partial_result'])
        last = self.attach('fix-b.txt','第二步：登記封籤碼。')
        self.supplement(gid,original,last,missing=3)
        done = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
            action('finish',report='已完成。'),
            action('finish',report=f'先核對封籤再登記。[D{first}:L1][D{last}:L1]'),
        ),max_steps=2)
        self.assertEqual(done['status'],'report_ready')
        self.assertEqual(len(done['withdrawn_questions']),2)
        validate_database(self.store.path)

    def test_a_long_replacement_is_read_in_pages_before_delivery(self):
        original,gid,_ = self.waiting()
        replacement = self.attach('long.txt','甲' * 10002 + '檢查動作：確認封籤。')
        self.supplement(gid,original,replacement)
        body = f'工作桌：紫安桌。[D{original}:L1]\n檢查動作：確認封籤。[D{replacement}:L1]'
        engine = ScriptedEngine(
            *(action('write_artifact',filename='note.md',content='提早定稿。') for _ in range(3)),
            action('write_artifact',filename='note.md',content=body),
            action('deliver',filenames=['note.md'],report='已交付。'),
        )
        done = autonomy.run_goal(self.store,self.sid,gid,engine,max_steps=5)
        self.assertEqual(done['status'],'report_ready')
        pages = [step['action']['args'] for step in done['steps'][3:6]]
        self.assertEqual(pages,[{'document_id':replacement,'line_number':1,'start_char':start}
                                for start in (1,4001,8001)])
        self.assertEqual((artifacts.directory(self.store,gid)/'note.md').read_text(encoding='utf-8'), body)
        validate_database(self.store.path)

    def test_prior_user_answer_remains_available_after_the_missing_line_is_replaced(self):
        original = self.attach('notice.txt','窗口：紫安桌。')
        gid = autonomy.create_goal(self.store,self.sid,f'先完整查讀 [D{original}:L1-L2]。')
        autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
            action('read',document_id=original,start_line=1,end_line=1),
            action('ask',question='本批實際簽收人是誰？'),
        ),max_steps=2)
        view = goal_replies.snapshot(self.store,self.sid,gid)
        goal_replies.save(self.store,self.sid,gid,'本批簽收人是溫寧。',expected_fingerprint=view['fingerprint'])
        before = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
            action('ask',question=f'請提供 D{original} 第 2 行的原文。',
                   partial_result='簽收人：溫寧。[補充#2]'),
        ),max_steps=1)
        self.assertEqual(before['status'],'needs_input')
        replacement = self.attach('provided.txt','須核對封籤。')
        self.supplement(gid,original,replacement)
        after = autonomy.get_goal(self.store,self.sid,gid)
        self.assertEqual(after['reply_sources'],before['reply_sources'])
        self.assertEqual([row['ask_sequence'] for row in after['withdrawn_questions']],[3])
        final = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
            action('read',document_id=replacement,start_line=1,end_line=1),
            action('finish',report=f'溫寧簽收 [補充#2]，核對封籤。[D{replacement}:L1]'),
        ),max_steps=2)
        self.assertEqual(final['status'],'report_ready')
        validate_database(self.store.path)

    def test_mismatched_missing_or_replacement_range_leaves_question_intact(self):
        original,gid,pending = self.waiting()
        replacement = self.attach('supplement.txt','檢查封籤。')
        another_sid = self.store.new_session()
        foreign = self.attach('foreign.txt','另案知會。',sid=another_sid)
        for args in ({'missing':1}, {'replacement':2}, {'scope':'分問「另一個問題？」'}):
            with self.subTest(args=args),self.assertRaises(ValueError):
                self.supplement(gid,original,replacement,**args)
        with self.assertRaises(ValueError):
            self.supplement(gid,original,foreign)
        refreshed = autonomy.get_goal(self.store,self.sid,gid)
        for key in ('sources','steps','status','question','notes'):
            self.assertEqual(refreshed[key],pending[key])
        validate_database(self.store.path)

    def test_readable_and_compound_questions_do_not_open_the_supplement_path(self):
        for trailing, question in (
            ('\n原公告已完整。','請補 register.txt 第 2 行的原文。'),
            ('','請提供 register.txt 第 2 行的原文。誰是簽收人？'),
        ):
            with self.subTest(trailing=trailing,question=question):
                if trailing:
                    original = self.attach('register.txt','工作桌：紫安桌。'+trailing)
                    gid = autonomy.create_goal(self.store,self.sid,f'先完整讀取 [D{original}:L2]。')
                    setup = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
                        action('read',document_id=original,start_line=1,end_line=2),
                        action('ask', question='請提供 register.txt 第 2 行的原文。'),
                    ),max_steps=2)
                    self.assertEqual(setup['status'],'needs_input')
                else:
                    # Use a distinct path and the actual stored document reference.
                    original = self.attach('branch/notice.txt','窗口：紫安桌。')
                    gid = autonomy.create_goal(self.store,self.sid,f'完整查讀 [D{original}:L2]。')
                    autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
                        action('ask',question=f'請提供 D{original} 第2行的原文。誰是簽收人？'),
                    ),max_steps=1)
                candidate = self.attach(f'fix-{gid}.txt','補件候選。')
                self.assertFalse(goal_guidance.snapshot(self.store,self.sid,gid).get('required_document_supplement'))
                with self.assertRaises(ValueError):
                    self.supplement(gid,original,candidate)

    def test_restore_rechecks_original_ask_and_selected_copy(self):
        original,gid,_ = self.waiting()
        replacement = self.attach('provided.txt','修訂資料。')
        self.supplement(gid,original,replacement)
        actual = autonomy.get_goal(self.store,self.sid,gid)
        action_step = actual['steps'][-1]
        self.assertEqual(action_step['action']['tool'],goal_sources.REQUIRED_SUPPLEMENT)
        obs = action_step['observation']
        sequence = action_step['sequence']
        for changed in ({'ask_sha256':'0'*64},{'replacement_line_count':7}):
            with self.subTest(changed=changed):
                with self.store.connect() as db:
                    db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                               (json.dumps({**obs,**changed},ensure_ascii=False),gid,sequence))
                with self.assertRaisesRegex(ValueError,'原文補件'):
                    validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(obs,ensure_ascii=False),gid,sequence))
        validate_database(self.store.path)
        self.store.detach_document(self.sid,replacement)
        validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps({**obs,'replacement_line_count':8},ensure_ascii=False),gid,sequence))
        with self.assertRaisesRegex(ValueError,'原文補件'):
            validate_database(self.store.path)

    def test_question_accepts_matching_filename_and_id_with_a_field_description(self):
        original = self.attach('roller-guide.txt','本輪工作桌。')
        gid = autonomy.create_goal(self.store,self.sid,f'先完整查讀 [D{original}:L3]。')
        question = f'請提供 roller-guide.txt（D{original}）第 3 行的正式檢修處置原文。'
        waiting = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(action('ask',question=question)),max_steps=1)
        self.assertEqual(waiting['status'],'needs_input')
        replacement = self.attach('fix.txt','正式檢修處置：換備用輪。')
        self.assertTrue(goal_guidance.snapshot(self.store,self.sid,gid)['required_document_supplement'])
        self.supplement(gid,original,replacement,missing=3)
        self.assertEqual(autonomy.get_goal(self.store,self.sid,gid)['status'],'paused')

        for malformed in (
            question.replace(f'（D{original}）',f'（D{replacement}）'),
            question.replace('的正式檢修處置','的正式檢修處置以及誰負責的'),
        ):
            with self.subTest(malformed=malformed):
                gid = autonomy.create_goal(self.store,self.sid,f'先完整查讀 [D{original}:L3]。')
                autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(action('ask',question=malformed)),max_steps=1)
                self.attach(f'{gid}.txt','補件候選。')
                self.assertFalse(goal_guidance.snapshot(self.store,self.sid,gid).get('required_document_supplement'))

    def test_supplement_question_accepts_a_matching_id_before_the_named_file(self):
        registry = self.attach('交付、位置.txt','本批交付位置')
        proof = self.attach('核對與簽收.txt','本批核對人：安楷。')
        for template,eligible in (
            ('請提供 D{target}「交付、位置.txt」第 2 行記載交付位置的原文。',True),
            ('請提供 D{other}「交付、位置.txt」第 2 行記載交付位置的原文。',False),
            ('請提供 D{target}「交付、位置.txt」（D{other}）第 2 行的交付位置原文。',False),
        ):
            with self.subTest(template=template):
                objective = f'先完整查讀 [D{registry}:L2] 和 [D{proof}:L1]。'
                gid = autonomy.create_goal(self.store,self.sid,objective)
                question = template.format(target=registry,other=proof)
                waiting = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
                    action('read',document_id=proof,start_line=1,end_line=1),
                    action('ask',question=question,partial_result=f'核對人：安楷。[D{proof}:L1]'),
                ),max_steps=2)
                self.assertEqual(waiting['status'],'needs_input')
                new = self.attach(f'new-{gid}.txt','當期交付位置：北樓收件匣。')
                snapshot = goal_guidance.snapshot(self.store,self.sid,gid)
                self.assertEqual(bool(snapshot.get('required_document_supplement')),eligible)
                if eligible:
                    self.supplement(gid,registry,new)
                    self.assertEqual(goal_required_reads.requirements(autonomy.get_goal(self.store,self.sid,gid)),[
                        (new,1,1),(proof,1,1),
                    ])
                    validate_database(self.store.path)
                else:
                    with self.assertRaises(ValueError):
                        self.supplement(gid,registry,new)

    def mismatched_supplement_waiting(self, *, question='請提供適用於 Q6 本輪的正式檢修處置原文。', cite=True,
                                    old_draft=False, keep_second_line=False, delivery_request='交付已核對的內容。'):
        original,gid,_ = self.waiting(delivery_request=delivery_request)
        content = '僅適用 Q5。請把檢修中的樣本移走。'
        if keep_second_line:
            content += '\n兩輪共同的送交箱：原梅箱。'
        wrong = self.attach('old/procedure.txt', content)
        self.supplement(gid,original,wrong)
        if keep_second_line:
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, f'完整查讀 [D{wrong}:L2]。',
                               expected_fingerprint=view['fingerprint'])
        reference = f'[D{wrong}:L1]' if cite else ''
        pending = [action('read',document_id=wrong,start_line=1,end_line=2 if keep_second_line else 1)]
        if old_draft:
            pending.append(action('write_artifact', filename='歷史草稿.json',
                                  content=fr'{{"處置":"Q5","來源":"\u005bD{wrong}:L1\u005d"}}'))
        pending.append(action('ask',question=question,partial_result=(
            f'工作桌：紫安桌。[D{original}:L1]\n檢修處置：待查，該補件僅適用 Q5。{reference}')))
        waiting = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(*pending),max_steps=len(pending))
        self.assertEqual(waiting['status'],'needs_input')
        return original,wrong,gid,waiting

    def test_replaces_a_read_inapplicable_supplement_and_restores_the_same_goal(self):
        original,wrong,gid,waiting = self.mismatched_supplement_waiting()
        new = self.attach('current/procedure.txt','Q6 正式處置：換備用輪。')
        stale = goal_guidance.snapshot(self.store,self.sid,gid)
        self.assertTrue(stale['required_supplement_correction'])
        unselected = self.attach('extra.txt','另案處置。')
        command = f'補件 [D{original}:L2] 改由 [D{new}:L1]\n請撤下目前問題。'
        with self.assertRaises(goal_guidance.StaleGuidance):
            goal_guidance.save(self.store,self.sid,gid,command,expected_fingerprint=stale['fingerprint'])
        for left,right,missing,new_line in ((original,new,1,1),(original,new,2,2),(original,wrong,2,1)):
            with self.subTest(left=left,right=right,missing=missing,new_line=new_line),self.assertRaises(ValueError):
                self.supplement(gid,left,right,missing=missing,replacement=new_line)
        self.assertEqual(autonomy.get_goal(self.store,self.sid,gid),waiting)
        self.supplement(gid,original,new)
        bound = autonomy.get_goal(self.store,self.sid,gid)
        self.assertEqual(bound['steps'][:-1],waiting['steps'])
        self.assertEqual([row['ask_sequence'] for row in bound['withdrawn_questions']],[2,5])
        self.assertEqual([row['document_id'] for row in bound['sources']],[original,wrong,new])
        self.assertNotIn(unselected,[row['document_id'] for row in bound['sources']])
        step = bound['steps'][-1]
        self.assertEqual(step['action']['args']['replaces'],3)
        self.assertEqual(goal_required_reads.requirements(bound),[(original,1,1),(new,1,1)])
        backup = create_backup(self.store.path,self.root/'corrected.paibackup')
        restore_backup(backup['path'],self.root/'corrected')
        copy = Store(self.root/'corrected'/'assistant.sqlite3')
        self.assertEqual(autonomy.get_goal(copy,self.sid,gid),bound)
        body = f'工作桌：紫安桌。[D{original}:L1]\n檢修處置：換備用輪。[D{new}:L1]'
        done = autonomy.run_goal(copy,self.sid,gid,ScriptedEngine(
            action('write_artifact',filename='note.md',content='尚未查讀。'),
            action('write_artifact',filename='note.md',content=body),
            action('deliver',filenames=['note.md'],report='已交付。'),
        ),max_steps=3)
        self.assertEqual(done['status'],'report_ready')
        self.assertEqual(done['steps'][-3]['action']['args']['ranges'],[
            {'document_id':new,'start_line':1,'end_line':1},
        ])
        backup = create_backup(copy.path,self.root/'complete.paibackup')
        restore_backup(backup['path'],self.root/'complete')
        restored = Store(self.root/'complete'/'assistant.sqlite3')
        artifacts.rebuild(restored,self.sid,gid)
        self.assertEqual((artifacts.directory(restored,gid)/'note.md').read_bytes(),body.encode('utf-8'))

        action_row = step['action']
        for invalid_parent in (2,True):
            with self.subTest(invalid_parent=invalid_parent):
                changed = {**action_row,'args':{**action_row['args'],'replaces':invalid_parent}}
                with copy.connect() as db:
                    db.execute('UPDATE autonomous_steps SET action_json=? WHERE goal_id=? AND sequence=?',
                               (json.dumps(changed,ensure_ascii=False),gid,step['sequence']))
                with self.assertRaisesRegex(ValueError,'原文補件'):
                    validate_database(copy.path)

    def test_superseded_citations_rejected_in_partial_json_and_old_delivery(self):
        original, old, gid, waiting = self.mismatched_supplement_waiting(old_draft=True, keep_second_line=True)
        old_file = artifacts.directory(self.store, gid) / '歷史草稿.json'
        old_bytes = old_file.read_bytes()
        selected = self.attach('current/procedure.txt', 'Q6 正式處置：換備用輪。')
        self.supplement(gid, original, selected)
        reopened = autonomy.get_goal(self.store, self.sid, gid)
        self.assertEqual(reopened['steps'][-1]['action']['args']['citation_scope_version'], 1)
        backup = create_backup(self.store.path)
        restore_backup(backup['path'], self.root / 'citation-scope')
        copy = Store(self.root / 'citation-scope' / 'assistant.sqlite3')
        final = json.dumps({'工作桌': f'紫安桌 [D{original}:L1]', '處置': f'換備用輪 [D{selected}:L1]',
                            '送交箱': f'原梅箱 [D{old}:L2]'}, ensure_ascii=False)
        stale = fr'{{"處置":"依舊版","來源":"\u005bD{old}:L1\u005d"}}'
        engine = ScriptedEngine(
            action('write_artifact', filename='新版.json', content=stale),
            action('ask', question='請確認處置。', partial_result=f'處置按舊稿。[D{old}:L1:C1-C3]'),
            action('write_artifact', filename='新版.json', content=stale),
            action('deliver', filenames=['歷史草稿.json'], report='交付現行處置。'),
            action('write_artifact', filename='新版.json', content=final),
            action('deliver', filenames=['新版.json'], report='完成交付。'),
        )
        blocked = autonomy.run_goal(copy, self.sid, gid, engine, max_steps=4)
        self.assertEqual(blocked['status'], 'paused')
        result = autonomy.run_goal(copy, self.sid, gid, engine, max_steps=2)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual([s['action']['tool'] for s in result['steps'][-6:]],
                         ['read_ranges', 'invalid', 'invalid', 'invalid', 'write_artifact', 'deliver'])
        self.assertEqual(result['steps'][-6]['action']['args']['ranges'],
                         [{'document_id': selected, 'start_line': 1, 'end_line': 1}])
        for step in result['steps'][-5:-2]:
            self.assertIn('已被補件取代', step['observation']['error'])
        self.assertEqual(result['steps'][:len(waiting['steps'])], waiting['steps'])
        prompt = json.loads(engine.prompts[-1].rsplit('\n目標與已觀察資料：\n', 1)[1])
        self.assertEqual(prompt['superseded_supplement_ranges'],
                         [{'document_id': old, 'start_line': 1, 'end_line': 1}])
        excerpts = [excerpt for step in prompt['steps'] for excerpt in step['observation'].get('excerpts', [])
                    if excerpt['document_id'] == old]
        self.assertEqual([(x['start_line'], x['end_line'], x['text']) for x in excerpts],
                         [(2, 2, 'L2: 兩輪共同的送交箱：原梅箱。')])
        with self.assertRaisesRegex(ValueError, '已被補件取代'):
            goal_required_supplement.check_current_citations(f'[D{old}:L1-L2]', prompt['superseded_supplement_ranges'])

        complete = create_backup(copy.path)
        restore_backup(complete['path'], self.root / 'citation-scope-final')
        restored = Store(self.root / 'citation-scope-final' / 'assistant.sqlite3')
        artifacts.rebuild(restored, self.sid, gid)
        directory = artifacts.directory(restored, gid)
        self.assertEqual((directory / '歷史草稿.json').read_bytes(), old_bytes)
        self.assertEqual((directory / '新版.json').read_bytes(), final.encode())
        last = result['steps'][-1]
        report = f'依舊處置。[D{old}:L1]'
        action_row = {**last['action'], 'args': {**last['action']['args'], 'report': report}}
        observation = {**last['observation'], 'report': report,
                       'citation_checks': [{'citation': f'[D{old}:L1]', 'range_valid': True}]}
        with restored.connect() as db:
            db.execute('UPDATE autonomous_steps SET action_json=?,observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(action_row, ensure_ascii=False), json.dumps(observation, ensure_ascii=False),
                        gid, last['sequence']))
            db.execute('UPDATE autonomous_goals SET result=? WHERE id=?', (report, gid))
        with self.assertRaisesRegex(ValueError, '已被補件取代'):
            validate_database(restored.path)

    def test_old_receipt_without_citation_scope_still_restores(self):
        original, old, gid, _ = self.mismatched_supplement_waiting()
        selected = self.attach('current/procedure.txt', 'Q6 正式處置：換備用輪。')
        bind = goal_required_supplement.bind_correction
        with patch.object(goal_required_supplement, 'bind_correction', side_effect=lambda *args: bind(*args, citation_scope=None)):
            self.supplement(gid, original, selected)
        content = f'處置依舊稿。[D{old}:L1]'
        with patch.object(goal_required_supplement, 'superseded_ranges', return_value=[]):
            historical = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename='原歷史.md', content=content),
                action('write_artifact', filename='原歷史.md', content=content),
                action('deliver', filenames=['原歷史.md'], report='已保存。')), max_steps=3)
        self.assertEqual(historical['status'], 'report_ready')
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'legacy-supplement')
        copy = Store(self.root / 'legacy-supplement' / 'assistant.sqlite3')
        artifacts.rebuild(copy, self.sid, gid)
        self.assertEqual((artifacts.directory(copy, gid) / '原歷史.md').read_bytes(), content.encode())

    def test_short_draft_reuses_reads_and_delivers_after_restore(self):
        original, old, gid, _ = self.mismatched_supplement_waiting(keep_second_line=True)
        selected = self.attach('current/procedure.txt', 'Q6 正式處置：換備用輪。')
        self.supplement(gid, original, selected)
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '定稿檔名為「本輪.md」。',
                           expected_fingerprint=view['fingerprint'])
        body = f'紫安桌。[D{original}:L1]\n送交原梅箱。[D{old}:L2]\n換備用輪。[D{selected}:L1]'
        engine = ScriptedEngine(action('write_artifact', filename='本輪.md', content='尚待查讀。'),
                                '交件\n' + body)
        saved = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=2)
        self.assertEqual([step['action']['tool'] for step in saved['steps'][-2:]], ['read_ranges', 'write_artifact'])
        self.assertIn(goal_source_draft.MARK, saved['steps'][-1]['observation'])
        self.assertNotIn('只能呼叫', engine.prompts[1])
        self.assertIn(f'共同的送交箱：原梅箱。 [D{old}:L2]', engine.prompts[1])
        self.assertNotIn('僅適用 Q5', engine.prompts[1])
        self.assertIn(f'Q6 正式處置：換備用輪。 [D{selected}:L1]', engine.prompts[1])
        draft = goal_source_draft.prepare(autonomy.get_goal(self.store, self.sid, gid))
        with self.assertRaisesRegex(ValueError, '只能選一種狀態'):
            draft.action('交件\n' + body + '\n\n待答  \n請再確認工作桌？')
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'source-draft')
        restored = Store(self.root / 'source-draft' / 'assistant.sqlite3')
        ready = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine())
        self.assertEqual(ready['status'], 'report_ready')
        self.assertEqual((artifacts.directory(restored, gid) / '本輪.md').read_bytes(), body.encode())
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute('''UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?)
                          WHERE goal_id=? AND sequence=?''',
                       ('$.' + goal_source_draft.MARK, 'wrong', gid, saved['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '保存的原文撰稿'):
            validate_database(restored.path)

    def test_short_review_asks_for_actual_gap_and_can_defer_to_other_tools(self):
        original, _, gid, _ = self.mismatched_supplement_waiting()
        selected = self.attach('current/procedure.txt', 'Q6 正式處置尚未核定。')
        self.supplement(gid, original, selected)
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '定稿檔名為「本輪.md」。',
                           expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine(action('write_artifact', filename='本輪.md', content='尚待查讀。'),
                                '續作',
                                action('read', document_id=selected, start_line=1, end_line=1),
                                f'待答\n請確認 Q6 的處置。\n工作桌：紫安桌。[D{original}:L1]')
        pending = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=3)
        self.assertEqual(pending['status'], 'needs_input')
        self.assertEqual(pending['question'], '請確認 Q6 的處置。')
        self.assertEqual(pending['partial_result'], f'工作桌：紫安桌。[D{original}:L1]')
        self.assertFalse(pending['artifacts'])
        self.assertIn('required_source_reads_complete', engine.prompts[2])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'source-draft-wait')
        restored = Store(self.root / 'source-draft-wait' / 'assistant.sqlite3')
        view = goal_replies.snapshot(restored, self.sid, gid)
        goal_replies.save(restored, self.sid, gid, 'Q6 處置已核定為清潔轉輪。', expected_fingerprint=view['fingerprint'])
        reply = autonomy.get_goal(restored, self.sid, gid)['reply_sources'][-1]['citation']
        result = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine(
            f'交件\n工作桌：紫安桌。[D{original}:L1]\n處置：清潔轉輪。{reply}'))
        self.assertEqual(result['status'], 'report_ready')
        validate_database(restored.path)

    def test_explicit_delivery_prerequisite_waits_for_linked_confirmation(self):
        original, old, gid, _ = self.mismatched_supplement_waiting(keep_second_line=True)
        selected = self.attach('current/procedure.txt', '本輪處置尚未核定。')
        self.supplement(gid, original, selected)
        for note in ('「處置」核定後才可交付。', '定稿檔名為「本輪.md」。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine(action('write_artifact', filename='本輪.md', content='提前交件。'))
        pending = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=2)
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(pending['status'], 'needs_input')
        self.assertEqual(pending['question'], '請提供「處置」的核定值（回覆「處置已核定為…」）。')
        self.assertFalse(pending['artifacts'])
        self.assertIn(f'紫安桌。 [D{original}:L1]', pending['partial_result'])
        self.assertIn(f'送交箱：原梅箱。 [D{old}:L2]', pending['partial_result'])
        self.assertNotIn(f'[D{old}:L1]', pending['partial_result'])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'source-draft-prerequisite')
        restored = Store(self.root / 'source-draft-prerequisite' / 'assistant.sqlite3')
        for provisional in ('還沒定。', '可能清潔轉輪。'):
            view = goal_replies.snapshot(restored, self.sid, gid)
            goal_replies.save(restored, self.sid, gid, provisional, expected_fingerprint=view['fingerprint'])
            pending = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine())
            self.assertEqual(pending['status'], 'needs_input')
            self.assertFalse(pending['artifacts'])
        view = goal_replies.snapshot(restored, self.sid, gid)
        goal_replies.save(restored, self.sid, gid, '本輪處置已核定為清潔轉輪。',
                          expected_fingerprint=view['fingerprint'])
        reply = autonomy.get_goal(restored, self.sid, gid)['reply_sources'][-1]['citation']
        body = f'紫安桌。[D{original}:L1]\n送交原梅箱。[D{old}:L2]\n處置：清潔轉輪。{reply}'
        result = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine(f'交件\n{body}'))
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual((artifacts.directory(restored, gid) / '本輪.md').read_bytes(), body.encode())
        validate_database(restored.path)

    def test_scoped_prerequisites_apply_only_formal_records_and_keep_other_answers(self):
        original, _, gid, _ = self.mismatched_supplement_waiting()
        selected = self.attach('current/procedure.txt',
                               '「甲區」的「批號」已核定為 A-10。「乙區」的「批號」尚未核定。統一從南門送交。')
        self.supplement(gid, original, selected)
        for note in ('「甲區」的「批號」與「乙區」的「批號」及「時段」核定後才可交件。',
                     '定稿檔名為「本輪.md」。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        first = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='本輪.md', content='提前交件。')), max_steps=2)
        self.assertEqual(first['status'], 'needs_input')
        self.assertTrue(first['question'].startswith('請提供「乙區」的「批號」'))
        self.assertIn(f'「甲區」的「批號」已核定為 A-10。 [D{selected}:L1]', first['partial_result'])
        self.assertIn(f'統一從南門送交 [D{selected}:L1]', first['partial_result'])
        self.assertIn(goal_source_draft.ASK_MARK, first['steps'][-1]['observation'])

        view = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid,
                          '「乙區」的「批號」已核定為 B-20。「乙區」的「批號」已核定為 B-21。'
                          '正式更正：「甲區」的「批號」改為 A-11。時段確認為午間。',
                          expected_fingerprint=view['fingerprint'])
        second = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine())
        self.assertEqual(second['status'], 'needs_input')
        self.assertEqual(second['question'], first['question'])
        receipt = second['reply_sources'][-1]['citation']
        self.assertIn(f'「甲區」的「批號」已核定為 A-11。 {receipt}', second['partial_result'])
        self.assertIn(f'「時段」已核定為 午間。 {receipt}', second['partial_result'])
        for value in ('A-10', 'B-20', 'B-21'):
            self.assertNotIn(value, second['partial_result'])
        self.assertFalse(second['artifacts'])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'source-draft-scoped')
        restored = Store(self.root / 'source-draft-scoped' / 'assistant.sqlite3')
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute('''UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?)
                          WHERE goal_id=? AND sequence=?''',
                       ('$.' + goal_source_draft.ASK_MARK, 'wrong', gid, second['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '已保存的交件提問'):
            validate_database(restored.path)

    def test_checked_rows_survive_full_tool_fallback_and_restore(self):
        original, old, gid, _ = self.mismatched_supplement_waiting(keep_second_line=True)
        selected = self.attach('current/procedure.txt',
                               '「甲區」的「批號」已核定為 A-10。「乙區」的「批號」已核定為 B-20。')
        self.supplement(gid, original, selected)
        for note in ('用 Markdown 表格交付。每列附來源。',
                     '「甲區」的「批號」和「乙區」的「批號」核定後才可交付。', '定稿檔名為「本輪.md」。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        wrong = f'甲區批號：A-10。[D{old}:L2]\n乙區批號：B-20。[D{selected}:L1]'
        engine = ScriptedEngine(action('write_artifact', filename='本輪.md', content='等查讀。'),
                                '續作', action('write_artifact', filename='本輪.md', content=wrong))
        rejected = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=2)
        self.assertFalse(rejected['artifacts'])
        self.assertEqual(rejected['steps'][-1]['action']['tool'], 'invalid')
        self.assertIn(f'「甲區」的「批號」已核定為 A-10。 [D{selected}:L1]', rejected['steps'][-1]['observation']['error'])
        self.assertIn('checked_draft_rows', engine.prompts[-1])

        table = ('| 對象 | 欄位 | 值 | 來源 |\n| --- | --- | --- | --- |\n'
                 f'| 甲區 | 批號 | A-10 | [D{selected}:L1] |\n| 乙區 | 批號 | B-20 | [D{selected}:L1] |')
        for format_error in ('```md\n' + table + '\n```', table + f'\n\n批號：A-10。[D{selected}:L1]',
                             table + f'\n\n乙區批號：B-20。[D{selected}:L1]'):
            rejected = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine('交件\n' + format_error), max_steps=1)
            self.assertEqual(rejected['steps'][-1]['action']['tool'], 'invalid')
            self.assertFalse(rejected['artifacts'])
        ready = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine('交件\n' + table), max_steps=2)
        self.assertEqual(ready['status'], 'report_ready')
        self.assertTrue(all(goal_source_draft.ROWS_MARK in step['observation'] for step in ready['steps'][-2:]))
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'source-draft-checked-rows')
        restored = Store(self.root / 'source-draft-checked-rows' / 'assistant.sqlite3')
        artifacts.rebuild(restored, self.sid, gid)
        self.assertEqual((artifacts.directory(restored, gid) / '本輪.md').read_bytes(), table.encode())
        with restored.connect() as db:
            db.execute('''UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?)
                          WHERE goal_id=? AND sequence=?''',
                       ('$.' + goal_source_draft.ROWS_MARK, 'wrong', gid, ready['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '已保存的逐列核對'):
            validate_database(restored.path)

    def test_complete_tagged_entries_compact_without_borrowing_other_sources(self):
        records = [{'對象': '東站', '欄位': '批號', '值': 'ED-23', '來源': '[D3:L1]'},
                   {'對象': '西站', '欄位': '批號', '值': 'WS-51', '來源': '[補充#8]'}]
        one_line = '名稱：東站批號，值：ED-23，來源：[D3:L1]'
        block = '欄位：「西站批號」\r\n核定值：WS-51\r\n依據：[補充#8]'
        result = goal_draft_rows.normalize(one_line + '\n\n' + block)
        self.assertEqual(result, '東站批號：ED-23 [D3:L1]\n「西站批號」：WS-51 [補充#8]')
        goal_draft_rows.validate(result, records)
        wrong = one_line.replace('[D3:L1]', '[補充#8]') + '\n' + block.replace('[補充#8]', '[D3:L1]')
        with self.assertRaisesRegex(ValueError, '核對現行值與來源'):
            goal_draft_rows.validate(goal_draft_rows.normalize(wrong), records)
        incomplete = '名稱：東站批號\n值：ED-23\n\n' + block
        self.assertEqual(goal_draft_rows.normalize(incomplete), incomplete)
        with self.assertRaisesRegex(ValueError, '缺少可逐列核對'):
            goal_draft_rows.validate(incomplete, records)

    def test_json_rows_verify_scoped_values_and_sources_through_delivery_and_restore(self):
        original, old, gid, _ = self.mismatched_supplement_waiting(keep_second_line=True)
        selected = self.attach('current/procedure.txt',
                               '「甲區」的「批號」已核定為 007。「乙區」的「批號」已核定為 010。')
        self.supplement(gid, original, selected)
        for note in ('「甲區」的「批號」和「乙區」的「批號」核定後才可交付。',
                     '定稿檔名為「本輪.md」。', '定稿檔名為「本輪.json」。',
                     '改用 JSON 陣列。每筆包含對象、欄位、值、來源。',
                     '正式更正：「乙區」的「批號」改為 011。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        correction = autonomy.get_goal(self.store, self.sid, gid)['guidance_sources'][-1]['citation']
        expected = [{'對象': '甲區', '欄位': '批號', '值': '007', '來源': f'[D{selected}:L1]'},
                    {'對象': '乙區', '欄位': '批號', '值': '011', '來源': correction}]
        wrong = [{**expected[0], '來源': correction}, {**expected[1], '來源': f'[D{selected}:L1]'}]
        engine = ScriptedEngine(action('write_artifact', filename='本輪.json', content='{}'), '續作',
                                action('write_artifact', filename='本輪.json', content=json.dumps(wrong)))
        rejected = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=2)
        self.assertEqual(rejected['steps'][-1]['action']['tool'], 'invalid')
        self.assertIn('JSON 現行值及來源', rejected['steps'][-1]['observation']['error'])
        self.assertIn('checked_json_keys', engine.prompts[-1])
        self.assertFalse(rejected['artifacts'])
        body = [{'對象': '', '欄位': '送交箱', '值': '原梅箱', '來源': f'[D{old}:L2]'}, *expected]
        escaped = json.dumps(body).replace('"[', '"\\u005b').replace(']"', '\\u005d"')
        raw = '```json\n' + escaped + '\n```'
        ready = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(raw), max_steps=2)
        self.assertEqual(ready['status'], 'report_ready')
        self.assertTrue(all(goal_source_draft.JSON_ROWS_MARK in step['observation'] for step in ready['steps'][-2:]))
        written = (artifacts.directory(self.store, gid) / '本輪.json').read_bytes()
        self.assertEqual(json.loads(written), body)
        self.assertIn(correction.encode(), written)
        self.assertFalse((artifacts.directory(self.store, gid) / '本輪.md').exists())
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'source-draft-json')
        restored = Store(self.root / 'source-draft-json' / 'assistant.sqlite3')
        artifacts.rebuild(restored, self.sid, gid)
        self.assertEqual((artifacts.directory(restored, gid) / '本輪.json').read_bytes(), written)
        with restored.connect() as db:
            db.execute('''UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?)
                          WHERE goal_id=? AND sequence=?''',
                       ('$.' + goal_source_draft.JSON_ROWS_MARK, 'wrong', gid, ready['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '已保存的逐列核對'):
            validate_database(restored.path)

    def test_json_contract_rejects_lost_leading_zero_duplicates_and_unscoped_rows(self):
        keys = ('subject', 'field', 'value', 'source')
        record = {'對象': '甲區', '欄位': '批號', '值': '007', '來源': '[D3:L1]'}
        row = dict(zip(keys, ('甲區', '批號', '007', '[D3:L1]')))
        self.assertEqual(goal_draft_json.validate(json.dumps([row]), [record], keys), [row])
        for report in ({'records': [row]}, [{**row, 'value': 7}], [row, row], [row, {**row, 'subject': ''}],
                       [{**row, 'source': '[D3:L1] [D2:L2]'}]):
            with self.subTest(report=report), self.assertRaises(ValueError):
                goal_draft_json.validate(json.dumps(report), [record], keys)

    def test_literal_json_requires_complete_unambiguous_fields_and_original_request(self):
        keys = ('對象', '欄位', '值', '來源')
        goal = {'objective': ('完整查讀 [D1:L1]。整理入櫃資料，列出共用的送交箱、甲架和乙架各自的代碼。'
                              '用 JSON 陣列。每筆包含對象、欄位、值、來源。'
                              '「甲架」的「代碼」與「乙架」的「代碼」核定後才可交件。')}
        confirmed = [{'對象': '甲架', '欄位': '代碼', '值': 'AA-10', '來源': '[D1:L1]'},
                     {'對象': '乙架', '欄位': '代碼', '值': 'BB-20', '來源': '[補充#8]'}]
        independent = [('各班共同有效的送交箱：灰木箱。', '[D2:L1]', True)]
        rows = goal_draft_json.literal_report(goal, keys, confirmed, independent)
        self.assertEqual([(row['對象'], row['欄位'], row['值']) for row in rows],
                         [('', '送交箱', '灰木箱'), ('甲架', '代碼', 'AA-10'), ('乙架', '代碼', 'BB-20')])
        self.assertIsNone(goal_draft_json.literal_report(goal, keys, confirmed, []))
        conflicting = [*independent, ('送交箱：白木箱。', '[D3:L5]', True)]
        self.assertIsNone(goal_draft_json.literal_report(goal, keys, confirmed, conflicting))
        for instruction in ('同時列出歷史值。', '依代碼安排巡檢步驟。'):
            amended = {**goal, 'guidance_sources': [{'content': instruction}]}
            self.assertIsNone(goal_draft_json.literal_report(amended, keys, confirmed, independent))
        summary = {'objective': goal['objective'].replace('整理入櫃資料，', '整理入櫃資料並寫摘要，')}
        self.assertIsNone(goal_draft_json.literal_report(summary, keys, confirmed, independent))

    def test_comparison_uses_latest_explicit_scope_and_json_fields(self):
        prefix = ('比較「甲區」的「批號」的歷史值與現行值。'
                  '「甲區」的「批號」與「乙區」的「批號」核定後才可交件。'
                  '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源。')
        revised = ('只比較「乙區」的「批號」的上一個不同的核定值與現行值。'
                   '每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。')
        goal = {'objective': prefix, 'guidance_sources': [{'content': revised, 'notes_start': 10}],
                'steps': [{'sequence': 6, 'action': {'tool': goal_sources.REQUIRED_SUPPLEMENT, 'args': {'replaces': 3}}}]}
        profile = goal_draft_history.requested(goal, '本輪.json')
        self.assertEqual(profile.targets, (('乙區', '批號'),))
        self.assertEqual(profile.keys[-1], '變更說明')
        self.assertTrue(profile.different)
        goal['guidance_sources'].append({'content': '每筆包含對象、欄位、值、來源。', 'notes_start': 20})
        self.assertIsNone(goal_draft_history.requested(goal, '本輪.json'))

    def test_history_question_replays_without_changing_the_live_value(self):
        original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
        selected = self.attach('current/procedure.txt', '「北架」的「批號」已核定為 N-28。')
        self.supplement(gid, original, selected)
        for note in ('「北架」的「批號」核定後才可交件。', '只比較「北架」的「批號」的歷史值與現行值。',
                     '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源。',
                     '定稿檔名為「本輪.json」。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        awaiting = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='本輪.json', content='{}')), max_steps=2)
        self.assertEqual(awaiting['status'], 'needs_input')
        self.assertIn('先前已核定的值', awaiting['question'])
        self.assertIn(f'N-28。 [D{selected}:L1]', awaiting['partial_result'])
        ask = awaiting['steps'][-1]
        self.assertIn(goal_source_draft.HISTORY_ASK_MARK, ask['observation'])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'source-draft-history')
        restored = Store(self.root / 'source-draft-history' / 'assistant.sqlite3')
        view = goal_replies.snapshot(restored, self.sid, gid)
        goal_replies.save(restored, self.sid, gid,
                          '「北架」的「批號」的歷史核定值為 N-13。「北架」的「批號」的歷史核定值為 N-16。',
                          expected_fingerprint=view['fingerprint'])
        waiting = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine())
        self.assertEqual(waiting['question'], awaiting['question'])
        self.assertFalse(waiting['artifacts'])
        self.assertNotIn('N-13', waiting['partial_result'])
        view = goal_replies.snapshot(restored, self.sid, gid)
        goal_replies.save(restored, self.sid, gid, '「北架」的「批號」的歷史核定值為 N-16。',
                          expected_fingerprint=view['fingerprint'])
        ready = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine(), max_steps=2)
        self.assertEqual(ready['status'], 'report_ready')
        expected = [{'對象': '北架', '欄位': '批號', '歷史值': 'N-16', '歷史來源': ready['reply_sources'][-1]['citation'],
                     '現行值': 'N-28', '現行來源': f'[D{selected}:L1]'}]
        self.assertEqual(json.loads((artifacts.directory(restored, gid) / '本輪.json').read_bytes()), expected)
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute('''UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?)
                          WHERE goal_id=? AND sequence=?''',
                       ('$.' + goal_source_draft.HISTORY_ASK_MARK, 'wrong', gid, ask['sequence']))
        with self.assertRaisesRegex(ValueError, '已保存的交件提問'):
            validate_database(restored.path)

    def test_selected_history_reads_exact_old_lines_and_rejects_forged_excerpts_on_restore(self):
        old = self.attach('archive/registry.txt',
                          '「南架」的「批號」已核定為 SP-43。\n「北架」的「批號」已核定為 NP-12。')
        original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
        current = self.attach('current/procedure.txt', '「北架」的「批號」已核定為 NP-28。')
        self.supplement(gid, original, current)
        for note in ('「北架」的「批號」核定後才可交件。', '只比較「北架」的「批號」的歷史值與現行值。',
                     f'「北架」的「批號」的歷史來源為 [D{old}:L1-L2]。',
                     '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源。',
                     '定稿檔名為「本輪.json」。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine(action('write_artifact', filename='本輪.json', content='{}'))
        result = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=4)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(len(engine.prompts), 1)
        read = result['steps'][-3]
        self.assertEqual(read['action']['args']['ranges'], [{'document_id': old, 'start_line': 1, 'end_line': 2}])
        self.assertNotIn(goal_source_draft.HISTORY_DOCUMENT_ASK_MARK, read['observation'])
        self.assertTrue(all(goal_source_draft.HISTORY_DOCUMENT_MARK in step['observation'] for step in result['steps'][-2:]))
        expected = [{'對象': '北架', '欄位': '批號', '歷史值': 'NP-12', '歷史來源': f'[D{old}:L2]',
                     '現行值': 'NP-28', '現行來源': f'[D{current}:L1]'}]
        self.assertEqual(json.loads((artifacts.directory(self.store, gid) / '本輪.json').read_bytes()), expected)
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'history-document')
        restored = Store(self.root / 'history-document' / 'assistant.sqlite3')
        validate_database(restored.path)
        forged = read['observation']['excerpts'][0]['text'].replace('NP-12', 'NP-91')
        with restored.connect() as db:
            db.execute('''UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?)
                          WHERE goal_id=? AND sequence=?''',
                       ('$.excerpts[0].text', forged, gid, read['sequence']))
        with self.assertRaisesRegex(ValueError, '已保存的逐列核對'):
            validate_database(restored.path)

    def test_change_explanation_keeps_scope_citations_and_uncertainty(self):
        field = goal_draft_gates.Field('批號', '北架')
        old, current = ('NP-12', '[D1:L1]'), ('NP-28', '[D4:L1]')
        unproven = [
            ('「北架」的「批號」盤點完後由 NP-12 改為 NP-28。', '[D4:L2]', True),
            ('「南架」的「批號」由 NP-12 改為 NP-28，原因是補印。', '[D4:L3]', True),
            ('「北架」的「批號」由 NP-06 改為 NP-12，原因是重編。', '[D4:L4]', True),
            ('「北架」的「批號」由 NP-12 改為 NP-28，原因是待工程部確認。', '[D4:L5]', True),
            ('「北架」的「批號」由 NP-12 改為 NP-28，原因是標籤破損。', '[D4:L6:C1-C29]', False),
        ]
        prefix = '「北架」的「批號」由 NP-12 [D1:L1] 改為 NP-28 [D4:L1]。'
        self.assertEqual(goal_draft_explanation.describe(field, old, current, unproven),
                         prefix + '已查讀的資料未交代變更原因。')
        proven = ('「北架」的「批號」由 NP-12 改為 NP-28。原因是標籤破損。', '[D4:L7]', True)
        self.assertEqual(goal_draft_explanation.describe(field, old, current, [*unproven, proven]),
                         prefix + '原文記載變更原因為「標籤破損」[D4:L7]。')
        competing = ('「北架」的「批號」因批次重編，由 NP-12 改為 NP-28。', '[D4:L8]', True)
        self.assertEqual(goal_draft_explanation.describe(field, old, current, [proven, competing]),
                         prefix + '原文對變更原因有不同說法（「標籤破損」[D4:L7]、「批次重編」[D4:L8]）。')
        self.assertEqual(goal_draft_explanation.describe(field, ('NP-28', old[1]), current, [proven]),
                         '「北架」的「批號」維持 NP-28（前次 [D1:L1]、現行 [D4:L1]）。')

    def test_comparison_replays_explanation_against_original_reason_lines(self):
        old = self.attach('archive/registry.txt', '「北架」的「批號」已核定為 NP-12。')
        original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
        current = self.attach('current/procedure.txt', '「北架」的「批號」已核定為 NP-28。\n'
                              '「北架」的「批號」由 NP-12 改為 NP-28，原因是標籤破損。')
        self.supplement(gid, original, current)
        for note in ('「北架」的「批號」核定後才可交件。', '只比較「北架」的「批號」的歷史值與現行值。',
                     f'「北架」的「批號」的歷史來源為 [D{old}:L1]。',
                     '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。',
                     '說明變更原因並附來源。', '定稿檔名為「本輪.json」。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        proposal = action('write_artifact', filename='本輪.json', content='{}')
        autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=1)
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, f'完整查讀 [D{current}:L2]。',
                           expected_fingerprint=view['fingerprint'])
        ready = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=4)
        self.assertEqual(ready['status'], 'report_ready')
        self.assertTrue(all(goal_source_draft.EXPLANATION_MARK in step['observation'] for step in ready['steps'][-2:]))
        report, = json.loads((artifacts.directory(self.store, gid) / '本輪.json').read_bytes())
        self.assertEqual(report['變更說明'], f'「北架」的「批號」由 NP-12 [D{old}:L1] 改為 NP-28 [D{current}:L1]。'
                         f'原文記載變更原因為「標籤破損」[D{current}:L2]。')
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'comparison-explanation')
        restored = Store(self.root / 'comparison-explanation' / 'assistant.sqlite3')
        step = ready['steps'][-4]
        excerpt, = step['observation']['excerpts']
        self.assertEqual((excerpt['document_id'], excerpt['start_line'], excerpt['end_line']), (current, 2, 2))
        with restored.connect() as db:
            db.execute('''UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?)
                          WHERE goal_id=? AND sequence=?''',
                       ('$.excerpts[0].text', excerpt['text'].replace('標籤破損', '批次重編'), gid, step['sequence']))
        with self.assertRaisesRegex(ValueError, '已保存的逐列核對'):
            validate_database(restored.path)

    def test_rephrase_selects_approved_wording_and_handles_invalid_output_or_stop(self):
        old = self.attach('archive/registry.txt', '「北架」的「批號」已核定為 NP-12。')
        original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
        current = self.attach('current/procedure.txt', '「北架」的「批號」已核定為 NP-12。')
        self.supplement(gid, original, current)
        for note in ('「北架」的「批號」核定後才可交件。', '只比較「北架」的「批號」的歷史值與現行值。',
                     f'「北架」的「批號」的歷史來源為 [D{old}:L1]。',
                     '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。',
                     '說明變更原因並附來源。', '用口語重述變更說明。', '定稿檔名為「本輪.json」。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        proposal = action('write_artifact', filename='本輪.json', content='{}')
        autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=1)
        archive = create_backup(self.store.path)

        def unavailable():
            raise EngineError('逾時', 'timeout')

        def cancelled():
            raise EngineError('停止', 'cancelled')

        cases = [('selected', 'B', 'B'), ('malformed', '這次因盤點所以有變。', 'A'),
                 ('timeout', unavailable, 'A'), ('cancelled', cancelled, None)]
        for label, response, choice in cases:
            with self.subTest(label=label):
                restore_backup(archive['path'], self.root / label)
                store = Store(self.root / label / 'assistant.sqlite3')
                engine = ScriptedEngine(response)
                result = autonomy.run_goal(store, self.sid, gid, engine, max_steps=3)
                self.assertEqual(len(engine.prompts), 1)
                if choice is None:
                    self.assertEqual(result['status'], 'paused')
                    self.assertFalse(result['artifacts'])
                    continue
                self.assertEqual(result['status'], 'report_ready')
                self.assertTrue(all(goal_source_draft.REPHRASE_MARK in step['observation'] for step in result['steps'][-2:]))
                alternatives, = json.loads(engine.prompts[0].split('\n', 1)[1])
                saved, = json.loads((artifacts.directory(store, gid) / '本輪.json').read_bytes())
                self.assertEqual(saved['變更說明'], alternatives[choice])
                self.assertEqual((saved['歷史來源'], saved['現行來源']), (f'[D{old}:L1]', f'[D{current}:L1]'))
                validate_database(store.path)

    def test_formal_cause_correction_checks_unread_original_before_rephrasing(self):
        label = '「北架」的「批號」'
        old = self.attach('archive/registry.txt', f'{label}已核定為 NP-12。')
        cause = self.attach('active/cause.txt', f'{label}由 NP-12 改為 NP-28，原因是換標。')
        original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
        current = self.attach('current/procedure.txt', f'{label}已核定為 NP-28。')
        self.supplement(gid, original, current)
        correction = f'正式更正{label}由 NP-12 改為 NP-28 的原因 [D{cause}:L1] 為「標籤破損」。'
        for note in (f'{label}核定後才可交件。', f'只比較{label}的歷史值與現行值。',
                     f'{label}的歷史來源為 [D{old}:L1]。',
                     '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。',
                     '說明變更原因並附來源。', '用口語重述變更說明。', '定稿檔名為「本輪.json」。', correction):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        proposal = action('write_artifact', filename='本輪.json', content='{}')
        autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=1)
        engine = ScriptedEngine('B')
        result = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=3)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual([row['document_id'] for row in result['steps'][-3]['action']['args']['ranges']], [old, cause])
        self.assertTrue(all(goal_source_draft.CAUSE_MARK in row['observation'] for row in result['steps'][-2:]))
        stamp = next(row['citation'] for row in result['guidance_sources'] if row['content'] == correction)
        saved, = json.loads((artifacts.directory(self.store, gid) / '本輪.json').read_bytes())
        options, = json.loads(engine.prompts[0].split('\n', 1)[1])
        self.assertEqual(saved['變更說明'], options['B'])
        self.assertIn(f'「標籤破損」{stamp}', saved['變更說明'])
        self.assertNotIn('換標', saved['變更說明'])
        validate_database(self.store.path)

    def test_reason_correction_does_not_adopt_pending_cause_as_a_literal(self):
        field = goal_draft_gates.Field('批號', '北架')
        directive = f'正式更正{field.label}由 NP-12 改為 NP-28 的原因 [D3:L1] 為「待工程部確認」'
        self.assertIsNone(goal_draft_cause_updates.parse(directive, {field.label: field}, '[更正#12]'))

    def test_cancel_reason_correction_restores_only_its_verified_source(self):
        label = '「北架」的「批號」'
        old = self.attach('archive/registry.txt', f'{label}已核定為 NP-12。')
        cause_text = f'{label}由 NP-12 改為 NP-28，原因是換標。'
        cause = self.attach('active/cause.txt', cause_text)
        independent = self.attach('active/duplicate.txt', cause_text)
        original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
        current = self.attach('current/procedure.txt', f'{label}已核定為 NP-28。')
        self.supplement(gid, original, current)
        correction = f'正式更正{label}由 NP-12 改為 NP-28 的原因 [D{cause}:L1] 為「標籤破損」。'

        def note(store, content):
            view = goal_guidance.snapshot(store, self.sid, gid)
            goal_guidance.save(store, self.sid, gid, content, expected_fingerprint=view['fingerprint'])
            sources = autonomy.get_goal(store, self.sid, gid)['guidance_sources']
            return sources[-1]['citation']

        for item in (f'{label}核定後才可交件。', f'只比較{label}的歷史值與現行值。',
                     f'{label}的歷史來源為 [D{old}:L1]。', f'完整查讀 [D{independent}:L1]。',
                     '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。',
                     '說明變更原因並附來源。', '定稿檔名為「本輪.json」。'):
            note(self.store, item)
        stamp = note(self.store, correction)
        proposal = action('write_artifact', filename='本輪.json', content='{}')
        staged = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=1)
        self.assertEqual(staged['steps'][-1]['action']['tool'], 'read_ranges')
        archive = create_backup(self.store.path)

        cancel = f'取消 {stamp} 對{label}的原因更正。'
        for scenario in ('direct', 'withdraw-after-cancel', 'repair-target'):
            with self.subTest(scenario=scenario):
                area = self.root / scenario
                restore_backup(archive['path'], area)
                store = Store(area / 'assistant.sqlite3')
                if scenario == 'repair-target':
                    note(store, f'取消 [更正#9999] 對{label}的原因更正。')
                    waiting = autonomy.run_goal(store, self.sid, gid, ScriptedEngine(), max_steps=4)
                    self.assertEqual(waiting['status'], 'needs_input', waiting['steps'][-1]['observation'])
                    self.assertIn('要取消的原因更正編號「更正#9999」', waiting['question'])
                    self.assertIn('NP-28', waiting['partial_result'])
                    self.assertIn(goal_source_draft.CAUSE_CANCELLATION_ASK_MARK,
                                  waiting['steps'][-1]['observation'])
                    view = goal_replies.snapshot(store, self.sid, gid)
                    goal_replies.save(store, self.sid, gid, '可能是另一筆。', expected_fingerprint=view['fingerprint'])
                    repeated = autonomy.run_goal(store, self.sid, gid, ScriptedEngine(), max_steps=1)
                    self.assertEqual(repeated['question'], waiting['question'])
                    self.assertEqual(repeated['status'], 'needs_input')
                    pending = create_backup(store.path, area / 'pending.paibackup')
                    restore_backup(pending['path'], area / 'pending')
                    store = Store(area / 'pending/assistant.sqlite3')
                    view = goal_replies.snapshot(store, self.sid, gid)
                    goal_replies.save(store, self.sid, gid, cancel, expected_fingerprint=view['fingerprint'])
                    citation = autonomy.get_goal(store, self.sid, gid)['reply_sources'][-1]['citation']
                else:
                    citation = note(store, cancel)
                if scenario == 'withdraw-after-cancel':
                    note(store, f'撤回{label}的原因 [D{cause}:L1]。')
                result = autonomy.run_goal(store, self.sid, gid, ScriptedEngine(), max_steps=5)
                self.assertEqual(result['status'], 'report_ready')
                self.assertTrue(all(goal_source_draft.CAUSE_CANCELLATION_MARK in step['observation']
                                    for step in result['steps'][-2:]))
                path = artifacts.directory(store, gid) / '本輪.json'
                saved, = json.loads(path.read_bytes())
                self.assertEqual((saved['歷史值'], saved['現行值']), ('NP-12', 'NP-28'))
                expected = (f'[D{independent}:L1]' if scenario == 'withdraw-after-cancel'
                            else f'[D{cause}:L1] [D{independent}:L1]')
                self.assertIn(f'「換標」{expected}。', saved['變更說明'])
                self.assertIn(f'取消原因更正的紀錄見{citation}。', saved['變更說明'])
                self.assertNotIn('標籤破損', saved['變更說明'])
                self.assertNotIn(stamp, saved['變更說明'])
                complete = create_backup(store.path, area / 'complete.paibackup')
                restore_backup(complete['path'], area / 'complete')
                restored = Store(area / 'complete/assistant.sqlite3')
                artifacts.rebuild(restored, self.sid, gid)
                self.assertEqual((artifacts.directory(restored, gid) / path.name).read_bytes(), path.read_bytes())

    def test_reference_withdrawal_asks_when_same_line_proves_approval_and_cause(self):
        label = '「北架」的「批號」'
        old = self.attach('archive/registry.txt', f'{label}已核定為 NP-12。')
        original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
        current = self.attach('current/procedure.txt', f'{label}已核定為 NP-28。{label}由 NP-12 改為 NP-28，原因是換標。')
        source = f'[D{current}:L1]'
        self.supplement(gid, original, current)
        for note in (f'{label}核定後才可交件。', f'只比較{label}的歷史值與現行值。',
                     f'{label}的歷史來源為 [D{old}:L1]。',
                     '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。',
                     '說明變更原因並附來源。', '定稿檔名為「本輪.json」。',
                     f'先把{source} 那一項擱下，其餘照原樣。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        proposal = action('write_artifact', filename='本輪.json', content='{}')
        staged = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=1)
        self.assertEqual(staged['steps'][-1]['action']['tool'], 'read_ranges')
        waiting = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=3)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertFalse(waiting['artifacts'])
        self.assertIn('只撤回原因', waiting['question'])
        self.assertIn('NP-28', waiting['partial_result'])
        view = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid, f'{source} 只撤回原因', expected_fingerprint=view['fingerprint'])
        result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=3)
        self.assertEqual(result['status'], 'report_ready')
        saved, = json.loads((artifacts.directory(self.store, gid) / '本輪.json').read_bytes())
        self.assertEqual((saved['現行值'], saved['現行來源']), ('NP-28', source))
        self.assertNotIn('換標', saved['變更說明'])
        self.assertIn('已撤回的原因紀錄見' + result['reply_sources'][-1]['citation'], saved['變更說明'])
        validate_database(self.store.path)

    def test_named_withdrawal_focus_reads_the_whole_pinned_document_before_binding(self):
        label = '「北架」的「批號」'
        for scenario in ('unique', 'same-name', 'two-lines', 'unknown', 'approval'):
            with self.subTest(scenario=scenario):
                self.sid = self.store.new_session()
                old = self.attach(f'{scenario}/archive/registry.txt', f'{label}已核定為 NP-12。')
                cause = f'{label}由 NP-12 改為 NP-28，原因是換標。'
                last = (f'{label}由 NP-12 改為 NP-28，原因是盤點。' if scenario == 'two-lines'
                        else '備註：值沿用本期核定。')
                named = self.attach(f'{scenario}/active/原因單.txt', cause + '\n' + last)
                if scenario == 'same-name':
                    self.attach(f'{scenario}/other/原因單.txt', f'{label}由 NP-12 改為 NP-28，原因是換袋。')
                original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
                current = self.attach(f'{scenario}/current/核定附件.txt', f'{label}已核定為 NP-28。')
                self.supplement(gid, original, current)
                source = f'[D{named}:L1]'
                focus = {
                    'unique': '先談「原因單」那條理由。',
                    'unknown': '先談「另一份原件」那條理由。',
                    'approval': '接著請看「核定附件」的核定紀錄。',
                }.get(scenario, '先談「原因單.txt」那條理由。')
                earlier_focus = (f'先談 {source} 那條理由。',) if scenario == 'same-name' else ()
                for note in (f'{label}核定後才可交件。', f'只比較{label}的歷史值與現行值。',
                             f'{label}的歷史來源為 [D{old}:L1]。', f'完整查讀 {source}。',
                             '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。',
                             '說明變更原因並附來源。', '定稿檔名為「本輪.json」。', *earlier_focus, focus,
                             '那筆先擱下，別的都照舊。'):
                    view = goal_guidance.snapshot(self.store, self.sid, gid)
                    goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
                proposal = action('write_artifact', filename='本輪.json', content='{}')
                staged = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=1)
                self.assertEqual(staged['steps'][-1]['action']['tool'], 'read_ranges')
                result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=4)
                first_status = 'report_ready' if scenario == 'unique' else 'needs_input'
                self.assertEqual(result['status'], first_status, result['steps'][-1]['observation'])
                if scenario in ('unique', 'two-lines'):
                    self.assertTrue(any(
                        step['action']['tool'] == 'read_ranges' and any(
                            entry['document_id'] == named and entry['end_line'] == 2
                            for entry in step['action']['args']['ranges'])
                        for step in result['steps'][len(staged['steps']):]))
                if scenario != 'unique':
                    self.assertIn(goal_source_draft.NAMED_FOCUS_ASK_MARK, result['steps'][-1]['observation'])
                    self.assertFalse(result['artifacts'])
                    question = '的核定值' if scenario == 'approval' else '要撤回哪筆紀錄'
                    self.assertIn(question, result['question'])
                if scenario == 'two-lines':
                    view = goal_replies.snapshot(self.store, self.sid, gid)
                    goal_replies.save(self.store, self.sid, gid, f'[D{current}:L1]', expected_fingerprint=view['fingerprint'])
                    repeated = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=2)
                    self.assertEqual(repeated['question'], result['question'])
                    self.assertFalse(repeated['artifacts'])
                    pending = create_backup(self.store.path)
                    restore_backup(pending['path'], self.root / 'pending-name-focus')
                    store = Store(self.root / 'pending-name-focus/assistant.sqlite3')
                    view = goal_replies.snapshot(store, self.sid, gid)
                    goal_replies.save(store, self.sid, gid, source, expected_fingerprint=view['fingerprint'])
                    result = autonomy.run_goal(store, self.sid, gid, ScriptedEngine(), max_steps=3)
                    self.assertEqual(result['status'], 'report_ready')
                    text, = json.loads((artifacts.directory(store, gid) / '本輪.json').read_bytes())
                    self.assertIn('盤點', text['變更說明'])
                    self.assertNotIn('換標', text['變更說明'])
                    self.assertEqual(text['現行來源'], f'[D{current}:L1]')
                    validate_database(store.path)
                if scenario == 'unique':
                    self.assertTrue(all(goal_source_draft.NAMED_FOCUS_MARK in step['observation']
                                        for step in result['steps'][-2:]))
                    text, = json.loads((artifacts.directory(self.store, gid) / '本輪.json').read_bytes())
                    self.assertNotIn('換標', text['變更說明'])
                    self.assertEqual(text['現行來源'], f'[D{current}:L1]')
                validate_database(self.store.path)

    def test_withdrawal_uses_work_aliases_in_order_and_rechecks_named_replies(self):
        who = '「北架」的「批號」'
        for case in ('alias-by-name', 'duplicate-names', 'rebind-before', 'rebind-after', 'rebind-after-action',
                     'collision', 'invalid-rebind', 'named-reply'):
            with self.subTest(case=case):
                self.sid = self.store.new_session()
                old = self.attach(f'{case}/archive/registry.txt', f'{who}已核定為 NP-12。')
                left = self.attach(f'{case}/first/原因單.txt', f'{who}由 NP-12 改為 NP-28，原因是換標。')
                other_name = '原因單.txt' if case == 'duplicate-names' else '另件.txt'
                second_text = f'{who}由 NP-12 改為 NP-28，原因是換袋。'
                if case == 'named-reply':
                    second_text += f'\n{who}由 NP-12 改為 NP-28，原因是盤點。'
                right = self.attach(f'{case}/second/{other_name}', second_text)
                original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
                current = self.attach(f'{case}/current/核定附件.txt', f'{who}已核定為 NP-28。')
                self.supplement(gid, original, current)
                alias = f'這份工作的「本期原件」指 [D{left}]。'
                rebind = f'這份工作的「本期原件」指 [D{right}]。'
                focus = '先談「本期原件」那條理由。'
                withdraw = '那筆先擱下，別的都照舊。'
                controls = {
                    'alias-by-name': ('這份工作的「本期原件」指「原因單.txt」。', focus),
                    'duplicate-names': (rebind, focus),
                    'rebind-before': (alias, rebind, focus),
                    'rebind-after': (alias, focus, rebind),
                    'rebind-after-action': (alias, focus, withdraw, rebind),
                    'collision': (f'這份工作的「原因單」指 [D{right}]。', '先談「原因單」那條理由。'),
                    'invalid-rebind': (alias, '這份工作的「本期原件」指 [D9999]。', focus),
                    'named-reply': ('先談「另件」那條理由。',),
                }[case]
                if case != 'rebind-after-action':
                    controls += (withdraw,)

                def note(store, text):
                    view = goal_guidance.snapshot(store, self.sid, gid)
                    goal_guidance.save(store, self.sid, gid, text, expected_fingerprint=view['fingerprint'])

                def reply(store, text):
                    view = goal_replies.snapshot(store, self.sid, gid)
                    goal_replies.save(store, self.sid, gid, text, expected_fingerprint=view['fingerprint'])

                for item in (f'{who}核定後才可交件。', f'只比較{who}的歷史值與現行值。',
                             f'{who}的歷史來源為 [D{old}:L1]。',
                             f'完整查讀 [D{left}:L1]。', f'完整查讀 [D{right}:L1]。',
                             '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。',
                             '說明變更原因並附來源。', '定稿檔名為「本輪.json」。',
                             *controls):
                    note(self.store, item)
                proposal = action('write_artifact', filename='本輪.json', content='{}')
                staged = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=1)
                self.assertEqual(staged['steps'][-1]['action']['tool'], 'read_ranges')
                store = self.store
                result = autonomy.run_goal(store, self.sid, gid, ScriptedEngine(), max_steps=4)
                if case in ('rebind-after', 'collision', 'invalid-rebind', 'named-reply'):
                    self.assertEqual(result['status'], 'needs_input', result['steps'][-1]['observation'])
                    self.assertFalse(result['artifacts'])
                    ask_mark = (goal_source_draft.NAMED_FOCUS_ASK_MARK if case == 'named-reply'
                                else goal_source_draft.ALIAS_FOCUS_ASK_MARK)
                    self.assertIn(ask_mark, result['steps'][-1]['observation'])
                if case in ('collision', 'invalid-rebind'):
                    validate_database(store.path)
                    continue
                if case == 'named-reply':
                    reply(store, '「核定附件」')
                    repeated = autonomy.run_goal(store, self.sid, gid, ScriptedEngine(), max_steps=2)
                    self.assertEqual(repeated['question'], result['question'])
                    self.assertFalse(repeated['artifacts'])
                    self.assertIn(goal_source_draft.ALIAS_FOCUS_ASK_MARK, repeated['steps'][-1]['observation'])
                if case in ('named-reply', 'rebind-after'):
                    archive = create_backup(store.path)
                    area = self.root / f'{case}-restored'
                    restore_backup(archive['path'], area)
                    store = Store(area / 'assistant.sqlite3')
                    reply(store, '「原因單」' if case == 'named-reply' else '「本期原件」只撤回原因')
                    result = autonomy.run_goal(store, self.sid, gid, ScriptedEngine(), max_steps=3)
                self.assertEqual(result['status'], 'report_ready', result['steps'][-1]['observation'])
                self.assertTrue(all(goal_source_draft.ALIAS_FOCUS_MARK in item['observation']
                                    for item in result['steps'][-2:]))
                file = artifacts.directory(store, gid) / '本輪.json'
                content = file.read_bytes()
                row, = json.loads(content)
                removed, kept = (('換標', '換袋') if case in ('alias-by-name', 'named-reply', 'rebind-after-action')
                                 else ('換袋', '換標'))
                self.assertNotIn(removed, row['變更說明'])
                self.assertIn(kept, row['變更說明'])
                self.assertEqual((row['現行值'], row['現行來源']), ('NP-28', f'[D{current}:L1]'))
                validate_database(store.path)
                complete = create_backup(store.path)
                restored = self.root / f'{case}-delivery'
                restore_backup(complete['path'], restored)
                downloaded = Store(restored / 'assistant.sqlite3')
                artifacts.rebuild(downloaded, self.sid, gid)
                self.assertEqual((artifacts.directory(downloaded, gid) / file.name).read_bytes(), content)

    def test_long_withdrawal_focus_keeps_only_provably_unaffected_selections(self):
        label = '「北架」的「批號」'
        for scenario in ('two-corrections', 'other-alias', 'combined-note', 'same-line-change'):
            with self.subTest(scenario=scenario):
                self.sid = self.store.new_session()
                old = self.attach(f'{scenario}/archive/registry.txt', f'{label}已核定為 NP-12。')
                docs = [self.attach(f'{scenario}/active/{index}.txt',
                                    f'{label}由 NP-12 改為 NP-28，原因是{reason}。')
                        for index, reason in enumerate(('換標', '換袋', '盤點'))]
                original, _, gid, _ = self.mismatched_supplement_waiting(delivery_request='定稿檔名為「note.md」。')
                current = self.attach(f'{scenario}/current/核定附件.txt', f'{label}已核定為 NP-28。')
                self.supplement(gid, original, current)
                ref = [f'[D{doc}:L1]' for doc in docs]
                other_change = f'正式更正{label}由 NP-12 改為 NP-28 的原因 {ref[1]} 為「補裝外套」。'
                third_change = f'正式更正{label}由 NP-12 改為 NP-28 的原因 {ref[2]} 為「併入巡查」。'
                focused_change = f'正式更正{label}由 NP-12 改為 NP-28 的原因 {ref[0]} 為「重新掛籤」。'
                focus = (f'先談 {ref[0]} 那條理由。',)
                if scenario == 'other-alias':
                    focus = (f'這份工作的「本期原件」指 [D{docs[0]}]。', '先談「本期原件」那條理由。',
                             f'這份工作的「備用原件」指 [D{docs[1]}]。')
                updates = (other_change, focused_change if scenario == 'same-line-change' else third_change)
                if scenario == 'combined-note':
                    updates = (other_change + '\n' + third_change,)
                for item in (f'{label}核定後才可交件。', f'只比較{label}的歷史值與現行值。',
                             f'{label}的歷史來源為 [D{old}:L1]。', *(f'完整查讀 {token}。' for token in ref),
                             '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源、變更說明。',
                             '說明變更原因並附來源。', '定稿檔名為「本輪.json」。',
                             *focus, *updates, '前後值原句照抄，不要加標題。', '那筆先擱下，別的都照舊。'):
                    view = goal_guidance.snapshot(self.store, self.sid, gid)
                    goal_guidance.save(self.store, self.sid, gid, item, expected_fingerprint=view['fingerprint'])
                proposal = action('write_artifact', filename='本輪.json', content='{}')
                staged = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal), max_steps=1)
                self.assertEqual(staged['steps'][-1]['action']['tool'], 'read_ranges')
                archive = create_backup(self.store.path)
                baseline_area = self.root / f'{scenario}-prior'
                restore_backup(archive['path'], baseline_area)
                baseline = Store(baseline_area / 'assistant.sqlite3')
                prepare = goal_source_draft.prepare

                def prior_prepare(*args, **kwargs):
                    return prepare(*args, **{**kwargs, 'allow_focus_continuity': False})

                with patch.object(goal_source_draft, 'prepare', prior_prepare):
                    prior = autonomy.run_goal(baseline, self.sid, gid, ScriptedEngine(), max_steps=4)
                self.assertEqual(prior['status'], 'needs_input')
                self.assertFalse(prior['artifacts'])
                validate_database(baseline.path)

                result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=4)
                if scenario == 'same-line-change':
                    self.assertEqual(result['status'], 'needs_input')
                    self.assertIn(goal_source_draft.CONTINUITY_FOCUS_ASK_MARK, result['steps'][-1]['observation'])
                    self.assertFalse(result['artifacts'])
                    self.assertIn('NP-28', result['partial_result'])
                    validate_database(self.store.path)
                    continue
                self.assertEqual(result['status'], 'report_ready', result['steps'][-1]['observation'])
                self.assertTrue(all(goal_source_draft.CONTINUITY_FOCUS_MARK in item['observation']
                                    for item in result['steps'][-2:]))
                filename = '本輪.json'
                file = artifacts.directory(self.store, gid) / filename
                content = file.read_bytes()
                row, = json.loads(content)
                description = row['變更說明']
                self.assertNotIn('換標', description)
                self.assertNotIn(ref[0], description)
                citations = {note['content']: note['citation'] for note in result['guidance_sources']}
                self.assertIn(f'「補裝外套」{citations[updates[0]]}', description)
                self.assertIn(f'「併入巡查」{citations[updates[-1]]}', description)
                self.assertIn(f'由 NP-12 [D{old}:L1] 改為 NP-28 [D{current}:L1]。', description)
                complete = create_backup(self.store.path)
                restored = self.root / f'{scenario}-complete'
                restore_backup(complete['path'], restored)
                reopened = Store(restored / 'assistant.sqlite3')
                artifacts.rebuild(reopened, self.sid, gid)
                self.assertEqual((artifacts.directory(reopened, gid) / filename).read_bytes(), content)

    def test_requires_one_current_source_question_and_linked_partial(self):
        for question,cite in (
            ('請提供本輪正式檢修處置原文。誰負責？',True),
            ('請提供本輪正式檢修處置原文。',False),
            ('請提供本輪正式檢修處置原文及簽收員姓名。',True),
        ):
            with self.subTest(question=question,cite=cite):
                self.sid = self.store.new_session()
                original,_,gid,waiting = self.mismatched_supplement_waiting(question=question,cite=cite)
                candidate = self.attach('next/procedure.txt','本輪處置：換備用輪。')
                self.assertFalse(goal_guidance.snapshot(self.store,self.sid,gid).get('required_supplement_correction'))
                with self.assertRaises(ValueError):
                    self.supplement(gid,original,candidate)
                self.assertEqual(autonomy.get_goal(self.store,self.sid,gid),waiting)

    def test_multiple_corrections_keep_a_separately_requested_old_range(self):
        original,old,gid,_ = self.mismatched_supplement_waiting()
        another_old = self.attach('other/procedure.txt','僅適用 Q4。')
        self.supplement(gid,original,another_old)
        next_waiting = autonomy.run_goal(self.store,self.sid,gid,ScriptedEngine(
            action('read',document_id=another_old,start_line=1,end_line=1),
            action('ask',question='請提供本輪正式檢修處置原文。',
                   partial_result=f'檢修處置：待查。[D{another_old}:L1]'),
        ),max_steps=2)
        self.assertEqual(next_waiting['status'],'needs_input')
        with self.assertRaises(ValueError):
            self.supplement(gid,old,original,missing=1,replacement=1)
        # The explicitly reselected section is already present in the frozen source scope.
        self.supplement(gid,another_old,old,missing=1)
        goal = autonomy.get_goal(self.store,self.sid,gid,include_reply_positions=True)
        args = goal['steps'][-1]['action']['args']
        self.assertEqual(args['replaces'],6)
        self.assertEqual(args['added_sources'],[])
        self.assertEqual(args['missing'],{'document_id':original,'start_line':2,'end_line':2})
        self.assertEqual(goal_required_reads.requirements(goal),[(original,1,1),(old,1,1)])

        # A distinct instruction to read the previous physical range survives the remap.
        revised = {**goal,'guidance_sources':[*goal['guidance_sources'],{
            'notes_start':len(goal['notes']),'steps_seen':8,'content':f'完整查讀 [D{another_old}:L1]。',
        }]}
        self.assertEqual(goal_required_reads.requirements(revised),[
            (original,1,1),(old,1,1),(another_old,1,1),
        ])
        self.assertEqual(goal_required_supplement.superseded_ranges(revised), [])
        validate_database(self.store.path)


if __name__ == '__main__':
    unittest.main()
