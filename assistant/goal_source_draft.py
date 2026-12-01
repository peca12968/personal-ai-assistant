"""Draft a named file after its explicitly required supplement reads have completed."""
from dataclasses import dataclass, replace
import hashlib
import json
import re

from . import (artifact_names, artifacts, goal_chat_fields, goal_draft_cause_updates, goal_draft_explanation, goal_draft_gates, goal_draft_history,
               goal_draft_json, goal_draft_rows, goal_guidance_sources, goal_partials, goal_required_reads,
               goal_required_supplement, goal_sources, goal_draft_reference_withdrawal)
from .acceptance import strict_json
from .documents import check_citations, matches_numbered_excerpt


LEGACY_MARK = 'source_draft_v1'
MARK = 'source_draft_v2'
ASK_MARK = goal_draft_gates.ASK_MARK
ROWS_MARK = goal_draft_rows.MARK
JSON_ROWS_MARK = goal_draft_json.MARK
JSON_LITERAL_MARK = 'source_draft_json_literal_v1'
HISTORY_MARK = goal_draft_history.MARK
HISTORY_ASK_MARK = goal_draft_history.ASK_MARK
HISTORY_DOCUMENT_MARK = goal_draft_history.DOCUMENT_MARK
HISTORY_DOCUMENT_ASK_MARK = goal_draft_history.DOCUMENT_ASK_MARK
EXPLANATION_MARK = goal_draft_explanation.MARK
EXPLANATION_ASK_MARK = goal_draft_gates.EXPLANATION_ASK_MARK
REPHRASE_MARK = goal_draft_explanation.REPHRASE_MARK
REPHRASE_ASK_MARK = goal_draft_gates.REPHRASE_ASK_MARK
CAUSE_MARK = goal_draft_cause_updates.MARK
CAUSE_ASK_MARK = goal_draft_gates.CAUSE_ASK_MARK
CAUSE_REVISION_MARK = goal_draft_cause_updates.REVISION_MARK
CAUSE_REVISION_ASK_MARK = goal_draft_gates.CAUSE_REVISION_ASK_MARK
CAUSE_CANCELLATION_MARK = goal_draft_cause_updates.CANCELLATION_MARK
CAUSE_CANCELLATION_ASK_MARK = goal_draft_gates.CAUSE_CANCELLATION_ASK_MARK
REFERENCE_MARK = goal_draft_reference_withdrawal.MARK
REFERENCE_ASK_MARK = goal_draft_gates.REFERENCE_WITHDRAWAL_ASK_MARK
FOCUS_MARK = goal_draft_reference_withdrawal.FOCUS_MARK
FOCUS_ASK_MARK = goal_draft_gates.FOCUS_WITHDRAWAL_ASK_MARK
NAMED_FOCUS_MARK = goal_draft_reference_withdrawal.NAMED_FOCUS_MARK
NAMED_FOCUS_ASK_MARK = goal_draft_gates.NAMED_FOCUS_WITHDRAWAL_ASK_MARK
ALIAS_FOCUS_MARK = goal_draft_reference_withdrawal.ALIAS_FOCUS_MARK
ALIAS_FOCUS_ASK_MARK = goal_draft_gates.ALIAS_FOCUS_WITHDRAWAL_ASK_MARK
CONTINUITY_FOCUS_MARK = goal_draft_reference_withdrawal.CONTINUITY_FOCUS_MARK
CONTINUITY_FOCUS_ASK_MARK = goal_draft_gates.CONTINUITY_FOCUS_WITHDRAWAL_ASK_MARK
ROW_MARKS = (ROWS_MARK, JSON_ROWS_MARK, JSON_LITERAL_MARK, HISTORY_MARK, HISTORY_DOCUMENT_MARK, EXPLANATION_MARK,
             REPHRASE_MARK, CAUSE_MARK, CAUSE_REVISION_MARK, CAUSE_CANCELLATION_MARK, REFERENCE_MARK, FOCUS_MARK,
             NAMED_FOCUS_MARK, ALIAS_FOCUS_MARK, CONTINUITY_FOCUS_MARK)
ASK_MARKS = (ASK_MARK, HISTORY_ASK_MARK, HISTORY_DOCUMENT_ASK_MARK, EXPLANATION_ASK_MARK, REPHRASE_ASK_MARK,
             CAUSE_ASK_MARK, CAUSE_REVISION_ASK_MARK, CAUSE_CANCELLATION_ASK_MARK, REFERENCE_ASK_MARK, FOCUS_ASK_MARK,
             NAMED_FOCUS_ASK_MARK, ALIAS_FOCUS_ASK_MARK, CONTINUITY_FOCUS_ASK_MARK)
MARKS = (LEGACY_MARK, MARK, *ASK_MARKS, *ROW_MARKS)
_MAX_DATA_CHARS = 10000
_WRITE_NOTE = '依讀齊的現行原文撰寫指定檔案。'
_DRAFT_STEPS = {'read', 'read_ranges', 'read_line', 'search', 'find_document_text', 'ask', 'invalid',
                'write_artifact', goal_sources.REQUIRED_SUPPLEMENT}
_FORM = ('已核對本輪要求查讀的原文。先確認工作明訂的交件條件。'
         '必要欄位仍缺或未核定時選待答，保留已確認的內容。'
         '用原文每行末尾的引用標示交代依據，不沿用已換版的值。採用使用者答覆時引用附帶的補充編號。'
         '首行單獨寫交件、待答或續作。'
         '選交件時，在標記下寫成品。選待答時，先寫一個具體問句，再列有依據的暫表。'
         '還需要查其他來源、使用其他工具或處理已讀資料以外的要求時，僅寫續作。\n')
_ROW_FORM = ('依已核對的資料完成指定檔案。首行寫交件，第二行直接開始正文。'
             '依工作指定的格式寫。純文字每欄用「欄名：值 [來源]」寫在同一行。'
             '已核定的欄位照錄其值及來源。同名欄位加上所屬對象。'
             '其他必要資料確實仍缺時，首行寫待答，再寫具體問句及已知內容。\n')
_JSON_FORM = ('為指定檔案直接輸出一個 JSON 陣列。每筆鍵名依序為 {keys}。'
              '列出工作要求的全部欄位。各物件依次填對象、欄位、原值和一個來源引用。'
              '共用欄位的對象填空字串。核定欄位必須照錄現行值和來源，不沿用歷史值。'
              '檔案內容從 [ 起始。若其他必要資料仍缺，只寫待答和具體問句。\n')
_LABEL = r'[A-Za-z0-9\u3400-\u9fff][A-Za-z0-9\u3400-\u9fff ·_-]{1,39}?'
_GATE = re.compile(rf'^(?:須等|需等|必須等|等|待)?(?:「(?P<quoted>{_LABEL})」|(?P<bare>{_LABEL}))'
                   r'(?:正式)?(?:核定|確認)(?:之後|完成後|後)才(?:可|能)(?:交件|交付|定稿)$')


def _reference(doc, first, last):
    return f'[D{doc}:L{first}' + (f'-L{last}]' if first != last else ']')


def _evidence(excerpts):
    for excerpt in excerpts:
        doc, first, last = (excerpt[key] for key in ('document_id', 'start_line', 'end_line'))
        if excerpt.get('partial_line') is True:
            low, high = excerpt['start_char'], excerpt['end_char']
            yield excerpt['text'], f'[D{doc}:L{first}:C{low}-C{high}]', False
        else:
            lines = excerpt['text'].split('\n')
            for number, line in zip(range(first, last + 1), lines, strict=True):
                yield line.removeprefix(f'L{number}: '), _reference(doc, number, number), True


def _question(field):
    return f'請提供「{field}」的核定值（回覆「{field}已核定為…」）。'


def _records(text, field):
    label = re.escape(field)
    prefix = rf'(?:本輪|本次|本批|當前|現在)?\s*(?:「{label}」|{label})\s*'
    value = re.compile(prefix + r'(?:已(?:正式)?|正式)?(?:核定為|確認為|核定值為|核定值是)\s*(?P<value>.+)')
    pending = re.compile(prefix + r'(?:尚未|仍未|未|尚待|仍待|待)(?:核定|確認)')
    for _, clause, inquiry in goal_guidance_sources.standalone_clauses(text):
        if inquiry:
            continue
        if match := value.fullmatch(clause):
            yield goal_chat_fields._literal(match['value'])
        elif pending.fullmatch(clause):
            yield None


def _delivery_gates_v1(goal, evidence):
    guidance = goal.get('guidance_sources', ())
    directives = [goal['objective'], *(row['content'] for row in guidance)]
    fields = dict.fromkeys((match['quoted'] or match['bare']).strip()
                          for text in directives
                          for _, clause, inquiry in goal_guidance_sources.standalone_clauses(text)
                          if not inquiry and (match := _GATE.fullmatch(clause)))
    if not fields:
        return [], []
    newest = max(step['sequence'] for step in goal['steps']
                 if step['action']['tool'] == goal_sources.REQUIRED_SUPPLEMENT and 'replaces' in step['action']['args'])
    user = [(r['notes_start'], r['citation'], r['content'], None) for r in guidance
            if r['steps_seen'] >= newest]
    user.extend((r['notes_start'], r['citation'], r['answer'], r['question']) for r in goal.get('reply_sources', ())
                if r['ask_sequence'] > newest)
    confirmed, missing = [], []
    for field in fields:
        known = [(value, source) for text, source, complete in evidence if complete for value in _records(text, field)]
        for _, source, text, question in sorted(user):
            if question is not None and question != _question(field):
                continue
            stated = list(_records(text, field))
            if stated or question is not None:
                known = [(value, source) for value in stated]
        if len({value for value, _ in known}) == 1 and known[0][0] is not None:
            confirmed.append({'欄位': field, '值': known[0][0], '來源': known[0][1]})
        else:
            missing.append(field)
    return confirmed, missing


@dataclass(frozen=True)
class Draft:
    filename: str
    data: str
    question: str | None
    partial: str
    short: bool
    rows: list | None
    json_keys: tuple | None
    json_report: list | None
    comparison: goal_draft_history.Comparison | None
    reference_withdrawal: bool = False
    reference_question: str | None = None
    focus_withdrawal: bool = False
    named_focus_withdrawal: bool = False
    alias_focus_withdrawal: bool = False
    continuity_focus_withdrawal: bool = False

    def prompt(self, error=None):
        feedback = f'上次回覆核對結果為「{error}」。\n' if error else ''
        if self.comparison:
            projected = json.dumps(self.comparison.rows, ensure_ascii=False)
            return '只輸出已核對的 JSON 比較列，保留順序與來源。\n' + feedback + projected
        form = (_JSON_FORM.format(keys='、'.join(self.json_keys)) if self.json_keys else
                _ROW_FORM if self.rows is not None else _FORM)
        if self.json_keys:
            projected = json.dumps(goal_draft_json.current_items(self.rows, self.json_keys), ensure_ascii=False)
            return form + feedback + self.data + '\n已核對的 JSON 欄列照錄如下：\n' + projected
        return form + feedback + self.data

    def marker(self):
        return hashlib.sha256(self.data.encode('utf-8')).hexdigest()

    def waiting_action(self):
        if self.question:
            args = {'question': self.question}
            if self.partial:
                args['partial_result'] = self.partial
            note = goal_draft_gates.ASK_NOTE
            if self.question == self.reference_question:
                note = goal_draft_reference_withdrawal.ASK_NOTE
            elif self.comparison and self.comparison.question == self.question:
                if self.comparison.cause_question == self.question:
                    note = goal_draft_cause_updates.ASK_NOTE
                else:
                    note = goal_draft_history.SOURCE_ASK_NOTE if self.comparison.needs_source else goal_draft_history.ASK_NOTE
            return {'tool': 'ask', 'args': args, 'note': note}
        return None

    def question_mark(self):
        if self.question and self.comparison:
            if self.continuity_focus_withdrawal:
                return CONTINUITY_FOCUS_ASK_MARK
            if self.alias_focus_withdrawal:
                return ALIAS_FOCUS_ASK_MARK
            if self.named_focus_withdrawal:
                return NAMED_FOCUS_ASK_MARK
            if self.focus_withdrawal:
                return FOCUS_ASK_MARK
            if self.reference_withdrawal:
                return REFERENCE_ASK_MARK
            if self.comparison.cause_cancellation:
                return CAUSE_CANCELLATION_ASK_MARK
            if self.comparison.cause_revision:
                return CAUSE_REVISION_ASK_MARK
            if self.comparison.grouped_causes:
                return CAUSE_ASK_MARK
            if self.comparison.paraphrases is not None:
                return REPHRASE_ASK_MARK
            if self.comparison.explained:
                return EXPLANATION_ASK_MARK
            if self.comparison.document_scoped:
                return HISTORY_DOCUMENT_ASK_MARK
            if self.comparison.question == self.question:
                return HISTORY_ASK_MARK
        return ASK_MARK

    def action(self, raw):
        header, _, body = raw.partition('\n')
        if any(line.strip() in {'交件', '待答', '續作'} for line in body.splitlines()):
            raise ValueError('每次只能選一種狀態，請勿在正文中加入其他狀態和追問。')
        if (self.json_keys or self.comparison) and header.strip() not in {'待答', '續作'}:
            body = goal_draft_json.body(body if header.strip() == '交件' else raw)
            return {'tool': 'write_artifact', 'args': {'filename': self.filename, 'content': body}, 'note': _WRITE_NOTE}
        if header.strip() == '交件' and body.strip():
            if self.filename.casefold().endswith('.json'):
                strict_json(body)
            return {'tool': 'write_artifact', 'args': {'filename': self.filename, 'content': body},
                    'note': _WRITE_NOTE}
        if header.strip() == '待答':
            question, _, partial = body.partition('\n')
            if question.strip():
                args = {'question': question.strip()}
                if partial.strip():
                    args['partial_result'] = partial
                return {'tool': 'ask', 'args': args, 'note': '保留已確認資料，只詢問缺少的內容。'}
        raise ValueError('請先選交件、待答或續作，再依格式提供實際內容。')

    def row_mark(self):
        if self.comparison:
            if self.continuity_focus_withdrawal:
                return CONTINUITY_FOCUS_MARK
            if self.alias_focus_withdrawal:
                return ALIAS_FOCUS_MARK
            if self.named_focus_withdrawal:
                return NAMED_FOCUS_MARK
            if self.focus_withdrawal:
                return FOCUS_MARK
            if self.reference_withdrawal:
                return REFERENCE_MARK
            if self.comparison.cause_cancellation:
                return CAUSE_CANCELLATION_MARK
            if self.comparison.cause_revision:
                return CAUSE_REVISION_MARK
            if self.comparison.grouped_causes:
                return CAUSE_MARK
            if self.comparison.paraphrases is not None:
                return REPHRASE_MARK
            if self.comparison.explained:
                return EXPLANATION_MARK
            return HISTORY_DOCUMENT_MARK if self.comparison.document_scoped else HISTORY_MARK
        if self.json_report is not None:
            return JSON_LITERAL_MARK
        return JSON_ROWS_MARK if self.json_keys else ROWS_MARK

    def rephrase_prompt(self):
        if self.question or not self.comparison or not self.comparison.paraphrases:
            return None
        if all(first == second for first, second in self.comparison.paraphrases):
            return None
        prompt = goal_draft_explanation.choice_prompt(self.comparison.paraphrases)
        return prompt if len(prompt) <= _MAX_DATA_CHARS else None

    def rephrased_action(self, raw):
        selected = goal_draft_explanation.choose(raw, self.comparison.paraphrases)
        return self.automatic_json(descriptions=selected)

    def automatic_json(self, *, descriptions=None):
        report = self.comparison.rows if self.comparison else self.json_report
        if self.question or report is None:
            return None
        if descriptions is not None:
            report = [{**row, '變更說明': text} for row, text in zip(report, descriptions, strict=True)]
        content = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        return {'tool': 'write_artifact', 'args': {'filename': self.filename, 'content': content}, 'note': _WRITE_NOTE}

    def checked_content(self, content, *, for_write=False):
        if self.comparison or self.json_keys:
            items = (self.comparison.validate(content) if self.comparison else
                     goal_draft_json.validate(content, self.rows, self.json_keys))
            if self.json_report is not None and items != self.json_report:
                raise ValueError('請依已核對的欄位、值、來源及原要求順序交付 JSON。')
            if for_write:
                rendered = json.dumps(items, ensure_ascii=False, allow_nan=False, indent=2)
                return (rendered if len(rendered) <= artifacts.MAX_CHARS else
                        json.dumps(items, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
            return content
        if for_write:
            content = goal_draft_rows.normalize(content)
        goal_draft_rows.validate(content, self.rows)
        return content

    def saved_content(self, goal, conditions):
        steps = goal['steps']
        if not steps:
            return None
        prior = steps[-1]
        if (prior['observation'].get('goal_conditions_sha256') != conditions
                or prior['action']['tool'] != 'write_artifact'
                or prior['action']['args']['filename'] != self.filename):
            return None
        if self.comparison:
            valid_marks = (MARK, HISTORY_MARK, HISTORY_DOCUMENT_MARK, EXPLANATION_MARK, REPHRASE_MARK, CAUSE_MARK,
                           CAUSE_REVISION_MARK, CAUSE_CANCELLATION_MARK, REFERENCE_MARK, FOCUS_MARK, NAMED_FOCUS_MARK,
                           ALIAS_FOCUS_MARK, CONTINUITY_FOCUS_MARK)
        else:
            valid_marks = (MARK, JSON_ROWS_MARK, JSON_LITERAL_MARK) if self.json_keys else (MARK, ROWS_MARK)
        if any(prior['observation'].get(mark) == self.marker() for mark in valid_marks):
            return prior['action']['args']['content']
        if LEGACY_MARK in prior['observation']:
            legacy = prepare(goal, legacy=True)
            if legacy and prior['observation'][LEGACY_MARK] == legacy.marker():
                return prior['action']['args']['content']
        return None


def _preview(lines):
    kept, size = [], 0
    for line in dict.fromkeys(lines):
        if size + len(line) <= goal_partials.MAX_CHARS:
            kept.append(line)
            size += len(line) + 1
    return '\n'.join(kept)


def _verified_excerpts(excerpts, documents):
    selected = {row['document_id'] for row in excerpts}
    snapshots = {(doc['id'], doc['name'], doc['sha256']): doc['content'].splitlines() for doc in documents
                 if doc['id'] in selected}
    return [row for row in excerpts
            if (lines := snapshots.get((row['document_id'], row['name'], row['sha256']))) is not None
            and matches_numbered_excerpt(row, lines)]


def prepare(goal, *, requirement=None, legacy=False, allow_row_check=False, allow_literal_json=True, allow_history=True,
            allow_history_documents=True, allow_explanation=True, allow_rephrase=True, allow_cause_updates=True,
            allow_cause_revisions=True, allow_cause_cancellations=True, allow_reference_withdrawal=True,
            allow_focus_withdrawal=True, allow_named_focus=True, allow_alias_focus=True, allow_focus_continuity=True,
            documents=()):
    steps = goal['steps']
    if not any(step['action']['tool'] == goal_sources.REQUIRED_SUPPLEMENT
               and 'citation_scope_version' in step['action']['args'] for step in steps):
        return None
    allowed_history = all(step['action']['tool'] in _DRAFT_STEPS for step in steps)
    if not (allow_row_check or allowed_history):
        return None
    requirement = requirement or artifact_names.requirement(goal)
    if not requirement or not requirement['filename'].casefold().endswith(('.md', '.txt', '.json')):
        return None
    ranges = goal_required_reads.requirements(goal)
    if not ranges:
        return None
    sources = {(row['document_id'], row['name'], row['sha256']) for row in goal['sources']}
    available = [row for step in steps if not step['observation'].get('error')
                 for row in step['observation'].get('excerpts', ())
                 if (row['document_id'], row['name'], row['sha256']) in sources]
    excerpts = goal_required_supplement.current_excerpts(available, goal_required_supplement.superseded_ranges(goal))
    citations = ' '.join(_reference(*entry) for entry in ranges)
    if any(not check['range_valid'] for check in check_citations(citations, excerpts, allow_joined_lines=True)):
        return None
    notes = [{'來源': row['citation'], '原話': row['content']}
             for row in goal.get('guidance_sources', ()) if not goal_sources.is_plan_mapping(row['content'])]
    replies = [{'來源': row['citation'], '問題': row['question'], '答覆': row['answer']}
               for row in goal.get('reply_sources', ())]
    compare_options = dict(allow_documents=allow_history_documents, allow_explanation=allow_explanation,
                           allow_rephrase=allow_rephrase, allow_cause_updates=allow_cause_updates,
                           allow_cause_revisions=allow_cause_revisions, allow_cause_cancellations=allow_cause_cancellations)
    can_compare = allow_history and allow_row_check and not legacy
    guided, linked, focused, aliases = goal_draft_reference_withdrawal.events(
        goal, can_compare and allow_explanation and allow_reference_withdrawal, allow_focus=allow_focus_withdrawal,
        allow_named=allow_named_focus, allow_alias=allow_alias_focus, allow_continuity=allow_focus_continuity)
    acknowledged = {row['content'] for row, _ in (*guided, *focused, *aliases)}
    draft_goal = goal
    if linked:
        answers = {row['ask_sequence'] for row, _ in linked}
        draft_goal = {**goal, 'reply_sources': [row for row in goal['reply_sources'] if row['ask_sequence'] not in answers]}
    profile = (goal_draft_history.requested(draft_goal, requirement['filename'],
                                           acknowledged_notes=acknowledged, **compare_options)
               if can_compare else None)
    if acknowledged and (not profile or not profile.explain):
        profile, draft_goal = None, goal
    historical_evidence = ()
    if profile and profile.historical_ranges:
        historical_docs = {span[0] for _, span in profile.sources}
        checked = _verified_excerpts([row for row in available if row['document_id'] in historical_docs], documents)
        historical_evidence = tuple(dict.fromkeys(_evidence(checked)))
        excluded = [dict(zip(('document_id', 'start_line', 'end_line'), span, strict=True))
                    for span in profile.historical_ranges]
        excerpts = goal_required_supplement.current_excerpts(excerpts, excluded)
    if profile and profile.explain:
        excerpts = _verified_excerpts(excerpts, documents)
    evidence = list(dict.fromkeys(_evidence(excerpts)))
    projection = None
    if acknowledged and profile and profile.explain:
        projection = goal_draft_reference_withdrawal.project(goal, profile, evidence, historical_evidence, documents,
                                                             guided, linked, focused, aliases, allow_alias=allow_alias_focus,
                                                             allow_continuity=allow_focus_continuity)
        draft_goal = projection.goal
        profile = goal_draft_history.requested(draft_goal, requirement['filename'], **compare_options)
        if not profile:
            return None
    previous = {} if profile else None
    comparison = None
    if legacy:
        confirmed, missing = _delivery_gates_v1(goal, evidence)
        question = _question(missing[0]) if missing else None
        lines = [f'{text} {citation}' for text, citation, _ in evidence]
        partial = '\n'.join(lines)
    else:
        confirmed, missing, independent = goal_draft_gates.resolve(draft_goal, evidence, previous=previous)
        question = missing[0].question if missing else None
        lines = [f'{text} {citation}' for text, citation, _ in independent]
        preview = [goal_draft_gates.display(row) for row in confirmed]
        if profile:
            comparison = goal_draft_history.compare(draft_goal, profile, confirmed, previous, historical_evidence,
                                                     explanation_evidence=evidence if profile.explain else ())
            if projection:
                comparison = replace(comparison, cause_ranges=tuple(dict.fromkeys((*comparison.cause_ranges,
                                                                                  *projection.ranges))))
            if not question and comparison.question:
                question = comparison.question
                preview.extend(comparison.preview())
            if not question and projection:
                question = projection.question
        partial = _preview([*preview, *lines])
    data = json.dumps({'工作': goal['objective'], '檔名': requirement['filename'], '已讀範圍': citations,
                       '已讀現行證據': lines, '交件前提已核定': confirmed,
                       '工作補充': notes, '已保存答覆': replies}, ensure_ascii=False)
    short = allowed_history and (len(data) <= _MAX_DATA_CHARS or (question and not legacy))
    rows = json_keys = json_report = None
    if comparison:
        rows = confirmed
    elif allow_row_check and not legacy and (confirmed or missing):
        json_keys = goal_draft_json.requested(goal, requirement['filename'])
        if json_keys or goal_draft_rows.requested(goal, requirement['filename']):
            rows = confirmed
        if json_keys and not missing and allow_literal_json:
            json_report = goal_draft_json.literal_report(goal, json_keys, confirmed, independent)
            if json_report:
                subject, field, value, source = json_keys
                rows = [{'對象': item[subject], '欄位': item[field], '值': item[value], '來源': item[source]} for item in json_report]
    if not short and rows is None:
        return None
    focus_used = projection is not None and (bool(focused) or any(
        not goal_draft_reference_withdrawal.parse(row['content']) for row, _ in guided))
    named_used = projection is not None and any(focus.name for _, focus in focused)
    alias_used = projection is not None and allow_alias_focus and (bool(aliases) or any(
        goal_draft_reference_withdrawal.named_answer(row['answer']) for row, _ in linked))
    return Draft(requirement['filename'], data, question, partial, bool(short), rows, json_keys, json_report, comparison,
                 bool(projection), projection.question if projection else None, focus_used, named_used, alias_used,
                 projection.continued if projection else False)


def validate_step(goal, step, mark, *, delivered=None, documents=()):
    proof = step['observation'][mark]
    action = step['action']
    continuity_marks = (CONTINUITY_FOCUS_MARK, CONTINUITY_FOCUS_ASK_MARK)
    alias_marks = (ALIAS_FOCUS_MARK, ALIAS_FOCUS_ASK_MARK, *continuity_marks)
    named_marks = (NAMED_FOCUS_MARK, NAMED_FOCUS_ASK_MARK, *alias_marks)
    focus_marks = (FOCUS_MARK, FOCUS_ASK_MARK, *named_marks)
    reference_marks = (REFERENCE_MARK, REFERENCE_ASK_MARK, *focus_marks)
    cancellation_marks = (CAUSE_CANCELLATION_MARK, CAUSE_CANCELLATION_ASK_MARK, *reference_marks)
    revision_marks = (CAUSE_REVISION_MARK, CAUSE_REVISION_ASK_MARK, *cancellation_marks)
    cause_marks = (CAUSE_MARK, CAUSE_ASK_MARK, *revision_marks)
    rephrase_marks = (REPHRASE_MARK, REPHRASE_ASK_MARK, *cause_marks)
    explanation_marks = (EXPLANATION_MARK, EXPLANATION_ASK_MARK, *rephrase_marks)
    document_marks = (HISTORY_DOCUMENT_MARK, HISTORY_DOCUMENT_ASK_MARK, *explanation_marks)
    draft = prepare(goal, legacy=mark == LEGACY_MARK, allow_row_check=mark in (*ROW_MARKS, *ASK_MARKS),
                    allow_literal_json=mark != JSON_ROWS_MARK, allow_history=mark in (HISTORY_MARK, HISTORY_ASK_MARK, *document_marks),
                    allow_history_documents=mark in document_marks, allow_explanation=mark in explanation_marks,
                    allow_rephrase=mark in rephrase_marks, allow_cause_updates=mark in cause_marks,
                    allow_cause_revisions=mark in revision_marks, allow_cause_cancellations=mark in cancellation_marks,
                    allow_reference_withdrawal=mark in reference_marks, allow_focus_withdrawal=mark in focus_marks,
                    allow_named_focus=mark in named_marks, allow_alias_focus=mark in alias_marks,
                    allow_focus_continuity=mark in continuity_marks, documents=documents)
    if mark in ASK_MARKS:
        if draft is None and mark == ASK_MARK:
            draft = prepare(goal, allow_row_check=True)
        if (draft is None or not draft.question or draft.question_mark() != mark
                or proof != draft.marker() or draft.waiting_action() != action):
            raise ValueError('已保存的交件提問與當時待核定的欄位或來源不符。')
    elif mark in ROW_MARKS:
        if draft is None or draft.question or not draft.rows or draft.row_mark() != mark or proof != draft.marker():
            raise ValueError('已保存的逐列核對與當時的欄位、值或來源不符。')
        args = action['args']
        if action['tool'] == 'write_artifact' and args['filename'] == draft.filename:
            draft.checked_content(args['content'])
        elif action['tool'] == 'deliver' and args['filenames'] == [draft.filename] and isinstance(delivered, str):
            draft.checked_content(delivered)
        else:
            raise ValueError('已保存的逐列核對缺少對應的指定檔案。')
        if draft.comparison and draft.comparison.sources:
            return draft.comparison
    elif (draft is None or draft.question or proof != draft.marker() or action['tool'] != 'write_artifact'
            or action['args']['filename'] != draft.filename or action['note'] != _WRITE_NOTE):
        raise ValueError('已保存的原文撰稿與當時的查讀、定稿檔名或工作條件不符。')
