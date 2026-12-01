"""Exact, user-specified substitutions in a named text delivery from this chat."""
import hashlib
import re

from . import access_translation, artifacts, goal_guidance_sources, goal_reply_sources, prose_revision, suggested_revision
from .acceptance import strict_json
from .goal_guidance_sources import standalone_clauses

KEY = 'issued_text_revision'
MARK = 'literal_text_revision'
BATCH = 'literal_text_batch_v1'
PAIRED = 'literal_text_with_original_v1'
LOCAL_MODES = (BATCH, PAIRED)
_NAME = r'(?P<name>「[^「」\r\n]+」|[\w.-]+\.txt)'
_SOURCE = re.compile(r'(?:請|麻煩|幫我)?(?:使用|沿用|讀取|用)(?:剛才|剛剛|上一輪)(?:已經|已)?交付的\s*' + _NAME, re.I)
_EDIT = re.compile(r'(?:請)?只(?:把|將)「(?P<old>[^「」]+)」(?:替換成|換成|改成)「(?P<new>[^「」]*)」')
_INLINE = re.compile(r'(?:請|麻煩|幫我)?(?:只)?(?:把|將)(?:剛才|剛剛|上一輪)(?:已經|已)?交付的\s*' + _NAME
                     + r'(?:裡|內|中)?的「(?P<old>[^「」]+)」(?:替換成|換成|改成)「(?P<new>[^「」]*)」', re.I)
_PART = r'(?:每個字|文字|內容|部分|空白|空格|標點|換行|格式)'
_PRESERVE = re.compile(rf'(?:其餘|其他)(?:{_PART}(?:[、與和及]{_PART}){{0,5}})?(?:都|全部)?(?:原樣保留|保持原樣|維持不變|不變|照舊)')
_OUTPUT = re.compile(r'另存(?:並交付|為|成)?\s*' + _NAME, re.I)
_CONTEXT = re.compile(r'(?:目前|現在)(?:尚未|還沒|已經)(?!\w*(?:修訂|替換|另存|交付|取消|撤回|需要|修改))[\w]{1,20}')
_ONLY = re.compile(r'(?:僅需|只需)交付[\w]{1,12}稿')
_SELECTION = re.compile(r'(?:請)?(?:只改|修改|選擇|選)?第\s*([1-9]\d{0,3}|[一二三四五六七八九十])\s*(?:處|個|次)(?:出現)?[。！]?')
_CORRECT_ORIGINAL = re.compile(r'(?:正確的?)?原句(?:是|為)[：:]?\s*「([^「」]+)」[。！]?')
_EDIT_NUMBER = re.compile(r'(?:請)?第\s*([1-8])\s*項\s*(.+)', re.S)
_NEW_LITERAL = re.compile(r'(?:新句|替換內容)(?:改成|改為|是)「([^「」]*)」')
_CARRY = re.compile(r'(?:請)?(?:原交付的)?' + _NAME +
                    r'(?:照舊|保持原樣|原樣保留)[，,]?\s*(?:和|與|跟)(?:修訂版|新版)(?:一起|一併)交付', re.I)


def _ordinal(match):
    token = match[1]
    return int(token) if token.isascii() else '一二三四五六七八九十'.index(token) + 1


def request(objective):
    # Split only outside literal quotes. Unrecognized conditions retain the ordinary workflow.
    if len(objective) > 4000 or not (_SOURCE.match(objective.strip()) or _INLINE.match(objective.strip())):
        return None
    items = standalone_clauses(objective, comma_before=re.compile(r'\s*'))
    parts = [part for _, part, question in items if not question]
    if len(parts) != len(items) or not parts:
        return None
    inline = _INLINE.fullmatch(parts[0])
    source = inline or _SOURCE.fullmatch(parts[0])
    if not source:
        return None
    edits = ([inline] if inline else []) + [m for part in parts if (m := _EDIT.fullmatch(part))]
    outputs = [m for part in parts if (m := _OUTPUT.fullmatch(part))]
    positions = [_ordinal(m) for part in parts if (m := _SELECTION.fullmatch(part))]
    if (len(edits) != 1 or len(outputs) != 1 or len(positions) > 1 or not any(_PRESERVE.fullmatch(p) for p in parts)
            or any(not any(pattern.fullmatch(p) for pattern in (_EDIT, _PRESERVE, _OUTPUT, _CONTEXT, _ONLY, _SELECTION))
                   for p in parts[1:])):
        return None
    try:
        src, dest = (artifacts.filename(m['name'].removeprefix('「').removesuffix('」')) for m in (source, outputs[0]))
    except ValueError:
        return None
    if src.casefold() == dest.casefold() or not all(n.lower().endswith('.txt') for n in (src, dest)):
        return None
    return src, dest, edits[0]['old'], edits[0]['new'], positions[0] if positions else 0


def paired_request(objective):
    if not isinstance(objective, str) or len(objective) > 4000:
        return None
    parts = standalone_clauses(objective)
    if len(parts) < 2:
        return None
    start, clause, question = parts[-1]
    match = _CARRY.fullmatch(clause)
    primary = objective[:start].rstrip()
    if (question or match is None or not (edit := request(primary))
            or any(_ONLY.fullmatch(text) for _, text, _ in standalone_clauses(primary, comma_before=re.compile(r'\s*')))):
        return None
    try:
        name = artifacts.filename(match['name'].removeprefix('「').removesuffix('」'))
    except ValueError:
        return None
    if name.casefold() in {part.casefold() for part in edit[:2]}:
        return None
    return edit, name


def local_request(objective):
    return bool(paired_request(objective) or batch_request(objective))


def revision_request(objective, *, legacy=False):
    if literal := request(objective):
        return literal[0], literal[1], None
    if not legacy:
        if pair := paired_request(objective):
            return pair[0][0], pair[0][1], PAIRED
        if batch := batch_request(objective):
            return batch[0], batch[1], BATCH
        stem, bilingual = suggested_revision.split_translation(objective)
        if choice := suggested_revision.request(stem, _PRESERVE):
            return choice[0], choice[1], prose_revision.BILINGUAL if bilingual else suggested_revision.MODE
        if suggested_revision.menu_request(stem, _PRESERVE):
            return None
        if translation := prose_revision.translation_request(objective):
            return translation[0], translation[1], prose_revision.TRANSLATION
        if translation := prose_revision.retranslation_request(objective):
            return translation[0], translation[1], prose_revision.RETRANSLATION
    if prose := prose_revision.request(objective):
        return prose[0], prose[1], prose_revision.MODE


def lookup(db, sid, objective, before=None):
    if not (edit := revision_request(objective)):
        stem, _ = suggested_revision.split_translation(objective)
        if not (menu := suggested_revision.menu_request(stem, _PRESERVE)):
            resolved = suggested_revision.choice_context(db, sid, objective, before, KEY, _PRESERVE)
            if resolved and resolved[1]['mode'] == prose_revision.BILINGUAL:
                return resolved[1]
            return None
        edit = menu[0], menu[1], suggested_revision.MENU
    pin = {'name': edit[0]}
    if edit[2]:
        pin['mode'] = edit[2]
    if edit[2] == PAIRED:
        pin['companion'] = {'name': paired_request(objective)[1]}
    if edit[2] in (*suggested_revision.CHOICE_MODES, suggested_revision.MENU):
        pin['suggestion'], _ = suggested_revision.previous(db, sid, before, whole_options=edit[2] == prose_revision.BILINGUAL)
    recent = db.execute("""SELECT g.id,s.id FROM autonomous_goals g JOIN autonomous_steps s ON s.goal_id=g.id
        WHERE g.session_id=? AND g.status='report_ready' AND json_extract(s.action_json,'$.tool')='deliver'
        AND s.sequence=(SELECT MAX(sequence) FROM autonomous_steps WHERE goal_id=g.id)
        ORDER BY s.id DESC LIMIT ?""", (sid, -1 if edit[2] == prose_revision.RETRANSLATION else 1))
    for goal_id, step_id in recent:
        receipt, body = artifacts.saved_delivery(db, sid, goal_id, edit[0])
        if body is not None:
            pin.update(goal_id=goal_id, step_id=step_id, sha256=receipt['sha256'])
            if edit[2] == PAIRED:
                companion, unchanged = artifacts.saved_delivery(db, sid, goal_id, pin['companion']['name'])
                if unchanged is not None:
                    pin['companion'] = companion
            break
    return pin


def chat_request(db, sid, before=None):
    from .autonomy_status import _latest_completed_answer
    pair = _latest_completed_answer(db, sid, before)
    if pair:
        answer, context = pair
        pin = context.get('autonomous_goals', {}).get(KEY)
        if isinstance(pin, dict) and not context.get('image_inputs'):
            legacy = pin.get('mode') not in (*prose_revision.TRANSLATIONS, suggested_revision.MODE,
                                             suggested_revision.MENU, *LOCAL_MODES)
            if revision_request(answer['request'], legacy=legacy):
                return answer['request'], {**pin, 'answer_id': answer['id']}
        if not context.get('image_inputs'):
            return suggested_revision.chat_choice(db, sid, answer, KEY, _PRESERVE)


def matches_preview(preview, objective):
    if preview is None:
        return False
    original, pin = preview
    if original == objective:
        return True
    if 'chat_choice' in pin:
        old_stem, old_bilingual = suggested_revision.split_translation(original)
        new_stem, new_bilingual = suggested_revision.split_translation(objective)
        old = suggested_revision.request(old_stem, _PRESERVE)
        new = suggested_revision.request(new_stem, _PRESERVE)
        return bool(old_bilingual == new_bilingual and old and new and (old[0], old[2:]) == (new[0], new[2:]))
    return False


def capture(db, sid, gid, objective, messages):
    if (revision_request(objective) and artifacts.enabled(db, gid)
            and not db.execute('SELECT 1 FROM autonomous_handoffs WHERE goal_id=?', (gid,)).fetchone()):
        recent = chat_request(db, sid)
        if matches_preview(recent, objective):
            return recent[1]
        pin = lookup(db, sid, objective)
        if pin.get('suggestion') and (not messages or pin['suggestion']['id'] != messages[-1]['message_id']):
            pin['suggestion'] = None
        return pin


def validate(db, sid, gid, objective, pin, messages):
    if not isinstance(pin, dict):
        raise ValueError('文字修訂紀錄格式不符。')
    adopting = pin.get('mode') in suggested_revision.CHOICE_MODES
    selected_in_chat = adopting and 'chat_choice' in pin
    whole_options = selected_in_chat or pin.get('mode') == prose_revision.BILINGUAL
    edit = revision_request(objective, legacy=not adopting and pin.get('mode') not in (*prose_revision.TRANSLATIONS, *LOCAL_MODES))
    if not edit or pin.get('name') != edit[0]:
        raise ValueError('文字修訂與指定原檔不符。')
    before = messages[-1]['message_id'] + 1 if messages else 1
    if 'answer_id' in pin:
        aid = pin['answer_id']
        if type(aid) is not int or not 0 < aid < 2**63-1:
            raise ValueError('文字修訂回答編號無效。')
        saved = chat_request(db, sid, aid + 1)
        if not matches_preview(saved, objective) or saved[1] != pin:
            raise ValueError('文字修訂與當時的對話要求不符。')
        if adopting:
            if 'chat_choice' in pin:
                aid = pin['chat_choice']['origin']['id']
                pin = {k: v for k, v in pin.items() if k != 'chat_choice'}
            before = db.execute('SELECT user_message_id FROM answer_runs WHERE session_id=? AND answer_message_id=?',
                                (sid, aid)).fetchone()[0]
        pin = {k: v for k, v in pin.items() if k != 'answer_id'}
    if adopting:
        original = None
        # A captured absence remains unavailable even if a later parser recognizes more formats.
        if pin.get('suggestion') is not None:
            original, _ = suggested_revision.previous(db, sid, before, whole_options=whole_options)
        if 'suggestion' not in pin or original != pin['suggestion']:
            raise ValueError('採用的建議與當時同對話的原答不符。')
        pin = {k: v for k, v in pin.items() if k != 'suggestion'}
    if edit[2]:
        if pin.get('mode') != edit[2]:
            raise ValueError('原稿修訂方式不符。')
        pin = {k: v for k, v in pin.items() if k != 'mode'}
    companion = None
    if edit[2] == PAIRED:
        companion = pin.get('companion')
        requested = paired_request(objective)[1]
        if not isinstance(companion, dict) or not isinstance(companion.get('name'), str) or (
                companion['name'].casefold() != requested.casefold() or set(companion) not in ({'name'}, {'name', 'sha256'})
                or ('sha256' in companion and ('goal_id' not in pin or not isinstance(companion['sha256'], str)
                                               or not re.fullmatch('[0-9a-f]{64}', companion['sha256'])))):
            raise ValueError('要沿用的檔案缺少可核對的原交付收據。')
        pin = {k: v for k, v in pin.items() if k != 'companion'}
    if set(pin) == {'name'}:
        return
    if (set(pin) != {'name', 'goal_id', 'step_id', 'sha256'} or type(pin['step_id']) is not int
            or not 0 < pin['step_id'] < 2**63 or not isinstance(pin['goal_id'], str)
            or not re.fullmatch('[0-9a-f]{32}', pin['goal_id']) or not isinstance(pin['sha256'], str)
            or not re.fullmatch('[0-9a-f]{64}', pin['sha256'])):
        raise ValueError('文字修訂缺少原交付收據。')
    row = db.execute("""SELECT s.action_json,s.observation_json FROM autonomous_steps s
        JOIN autonomous_goals g ON g.id=s.goal_id JOIN autonomous_goals child ON child.id=?
        WHERE s.id=? AND g.id=? AND g.session_id=? AND child.session_id=g.session_id
        AND g.rowid<child.rowid""", (gid, pin['step_id'], pin['goal_id'], sid)).fetchone()
    if row:
        action, obs = (strict_json(v) for v in row)
        receipts = obs.get('artifacts', [])
        if (action.get('tool') == 'deliver' and edit[0].casefold() in
                [n.casefold() for n in artifacts.validate_names(action['args']['filenames'])]
                and any(r['name'].casefold() == edit[0].casefold() and r['sha256'] == pin['sha256']
                        for r in receipts)):
            if companion is not None and 'sha256' in companion and not any(
                    all(receipt.get(key) == value for key, value in companion.items()) for receipt in receipts):
                raise ValueError('沿用的檔案與原修訂檔不屬於同一份交付。')
            return
    raise ValueError('文字修訂的原交付步驟或指紋不符。')


def selection(replies, guidance, sequence, pin=None):
    notes = [(r['notes_start'], r['answer']) for r in replies if r['ask_sequence'] < sequence]
    notes.extend((r['notes_start'], r['content']) for r in guidance if r['steps_seen'] < sequence)
    if pin and pin.get('mode') in (suggested_revision.MODE, BATCH):
        return [note for _, note in sorted(notes)]
    original, chosen = None, 0
    for _, note in sorted(notes):
        correction = _CORRECT_ORIGINAL.fullmatch(note.strip())
        if correction:
            original, chosen = correction[1], 0
            continue
        match = _SELECTION.fullmatch(note.strip())
        if not match:
            return None  # Changed task or other guidance goes through the regular worker.
        chosen = _ordinal(match)
    return original, chosen


def verified_body(db, sid, pin):
    if 'goal_id' in pin and db.execute('SELECT MAX(id) FROM autonomous_steps WHERE goal_id=?',
                                       (pin['goal_id'],)).fetchone()[0] == pin['step_id']:
        receipt, body = artifacts.saved_delivery(db, sid, pin['goal_id'], pin['name'])
        if body is not None and receipt['sha256'] == pin['sha256']:
            return body


def checked_issued_terms(db, sid, pin, objective, write_sequence, action, stamp):
    source = stamp['source']
    # Each linked revision must precede the delivery that cites it.
    if type(source.get('step_id')) is not int or not 0 < source['step_id'] < pin['step_id']:
        return None
    gid = pin['goal_id']
    notes = db.execute('SELECT notes FROM autonomous_goals WHERE id=?', (gid,)).fetchone()[0]
    rows = db.execute('''SELECT action_json,observation_json FROM autonomous_steps
        WHERE goal_id=? ORDER BY sequence''', (gid,)).fetchall()
    try:
        replies = goal_reply_sources.read(db, gid, notes, include_positions=True)
        guidance = goal_guidance_sources.read(db, gid, notes, len(rows))
        prior = [{'action': strict_json(raw), 'observation': strict_json(obs)}
                 for raw, obs in rows[:write_sequence - 1]]
        editor = prepare_editor(db, sid, objective, source, replies, guidance, prior,
                                compound=prose_revision.uses_compound_notes(stamp),
                                rewrite=prose_revision.uses_rewrite_notes(stamp),
                                pair_scope=prose_revision.uses_pair_scope(stamp))
        proposal = stamp.get('proposal')
        if editor.mark(proposal) == stamp and editor.step(proposal, replay=True)[0] == action:
            return editor.checked_access_proposal(proposal)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def paired_translation(db, sid, pin, body, *, reuse_issued=False):
    if body is None:
        return None, None, None, None
    delivery = db.execute('''SELECT g.objective,s.sequence,s.observation_json FROM autonomous_steps s
        JOIN autonomous_goals g ON g.id=s.goal_id WHERE s.id=? AND g.session_id=?''', (pin['step_id'], sid)).fetchone()
    if delivery is None:
        return None, None, None, None
    objective, sequence, raw = delivery
    stamp = strict_json(raw).get(prose_revision.MARK)
    if not isinstance(stamp, dict) or stamp.get('proposal') is not None:
        return None, None, None, None
    source = stamp.get('source')
    bounds = stamp.get('range')
    if (not isinstance(source, dict) or source.get('mode') not in prose_revision.TRANSLATIONS
            or not isinstance(bounds, list) or len(bounds) != 2
            or any(type(value) is not int for value in bounds) or not 0 <= bounds[0] < bounds[1]):
        return None, None, None, None
    if not (pair := prose_revision.remove_paired_english(body, bounds[0])):
        return None, None, None, None
    # Match the verified file to the exact saved write for this translation.
    for write_sequence, action, observation in db.execute('''SELECT sequence,action_json,observation_json FROM autonomous_steps
        WHERE goal_id=? AND sequence<? AND json_extract(action_json,'$.tool')='write_artifact'
        ORDER BY sequence DESC''', (pin['goal_id'], sequence)):
        write = strict_json(action)
        arguments = write['args']
        if arguments['filename'].casefold() == pin['name'].casefold():
            written = strict_json(observation).get(prose_revision.MARK)
            if (arguments['content'] != body or not isinstance(written, dict)
                    or {**written, 'proposal': None} != stamp):
                return None, None, None, None
            break
    else:
        return None, None, None, None
    phase = stamp.get('confirmed_phase') if source.get('mode') == prose_revision.RETRANSLATION else None
    if source.get('mode') == prose_revision.TRANSLATION and (original := verified_body(db, sid, source)) is not None:
        previous = prose_revision.prepare_notes(objective, source, original, stamp['notes'], [],
                                               compound=prose_revision.uses_compound_notes(stamp),
                                               rewrite=prose_revision.uses_rewrite_notes(stamp))
        if previous.mark(None) == stamp and (decision := previous.active_access()):
            phase = decision.phase
    base, chinese = pair
    original_line = prose_revision.line_text(base, *chinese)
    stage = access_translation.confirmed_note(original_line, phase)
    terms = checked_issued_terms(db, sid, pin, objective, write_sequence, write, written) if reuse_issued and stage else None
    if terms and terms[0].phase != phase:
        terms = None
    return base, chinese, stage, terms


def prepare_editor(db, sid, objective, pin, replies, guidance, prior, *, compound=True, rewrite=True, pair_scope=None):
    body = verified_body(db, sid, pin)
    if pin.get('mode') == prose_revision.RETRANSLATION:
        for step in prior:
            stamp = step['observation'].get(prose_revision.MARK)
            if isinstance(stamp, dict):
                previous_scope = prose_revision.uses_pair_scope(stamp)
                if pair_scope is not None and pair_scope != previous_scope:
                    raise ValueError('雙語續版的範圍規約在同一工作中變更。')
                pair_scope = previous_scope
                break
        _, _, _, replacement, reuse_issued = prose_revision.retranslation_request(objective)
        base, bounds, phase_note, terms = paired_translation(db, sid, pin, body,
                                                            reuse_issued=reuse_issued and replacement is None)
        return prose_revision.prepare_notes(objective, pin, base, prose_revision.ordered_notes(replies, guidance, prior), prior,
                                            compound=compound, rewrite=rewrite, paired_bounds=bounds, phase_note=phase_note,
                                            preserve_pair_context=pair_scope is not False, issued_terms=terms)
    if pin.get('mode') != prose_revision.BILINGUAL:
        return prose_revision.prepare(objective, pin, body, replies, guidance, prior, compound=compound, rewrite=rewrite)
    stem, _ = suggested_revision.split_translation(objective)
    edit = suggested_revision.request(stem, _PRESERVE)
    notes = prose_revision.ordered_notes(replies, guidance, prior)
    selected = suggested_revision.resolve(db, sid, edit, pin,
                                         [n.get('回覆', n.get('補充', '')) for n in notes], body)
    bounds = replacement = blocker = None
    destination, position = edit[1:3]
    if isinstance(selected, str):
        blocker = selected
    else:
        destination, bounds, replacement = selected
        if not prose_revision.standalone_sentence(body, bounds):
            blocker = '原稿的指定句與其他文字共用一行。請從聊天指定原句獨立成行的原稿，建立新的雙語工作。'
        elif not replacement.strip() or len(replacement.splitlines()) != 1:
            blocker = '請提供同一行內的完整中文新句。'
    return prose_revision.Revision(objective, pin, destination, position, body, bounds, notes, prior,
                                   selected=replacement, blocked=blocker)


def bilingual_confirmation(store, sid, question, before, context):
    pin = (context.get('autonomous_goals') or {}).get(KEY)
    if not isinstance(pin, dict) or pin.get('mode') != prose_revision.BILINGUAL:
        return None
    with store.connect() as db:
        db.execute('BEGIN')
        if 'chat_choice' in pin:
            resolved = suggested_revision.choice_context(db, sid, question, before, KEY, _PRESERVE)
            objective, current = resolved if resolved else (question, None)
        else:
            objective, current = question, lookup(db, sid, question, before)
        if current != pin:
            raise ValueError('雙語稿的原稿或選句已變更，請重新指定。')
        editor = prepare_editor(db, sid, objective, pin, [], [], [])
    if editor.blocked:
        return editor.blocked
    return (f'雙語稿會逐字採用「{editor.selected}」。'
            '按「帶入對話建立目標」，保存後開始工作即可翻譯並另存。')


def batch_request(objective):
    if not isinstance(objective, str) or len(objective) > 4000 or not _SOURCE.match(objective.strip()):
        return None
    clauses = standalone_clauses(objective, comma_before=re.compile(r'\s*'))
    if not clauses or any(inquiry for _, _, inquiry in clauses) or not (source := _SOURCE.fullmatch(clauses[0][1])):
        return None
    edits, output, preserve = [], None, False
    for _, clause, _ in clauses[1:]:
        if edit := _EDIT.fullmatch(clause):
            edits.append((edit['old'], edit['new'], 0))
        elif (position := _SELECTION.fullmatch(clause)) and edits and not edits[-1][2]:
            edits[-1] = (*edits[-1][:2], _ordinal(position))
        elif not output and (name := _OUTPUT.fullmatch(clause)):
            output = name
        elif _PRESERVE.fullmatch(clause):
            preserve = True
        else:
            return None
    if not (2 <= len(edits) <= 8 and output and preserve):
        return None
    try:
        src, dest = (artifacts.filename(part['name'].removeprefix('「').removesuffix('」')) for part in (source, output))
    except ValueError:
        return None
    if src.casefold() != dest.casefold() and all(name.lower().endswith('.txt') for name in (src, dest)):
        return src, dest, edits
    return None


def _batch_amendment(src, dest, edits, note):
    edits = edits.copy()
    clauses = standalone_clauses(note, comma_before=re.compile(r'\s*'))
    if not clauses or any(inquiry for _, _, inquiry in clauses):
        raise ValueError('請用確定的項目編號和新值補答。')
    for _, clause, _ in clauses:
        if output := _OUTPUT.fullmatch(clause):
            dest = artifacts.filename(output['name'].removeprefix('「').removesuffix('」'))
            if not dest.lower().endswith('.txt') or dest.casefold() == src.casefold():
                raise ValueError('請另存成與原稿不同的 TXT 檔名。')
            continue
        edit = _EDIT_NUMBER.fullmatch(clause)
        if edit and (index := int(edit[1]) - 1) < len(edits):
            old, new, position = edits[index]
            if location := _SELECTION.fullmatch(edit[2]):
                edits[index] = old, new, _ordinal(location)
                continue
            if replacement := _NEW_LITERAL.fullmatch(edit[2]):
                edits[index] = old, replacement[1], position
                continue
            if original := _CORRECT_ORIGINAL.fullmatch(edit[2]):
                edits[index] = original[1], new, 0
                continue
        raise ValueError('請指定要補答的項目。可寫第2項只改第1處，或第2項新句改成「新文字」。')
    return dest, edits


def _batch_content(body, edits):
    ranges = []
    for index, (old, new, chosen) in enumerate(edits, 1):
        positions = [match.start() for match in re.finditer('(?=' + re.escape(old) + ')', body)]
        if not positions:
            raise ValueError(f'原稿找不到第 {index} 項的完整原句。請補答「第{index}項原句是」和加引號的原文。')
        if (not chosen and len(positions) != 1) or chosen > len(positions):
            raise ValueError(f'第 {index} 項的原句在原稿出現 {len(positions)} 次。請指定位置，例如「第{index}項只改第1處」。')
        start = positions[(chosen or 1) - 1]
        ranges.append((start, start + len(old), index, new))
    ordered = sorted(ranges)
    for before, after in zip(ordered, ordered[1:]):
        if before[1] > after[0]:
            raise ValueError(f'第 {before[2]} 項及第 {after[2]} 項在原稿重疊。請補答不同的原句或出現位置。')
    for start, end, _, new in reversed(ordered):
        body = body[:start] + new + body[end:]
    return body


def _write_or_deliver(pin, dest, content, prior, note, ask, *, companion=None):
    files = [(dest, content)]
    if companion:
        files.append(companion)
    for name, text in files:
        try:
            data = artifacts.payload(name, text)
        except ValueError:
            return ask('替換後的內容超出可交付文字檔的範圍，請調整修訂內容。')
        args = {'filename': name, 'content': text}
        digest = hashlib.sha256(data).hexdigest()
        if not any(s['action']['tool'] == 'write_artifact' and s['action']['args'] == args
                   and s['observation'].get(MARK) == pin and s['observation']['artifact']['sha256'] == digest for s in prior):
            return {'tool': 'write_artifact', 'args': args, 'note': note}, None
    report = f'已依原稿只替換指定文字，另存為「{dest}」。'
    if companion:
        report += f'「{companion[0]}」一併按原內容交付。'
    action = {'tool': 'deliver', 'args': {'filenames': [name for name, _ in files], 'report': report}, 'note': note}
    return action, {name.casefold(): text for name, text in files}


def plan(db, sid, objective, pin, choice, prior):
    """Return the next tool action and the exact archived bytes required for delivery."""
    if pin.get('mode') == suggested_revision.MODE:
        return suggested_revision.plan(db, sid, objective, pin, choice, prior, verified_body(db, sid, pin), _PRESERVE, MARK)
    note = '依指定原檔核對逐字修訂。'

    def ask(question):
        return {'tool': 'ask', 'args': {'question': question}, 'note': note}, None

    if pin.get('mode') == BATCH:
        src, dest, edits = batch_request(objective)
        body = verified_body(db, sid, pin)
        if body is None:
            return ask(f'無法核對這段對話的原交付檔「{src}」。請以可核對的原稿建立修訂工作。')
        for index, amendment in enumerate(choice):
            try:
                dest, edits = _batch_amendment(src, dest, edits, amendment)
            except ValueError as exc:
                if index == len(choice) - 1:
                    return ask(str(exc))
        try:
            content = _batch_content(body, edits)
        except ValueError as exc:
            return ask(str(exc))
        if any(step['action']['tool'] == 'write_artifact' and step['action']['args']['filename'].casefold() == dest.casefold()
               and step['action']['args']['content'] != content for step in prior):
            return ask('此檔名已有先前的修訂稿。請補答新的另存 TXT 檔名。')
        return _write_or_deliver(pin, dest, content, prior, note, ask)
    pair = paired_request(objective) if pin.get('mode') == PAIRED else None
    src, dest, old, new, initial_position = pair[0] if pair else request(objective)
    correction, chosen = choice
    if not correction and not chosen:
        chosen = initial_position
    old = correction or old
    body = verified_body(db, sid, pin)

    if body is None:
        return ask(f'這段對話的原交付紀錄無法核對「{src}」。請確認檔名，或匯入原檔後以該文件建立修訂工作。')
    companion = None
    if pair:
        original = pin['companion']
        unchanged = (verified_body(db, sid, {**pin, **original}) if 'sha256' in original else None)
        if unchanged is None:
            return ask(f'原交付中無法核對要沿用的「{pair[1]}」。請確認同一批交付的檔名。')
        companion = (original['name'], unchanged)
    # Overlapping literal matches also require a choice.
    positions = [m.start() for m in re.finditer('(?=' + re.escape(old) + ')', body)]
    if not positions:
        return ask(f'「{src}」中找不到指定原句。請用「原句是」加上引號內的完整原文補充，例如：原句是「活動照常」。')
    if (not chosen and len(positions) != 1) or chosen > len(positions):
        return ask(f'指定原句在「{src}」中出現 {len(positions)} 次。請指定要改第幾處，例如「只改第1處」。')
    start = positions[(chosen or 1) - 1]
    content = body[:start] + new + body[start + len(old):]
    return _write_or_deliver(pin, dest, content, prior, note, ask, companion=companion)


def validate_steps(db, gid, sid, objective, pin):
    rows = db.execute('SELECT sequence,action_json,observation_json FROM autonomous_steps WHERE goal_id=? ORDER BY sequence',
                      (gid,)).fetchall()
    notes = db.execute('SELECT notes FROM autonomous_goals WHERE id=?', (gid,)).fetchone()[0]
    guidance = goal_guidance_sources.read(db, gid, notes, len(rows))
    replies = goal_reply_sources.read(db, gid, notes, include_positions=True)
    prior = []
    for seq, raw, obs in rows:
        saved, result = strict_json(raw), strict_json(obs)
        chosen = selection(replies, guidance, seq, pin)
        prose = pin.get('mode') in prose_revision.MODES
        if (MARK in result or prose_revision.MARK in result
                or pin.get('mode') == suggested_revision.MODE and saved['tool'] == 'ask'
                or (prose or chosen is not None) and saved['tool'] in ('write_artifact', 'deliver')):
            if prose:
                stamp = result.get(prose_revision.MARK)
                if not isinstance(stamp, dict) or MARK in result:
                    raise ValueError('修訂段落與原交付範圍不符。')
                turn = prepare_editor(db, sid, objective, pin, replies, guidance, prior,
                                      compound=prose_revision.uses_compound_notes(stamp),
                                      rewrite=prose_revision.uses_rewrite_notes(stamp),
                                      pair_scope=prose_revision.uses_pair_scope(stamp))
                if stamp != turn.mark(stamp.get('proposal')):
                    raise ValueError('修訂段落與原交付範圍不符。')
                if saved['tool'] == 'invalid':
                    failure = turn.repair_failure(stamp['proposal'])
                    if (not failure or result.get('error') != failure[1][:500]
                            or result.get('error_phase') != 'validation' or saved.get('args') != {}
                            or {'artifact', 'artifacts', 'failed_action'} & result.keys()):
                        raise ValueError('分項待修紀錄與原譯文不符。')
                    prior.append({'action': saved, 'observation': result})
                    continue
                expected, files = turn.step(stamp['proposal'], replay=True)
            else:
                if result.get(MARK) != pin or chosen is None or prose_revision.MARK in result:
                    raise ValueError('文字修訂步驟與原交付檔及指定替換不符。')
                expected, files = plan(db, sid, objective, pin, chosen, prior)
            if saved != expected:
                raise ValueError('文字修訂內容與原交付檔及指定替換不符。')
            if saved['tool'] == 'ask':
                if result.get('question') != saved['args']['question']:
                    raise ValueError('文字修訂的待答問題不符。')
            else:
                if saved['tool'] == 'write_artifact':
                    args = [saved['args']]
                    receipts = [result['artifact']]
                else:
                    args = [{'filename': name, 'content': files[name.casefold()]} for name in saved['args']['filenames']]
                    receipts = result['artifacts']
                if len(receipts) != len(args):
                    raise ValueError('文字修訂的文件收據與實際內容不符。')
                for item, receipt in zip(args, receipts, strict=True):
                    data = artifacts.payload(item['filename'], item['content'])
                    if (receipt['name'] != item['filename'] or receipt['size_bytes'] != len(data)
                            or receipt['sha256'] != hashlib.sha256(data).hexdigest()):
                        raise ValueError('文字修訂的文件收據與實際內容不符。')
        prior.append({'action': saved, 'observation': result})
