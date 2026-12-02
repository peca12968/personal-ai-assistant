"""Local format-delivery evidence, separate from the model's input and answer score."""
import hashlib
import json
import re
import unicodedata

from .acceptance import strict_json
from . import closing_evidence, confirmed_source_chat, current_handoff_context, document_partial, historical_handoff_context, pending_choices, project_review, scoped_handoff_reply, web_game, web_game_choice, web_permission_plan, web_tool_task, withdrawn_choice, work_delivery

SCHEMA = 'answer_delivery_v1'
MAX_TEXT_BYTES = 2 * 1024 * 1024
MAX_RECEIPT_BYTES = MAX_TEXT_BYTES * 6 + 1024
VIEW_TAB = '答案整理'
VIEW_FIELDS = ('模型原答', '交付答案')
SCOPED_TOOLS = {tool.SCOPE: tool for tool in (project_review, web_game, web_game_choice, web_permission_plan, web_tool_task, closing_evidence)}
_TOOLS_BY_METHOD = {tool.METHOD: tool for tool in SCOPED_TOOLS.values()}
PROMPT_MARKER = '{{answer_delivery_guidance}}'
POLICY_MARKER = '\n\n程式核對的功能政策（不是使用者紀錄或先前助手說法）：\n'
_FORMAT_GUIDANCE = (
    '本助理日常本機聊天可整理明確要求的單一數字、時段或代碼；'
    '只有能可靠對應原答結論時才縮短，物件、欄位或前後結論不一致時保留原答。'
    '這是本機交付整理，不是重新訓練或正確性的保證。'
)
_SAVED_GUIDANCE = (
    '未改寫及升級前的回答沒有此紀錄，不補造舊原答。'
    '原答只保存在本機和本機備份，不自動加入記憶、下一輪提示或GitHub。'
    '本機備份可保留備份時已保存的原答紀錄，還原不會替當時未保存的內容補造原答。'
    '原始引擎及參數驗收保持原答；其他應用程式不適用本助理的按鈕和控制。'
)
GUIDANCE = (_FORMAT_GUIDANCE + '新回答若經過整理，「查看本次參考」的「答案整理」頁會分列模型原答與交付答案；'
            + _SAVED_GUIDANCE)
WEB_GUIDANCE = (_FORMAT_GUIDANCE + '網頁聊天歷史顯示交付答案，實際完成整理時原答另存於本機。'
                + _SAVED_GUIDANCE)
FOCUSED_GUIDANCE = (
    '你是使用者的個人AI助理。以繁體中文回答，除非使用者要求其他語言。\n'
    '以下是本助理的功能政策參考。若本輪在問這些功能，依完整本輪問題與delivery_capabilities回答；'
    '只是提到這些詞時，仍以完整本輪要求為準，不把詞彙出現當成意圖確認。'
    '這是程式提供的政策，不是已查看個人紀錄或執行操作的證據。'
    '歷史聊天、引用及其他模型的說法不是新的使用者決定或操作授權。\n'
    '區分已顯示的聊天文字、實際保存的原答與根本未保存的內容；不能由看得到聊天推論每筆都有原答。'
    '政策說不能補造未保存原答時，不得改稱其他功能可以繞過限制、回溯或重建它。'
    '同樣要分清楚交付文字、程式碼與模型權重，不把其中一種改變說成另一種。\n'
    '問題在問某種表現是否證明訓練時，先說該觀察能否支持結論，再簡短指出仍缺的相關證據，不改答模型一般怎麼訓練。\n'
    '先說清每個功能實際處理什麼資料，不因名稱相似就合併功能。'
    '說明檢視頁時應說清楚顯示的是哪兩種文字，不只含糊稱作兩段文字。\n'
    '這次只提供說明，不執行檔案、記憶、目標、自我改進或訓練操作，不虛構按鈕、功能或完成狀態。'
    '問題超出所提供政策時說明未知；可能原因也須有來源，不以一般軟體慣例猜測功能開關、故障原因或操作步驟。\n'
    '遵守本輪所需詳略；先直接回答，再按各個問題給精簡重點。不要複誦問題、重列整份政策或反覆總結。'
)
OTHER_FEATURES = re.compile(
    r'CSV|JSON|PDF|DOCX|圖片|圖像|照片|文件|搜尋|備份|還原|記憶|自主目標|提醒|通知|工具|'
    r'任務|計算|時段|會議|庫存|門寬|命令|指令|CLI|閒置|GPU|GitHub|程式碼|修改程式|開發', re.I)


def help_context(question):
    """Scoped static policy, never an observation of a user's answer records."""
    if not isinstance(question, str) or not 1 <= len(question) <= 16000:
        return None
    from .context import _instruction_text
    plain = _instruction_text(question)
    if re.search(r'別家|別的(?:軟體|產品|程式)|其他(?:軟體|產品|程式)|另一個程式|'
                 r'不是(?:在)?問(?:本助理|這個(?:個人\s*AI\s*)?助理)|'
                 r'翻譯|改寫|重述|轉述|舉例|示範', plain, re.I):
        return None
    features = OTHER_FEATURES.findall(plain)
    mixed_privacy = bool(features) and all(word.casefold() in {'備份', '還原', '記憶', 'github'} for word in features)
    if features and not (mixed_privacy and re.search(r'原答|原始回覆', plain)):
        return None
    own_app = re.search(r'本助理|(?:這個|這套|我的)(?:個人)?\s*(?:AI\s*)?助理', plain, re.I)
    direct = re.match(r'\s*(?:請問)?(?:答案整理|模型原答|舊回答|整理前(?:的)?(?:原答|完整回答))', plain)
    related = re.search(r'答案整理|模型原答|舊回答|整理前.{0,6}(?:完整回答|原答|回覆)|'
                        r'(?:原答|原始回覆).{0,8}(?:保存|記錄|紀錄|查看)',
                        unicodedata.normalize('NFKC', question))
    if not (own_app or direct) or not related:
        return None
    result = {
        'schema': 'answer_delivery_capabilities_v1',
        'scope': '程式提供的本助理日常本機功能政策，非其他產品、特定回答狀態或實際操作結果。',
        'per_answer_state_observed': False,
    }
    if mixed_privacy:
        result.update(mixed_features=True, privacy={
            'saved_records': '本機備份可保留備份時已保存的答案整理原答紀錄；還原不補造當時未保存的舊原答。',
            'automatic_use': '答案整理原答不自動加入下一輪提示、長期記憶或GitHub程式更新。',
        })
        return result
    training = re.search(r'權重|參數|訓練|學習|自我改進', plain)
    records = not training or re.search(r'原答|舊回答|保存|記錄|紀錄|查看|找回|找不到|頁|哪裡|哪裏|去哪|在哪|欄位|標示|顯示|一致', question)
    if records:
        result['formatting'] = '答案整理只處理交付文字，不是「整理成學習例子」功能，不建立訓練資料。依本輪明確格式整理模型已有結論，不重新解題；無法對應或有矛盾時保留原答。不是權重訓練或正確性的保證。原始引擎與參數驗收保持原答。'
        result['answering_rule'] = '依本輪問題挑相關政策回答，不重述全部資料；沒有實際讀取紀錄或執行工具時，不宣稱已檢查、補出原答或啟動訓練。'
        result['history'] = {
            'visible_chat': '歷史聊天通常是交付給使用者的文字；看得到聊天，不代表每筆都有當時的模型原答紀錄。',
            'text_format': '原答與交付都是文字字串，可以是說明、數字或代碼。某次要求只回代碼，只限制該次交付，不代表所有歷史回答都以代碼儲存。',
            'raw_model_answer': '本頁紀錄只來自新版日常聊天實際改寫且成功保存的回答。其他專用核對流程可能另外保存原答，應依各流程原有紀錄查看，不屬於答案整理頁紀錄。不保證任何指定舊回答都有原答，當時未保存的內容不補造。',
            'reconstruct_unsaved_raw': False,
            'missing_page': '已知可能：本次未改寫，或舊版當時未保存格式整理紀錄。不能僅憑缺頁診斷損壞或要求重訓；政策未提供額外的答案整理啟用開關，勿捏造啟用步驟。',
            'privacy': '原答紀錄留在本機及本機備份，不自動加入記憶、下輪提示或GitHub程式更新。備份可保留備份時已保存的原答，還原不補造當時未保存的內容。',
        }
        result['view'] = {
            'entry': ['查看本次參考', VIEW_TAB], 'fields': list(VIEW_FIELDS),
            'semantic_consistency_flags': False,
            'meaning': f'此頁逐段顯示「{VIEW_FIELDS[0]}」與「{VIEW_FIELDS[1]}」兩份文字，沒有物件、欄位或前後結論的自動語意一致性旗標；內容雜湊相符也不等於答案正確。',
        }
    mechanics = re.search(r'佇列|例子|自我改進|(?:怎麼|如何|步驟|準備|啟動).{0,20}(?:訓練|權重|參數)|'
                          r'(?:訓練|權重|參數).{0,20}(?:怎麼|如何|步驟|準備|啟動)', plain)
    if training and mechanics:
        result['training'] = {
            'distinctions': '答案整理只處理交付文字，不建立訓練例子；「整理成學習例子」是另一個入口。程式自我改進改程式或提示；確認佇列只存待訓練例子，三者都不更新權重。',
            'parameter_update': '另行準備並明確啟動有限本機訓練，使用已確認的完整正確問答；原錯誤回答與更正意見不直接當訓練目標。候選須驗收並明確選用，不自動切換。',
        }
    elif training:
        result['training_evidence'] = '文字變短、只回代碼或格式整理，均不足以證明Qwen參數更新；還須核對實際訓練、權重差異及重載驗收紀錄。先後發生不證明因果，這是所缺證據的說明，不是訓練教學。'
    if (re.search(r'整理前.{0,6}(?:完整回答|原答)|模型原答|原始回覆', plain)
            and re.search(r'所有|全部|每一?筆|舊回答', plain)):
        result['question_focus'] = '可能的指涉焦點：此處問的是模型原答的保存及可查看範圍，不是一般聊天交付是否存在；仍以完整本輪問題為準。'
    return result


def focused_help(context):
    """Use the focused guide only for scoped text-only policy questions."""
    return (isinstance(context.get('delivery_capabilities'), dict)
            and context['delivery_capabilities'].get('schema') == 'answer_delivery_capabilities_v1'
            and not context['delivery_capabilities'].get('mixed_features')
            and not context.get('documents', {}).get('catalog')
            and not context.get('documents', {}).get('excerpts') and not context.get('image_inputs'))


def policy_reference(context):
    """Regenerate static facts; never elevate supplied context strings to policy."""
    if not isinstance(context, dict):
        return None
    expected = help_context(context.get('current_request'))
    if expected is not None and context.get('delivery_capabilities') == expected:
        return expected
    return None


def digest(text):
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_BYTES:
        raise ValueError('答案整理紀錄缺少有效文字。')
    raw = text.encode('utf8')
    if len(raw) > MAX_TEXT_BYTES:
        raise ValueError('答案整理紀錄超過文字上限。')
    return hashlib.sha256(raw).hexdigest()


def make_receipt(raw, delivered, *, method='daily_format_v1'):
    if raw == delivered:
        return None
    receipt = dict(schema=SCHEMA, method=method, raw_answer=raw,
                   raw_sha256=digest(raw), delivered_sha256=digest(delivered))
    validate(receipt, delivered)
    return receipt


def validate(receipt, delivered):
    if (not isinstance(receipt, dict) or set(receipt) != {
            'schema', 'method', 'raw_answer', 'raw_sha256', 'delivered_sha256'}
            or receipt['schema'] != SCHEMA or receipt['method'] not in (
                'daily_format_v1', document_partial.METHOD, pending_choices.CLARIFICATION_METHOD,
                pending_choices.CONFIRMED_METHOD, confirmed_source_chat.TRANSFER_METHOD, confirmed_source_chat.REPAIR_METHOD,
                historical_handoff_context.METHOD, current_handoff_context.METHOD,
                *scoped_handoff_reply.DELIVERY_METHODS, *_TOOLS_BY_METHOD)
            or receipt['raw_sha256'] != digest(receipt['raw_answer'])
            or receipt['delivered_sha256'] != digest(delivered)
            or receipt['raw_answer'] == delivered):
        raise ValueError('答案整理紀錄與原答或交付內容不符。')
    return receipt


def save(db, message_id, delivered, receipt):
    validate(receipt, delivered)
    db.execute('INSERT INTO answer_deliveries(message_id,payload) VALUES(?,?)',
               (message_id, json.dumps(receipt, ensure_ascii=False)))


def check_clarification_history(db, context, sid, user_id):
    extended = work_delivery.HISTORY_KEY in context
    history = work_delivery.source_history(context) if extended else context['recent_conversation']
    if not history:
        raise ValueError('候選釐清與原問題、選項或對話來源不符。')
    start = history[0]['message_id'] if extended else context['decision_sources']['採用來源'][0]
    limit = work_delivery.HISTORY_LIMIT if extended else 16
    expected = [(r['message_id'], r['role'], r['content']) for r in history if r['message_id'] >= start]
    actual = db.execute('''SELECT id,role,CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
        FROM messages WHERE session_id=? AND id>=? AND id<? AND id NOT IN
        (SELECT message_id FROM local_memory_messages) ORDER BY id LIMIT ?''',
        (MAX_TEXT_BYTES, sid, start, user_id, limit + 1))
    if list(map(tuple, actual)) != expected or len(expected) > limit:
        raise ValueError('候選釐清與原問題、選項或對話來源不符。')


def _check_scoped_choice(db, message_id, delivered, method=None):
    from . import answer_runs

    record = db.execute('''SELECT CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END,
                            q.id, q.content, q.session_id,
                            CASE WHEN length(CAST(r.context_json AS BLOB))<=? THEN r.context_json END
        FROM answer_contexts c JOIN answer_runs r ON r.answer_message_id=c.message_id
        JOIN messages q ON q.id=r.user_message_id AND q.role='user' AND q.session_id=r.session_id
        JOIN messages a ON a.id=c.message_id AND a.session_id=q.session_id AND a.id>q.id
        WHERE c.message_id=? AND r.status='succeeded' AND a.role='assistant' ''',
                        (MAX_TEXT_BYTES, MAX_TEXT_BYTES, message_id)).fetchone()
    try:
        context = strict_json(record[0])
        if context.get('response_mode') == work_delivery.LOCAL_MODE:
            metadata = {answer_runs.ORIGIN_FIELD, answer_runs.TIMING_FIELD}
            source_context = {key: value for key, value in context.items() if key not in metadata}
            if (context.get(answer_runs.ORIGIN_FIELD) != 'local_tool' or answer_runs.USAGE_FIELD in context
                    or source_context != strict_json(record[4])):
                raise ValueError
        elif record[0] != record[4]:
            raise ValueError
        verified = pending_choices.verified_output(context, allow_legacy_pending_fill=True)
        if (context['current_request'] != record[2] or not verified or verified[0] != delivered
                or (method is not None and verified[1] != method)):
            raise ValueError
        check_clarification_history(db, context, record[3], record[1])
        work_delivery.check_local_parent(db, context, record[3], record[1])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        raise ValueError('候選釐清與原問題、選項或對話來源不符。') from None


def scoped_prompt_data(context):
    return json.dumps(context, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')


def tool_from_prompt(prompt):
    from .engine import is_iis_chat, render_prompt
    from .local_chat_budget import DATA_BOUNDARY

    guide, boundary, payload = prompt.rpartition(DATA_BOUNDARY)
    if not boundary or all(guide != tool.GUIDANCE for tool in SCOPED_TOOLS.values()):
        return None
    context = strict_json(payload)
    tool = SCOPED_TOOLS.get(context.get('context_scope')) if isinstance(context, dict) else None
    if tool is not None and is_iis_chat(context) and render_prompt(context) == prompt:
        return tool, context[tool.FIELD]
    return None


def check_scoped_tool(tool, context, question, delivered, receipt):
    plan = context.get(tool.FIELD)
    if (context.get('context_scope') != tool.SCOPE or context.get('current_request') != question
            or not isinstance(plan, dict) or plan.get('request') != question or not receipt
            or receipt['method'] != tool.METHOD):
        raise ValueError(tool.BINDING_ERROR)
    raw = receipt['raw_answer']
    if tool is web_tool_task:
        if web_tool_task.EVIDENCE not in context:
            raise ValueError(tool.BINDING_ERROR)
        expected, _ = tool.replay(plan, raw, context[web_tool_task.EVIDENCE])
    else:
        expected = tool.render_model_answer(plan, raw)
    if tool is closing_evidence and context.get(tool.SELECTION) != tool.selections(plan, raw):
        raise ValueError(tool.BINDING_ERROR)
    if expected != delivered:
        raise ValueError(tool.BINDING_ERROR)


def read_db(db, message_id):
    row = db.execute('''SELECT CASE WHEN length(CAST(d.payload AS BLOB))<=? THEN d.payload END,
        m.content,m.role,r.status,
        CASE WHEN json_valid(c.payload) THEN json_extract(c.payload,'$.context_scope') END
        FROM answer_deliveries d
        JOIN messages m ON m.id=d.message_id
        LEFT JOIN answer_contexts c ON c.message_id=m.id
        LEFT JOIN answer_runs r ON r.answer_message_id=m.id WHERE d.message_id=?''',
        (MAX_RECEIPT_BYTES, message_id)).fetchone()
    if row is None:
        return None
    if (row[2] != 'assistant' or row[3] != 'succeeded' or not isinstance(row[0], str)
            or len(row[0]) > MAX_RECEIPT_BYTES or len(row[0].encode('utf8')) > MAX_RECEIPT_BYTES):
        raise ValueError('答案整理紀錄不屬於已完成回答或超過上限。')
    receipt = validate(strict_json(row[0]), row[1])
    if receipt['method'] in (pending_choices.CLARIFICATION_METHOD, pending_choices.CONFIRMED_METHOD):
        _check_scoped_choice(db, message_id, row[1], receipt['method'])
    tool = SCOPED_TOOLS.get(row[4]) or _TOOLS_BY_METHOD.get(receipt['method'])
    if tool is not None:
        path = '$.' + tool.FIELD
        source = db.execute('''SELECT c.payload,q.content,r.session_id,q.id FROM answer_runs r
            JOIN answer_contexts c ON c.message_id=r.answer_message_id
            JOIN messages q ON q.id=r.user_message_id AND q.session_id=r.session_id AND q.role='user'
            JOIN messages a ON a.id=c.message_id AND a.session_id=r.session_id AND a.id>q.id
            WHERE c.message_id=? AND length(CAST(c.payload AS BLOB))<=?
              AND json_extract(c.payload,?)=json_extract(r.context_json,?)''',
            (message_id, MAX_TEXT_BYTES, path, path)).fetchone()
        if source is None:
            raise ValueError(tool.BINDING_ERROR)
        saved_context = strict_json(source[0])
        if tool is closing_evidence:
            plan = saved_context.get(tool.FIELD)
            if not isinstance(plan, dict) or plan.get('request') != source[1]:
                raise ValueError(tool.BINDING_ERROR)
            tool.validate_origin(db, source[2], source[3], plan)
        check_scoped_tool(tool, saved_context, source[1], row[1], receipt)
    if receipt['method'] == document_partial.METHOD:
        context = db.execute('''SELECT CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END
                              FROM answer_contexts WHERE message_id=?''', (MAX_TEXT_BYTES, message_id)).fetchone()
        try:
            plan = document_partial.build_plan(strict_json(context[0])['documents'])
            if plan is None or document_partial.render(receipt['raw_answer'], plan) != row[1]:
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            raise ValueError('文件部分回答與保存的來源及原答不符。') from None
    if receipt['method'] in scoped_handoff_reply.DELIVERY_METHODS:
        from .local_answer_receipts import load_context

        saved = db.execute('SELECT payload FROM answer_contexts WHERE message_id=?', (message_id,)).fetchone()
        context = load_context(saved[0]) if saved else None
        if (not isinstance(context, dict) or context.get('answer_origin') != 'model'
                or scoped_handoff_reply.replay_delivery(context, receipt['raw_answer'], receipt['method']) != row[1]):
            raise ValueError('交件整理與保存的輸出格式、補答或模型原答不符。')
    if receipt['method'] == historical_handoff_context.METHOD:
        from .local_answer_receipts import load_context

        saved = db.execute('SELECT payload FROM answer_contexts WHERE message_id=?', (message_id,)).fetchone()
        context = load_context(saved[0]) if saved else None
        if (not isinstance(context, dict) or context.get('answer_origin') != 'model'
                or historical_handoff_context.clarify_delivery(context, receipt['raw_answer']) != row[1]):
            raise ValueError(historical_handoff_context.ERROR)
    if receipt['method'] == current_handoff_context.METHOD:
        from .local_answer_receipts import load_context

        saved = db.execute('SELECT payload FROM answer_contexts WHERE message_id=?', (message_id,)).fetchone()
        context = load_context(saved[0]) if saved else None
        if not isinstance(context, dict):
            raise ValueError(current_handoff_context.ERROR)
        current_handoff_context.validate_delivery(context, row[1], receipt, context.get('answer_origin'))
    if receipt['method'] == confirmed_source_chat.REPAIR_METHOD:
        from .local_answer_receipts import load_context

        saved = db.execute('SELECT payload FROM answer_contexts WHERE message_id=?', (message_id,)).fetchone()
        context = load_context(saved[0]) if saved else None
        if (not isinstance(context, dict) or context.get('answer_origin') != 'model'
                or confirmed_source_chat.repair_handoff_output(context, receipt['raw_answer']) != row[1]):
            raise ValueError('補件交接與保存的文件行、原答或交付內容不符。')
    if receipt['method'] == confirmed_source_chat.TRANSFER_METHOD:
        from .local_answer_receipts import load_context

        saved = db.execute('SELECT payload FROM answer_contexts WHERE message_id=?', (message_id,)).fetchone()
        context = load_context(saved[0]) if saved else None
        if (not isinstance(context, dict) or context.get('answer_origin') != 'model'
                or confirmed_source_chat.transfer_answer(context, receipt['raw_answer']) != row[1]):
            raise ValueError('移轉條件與保存的文件行、原答或交付內容不符。')
    return receipt


def read(store, message_id):
    with store.connect() as db:
        return read_db(db, message_id)


def describe(store, message_id):
    with store.connect() as db:
        receipt = read_db(db, message_id)
        if receipt is None:
            return None
        delivered = db.execute('SELECT content FROM messages WHERE id=?', (message_id,)).fetchone()[0]
        description = {
            document_partial.METHOD: '程式依本輪來源狀態填入引用與缺漏說明。',
            project_review.METHOD: '模型摘要依序連結到當時讀取的本機 Git 提交。',
            web_game.METHOD: '保存模型提出的遊戲設定與實際交付文字。',
            web_game_choice.METHOD: '保存模型選擇的玩法、設定及交付文字。',
            web_tool_task.METHOD: '保存模型選擇的工具與參數，並核對實際交付。',
            pending_choices.CLARIFICATION_METHOD: '程式依使用者的問題和對話來源追問待確認的欄位或候選，或交付指定的待確認文字。',
            pending_choices.CONFIRMED_METHOD: '程式依使用者指定的範圍核對來源並逐字交付原值。',
            scoped_handoff_reply.METHOD: '程式依原交件要求，先追問下一個缺少的工作欄位。',
            scoped_handoff_reply.SOURCE_METHOD: '程式依同一工作最新的使用者原話，補入模型遺漏的待確認欄位。',
            scoped_handoff_reply.TABLE_GAP_METHOD: '程式依交接表的缺欄標記，按原順序詢問下一個欄位。',
            scoped_handoff_reply.CODE_METHOD: '程式依原交件要求，只追問該工作仍缺的編號。',
            scoped_handoff_reply.CODE_FINAL_METHOD: '程式採用模型明確標示的修正後交付說明，保留完整原答供查核。',
            scoped_handoff_reply.FINAL_METHOD: '程式按工作及欄位核對已確認的補答，將它們填入原交件。',
            historical_handoff_context.METHOD: '程式依保存的舊交付來源補足追問，保留模型原本的其他欄值。',
            current_handoff_context.METHOD: '交付前按正式原話核對各工作，修正不符的欄值、追問或 JSON 格式。',
            confirmed_source_chat.TRANSFER_METHOD: '程式核對同一對象及文件行，依原文補入遺漏的移轉條件與去處。',
            confirmed_source_chat.REPAIR_METHOD: '模型只判讀補件欄位。程式依保存的原文、已核對欄位與原格式組成交件。',
        }.get(receipt['method'], '這是本機格式整理，沒有重新呼叫模型，不代表模型權重或正確率改善。')
        return (description + '\n\n' +
                VIEW_FIELDS[0] + '：\n' + receipt['raw_answer'] + '\n\n' + VIEW_FIELDS[1] + '：\n' + delivered)


def validate_saved(db):
    for message_id, size in db.execute('SELECT message_id,length(CAST(payload AS BLOB)) FROM answer_deliveries'):
        if type(size) is not int or not 0 < size <= MAX_RECEIPT_BYTES or read_db(db, message_id) is None:
            raise ValueError('答案整理紀錄超過上限或關聯不完整。')
    scopes = ','.join('?' for _ in SCOPED_TOOLS)
    missing_tool_receipt = db.execute(f'''SELECT 1 FROM answer_contexts c WHERE
        CASE WHEN json_valid(c.payload) THEN json_extract(c.payload,'$.context_scope') END IN ({scopes})
        AND NOT EXISTS (SELECT 1 FROM answer_deliveries d WHERE d.message_id=c.message_id) LIMIT 1''',
        tuple(SCOPED_TOOLS)).fetchone()
    if missing_tool_receipt:
        raise ValueError('工具交付缺少答案整理紀錄。')
    # These source-bound deliveries may have no formatting receipt.
    for message_id, delivered in db.execute('''SELECT c.message_id,m.content FROM answer_contexts c
        JOIN messages m ON m.id=c.message_id
        WHERE CASE WHEN json_valid(c.payload) THEN
            json_type(c.payload,?) IS NOT NULL OR json_type(c.payload,?) IS NOT NULL
            OR json_type(c.payload,?) IS NOT NULL OR json_type(c.payload,?) IS NOT NULL
            OR json_extract(c.payload,'$.response_mode')=? END
          AND NOT EXISTS (SELECT 1 FROM answer_deliveries d WHERE d.message_id=c.message_id)''',
        ('$.' + work_delivery.HISTORY_KEY, *('$.decision_sources.' + key for key in withdrawn_choice.LINKED_SOURCES),
         '$.decision_sources.' + work_delivery.RESUME_CURRENT_FIELDS, work_delivery.LOCAL_MODE)):
        _check_scoped_choice(db, message_id, delivered)
