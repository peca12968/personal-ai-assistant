"""Answer direct questions about the IIS assistant's installed tool scope."""
import re
import unicodedata

from . import local_answer_receipts
from .context import BRIEF_MESSAGE_PREFIX

MODE = 'local_web_capabilities'
FIELD = 'web_capabilities'
VERSION = 16
HANDOFF_HELP_TOPICS = ('overview', 'handoff', 'handoff_csv')
COST_SCOPE_REQUIRED = '請先說明你問的是哪個工具或服務。若是這個本機助理，可問「用這個助理寫程式需要付費嗎？」。'
COST_SOURCE_CHANGED = '前一則程式能力說明已變更，請重新載入對話後再問。'
_QUESTION = re.compile(
    r'(?:那 *)?你 *(?:'
    r'(?P<overview>(?:現在|目前)? *(?:能做什麼|可以做什麼|有哪些功能))[。?]?'
    r'|(?:有辦法|能|可以) *(?:(?P<github>(?:存取|看到|查看|看|讀取) *(?:我的 *)?GitHub)'
    r'|(?P<game>(?:做|製作|開發) *遊戲)) *(?:嗎[。?]?|\?))', re.I
)
_TOOL_QUESTION = re.compile(r'(?:那 *)?你 *(?:(?:現在|目前) *)?(?:'
                            r'(?:有|能用|可以用) *(?:哪些|什麼)工具[。?]?'
                            r'|(?:能|可以|有辦法) *做任何(?:事|事情)嗎[。?]?)')
_SKILL_QUESTION = re.compile(r'(?:(?:請 *)?列出 *(?:可用 *)?(?:技能|skills?)|'
                             r'你 *(?:目前 *)?有 *(?:哪些|什麼) *(?:技能|skills?))[。?]?', re.I)
_MODEL_OFF = r'(?:模型(?:關閉|關著|關掉)|(?:不(?:開|啟用|使用)|沒開)模型)(?:(?:的)?(?:時(?:候)?|情況下))?[, ]*'
_CAN = r'(?:(?:那 *)?你 *)?(?:還能|能不能|可不可以|有辦法|能|可以) *'
_YES_NO = r'(?:嗎[。?]?|\?)'
_CONFIRMED_WORK = (r'(?:已(?:確認|核對)(?:的)? *交接(?:工作|項目|資料|部分)?'
                   r'|交接(?:裡|內|中)?(?:的)?已(?:確認|核對)(?:的)?(?:工作|項目|資料|部分))')
_HANDOFF_CSV = re.compile(
    rf'(?:{_MODEL_OFF})?{_CAN}(?:先 *)?(?:只 *)?(?:(?:把|將) *)?{_CONFIRMED_WORK}'
    rf' *(?:先 *)?(?:匯出|下載)(?:成|為)? *CSV *{_YES_NO}', re.I)
_HANDOFF_HELP = re.compile(
    rf'(?:{_MODEL_OFF}{_CAN}(?:(?:做|完成|處理) *)?(?:具名)?交接 *{_YES_NO}'
    r'|(?:請問[, ]*)?(?:要)?(?:怎麼|如何)(?:開始|做|完成)(?:具名)?交接[。?]?'
    r'|(?:請問[, ]*)?(?:要)?(?:怎麼|如何)(?:補答|補上)交接(?:裡|中|的)?(?:缺少的|待補的)?(?:欄位|資料)[。?]?'
    r'|交接(?:缺|少)(?:一)?(?:欄|資料)[, ]*(?:怎麼|如何)補(?:答|上)?[。?]?)')
_CODING_HELP = re.compile(
    rf'(?:{_MODEL_OFF})?(?:{_CAN}|你 *會 *)(?:(?:幫我|協助我) *)?'
    rf'(?:(?:寫|撰寫)程式(?:碼)?|(?:解說|解釋|看懂|讀懂)程式碼) *{_YES_NO}')
_COST = r'(?:要不要錢|要錢|是否收費|(?:會|要)?收費|(?:需不需要|需要|會|要|有)?(?:付費|花錢|費用))'
_CODING_COST = re.compile(
    rf'(?:用|使用) *(?:這個(?:個人|本機)?(?:AI *)?助理|這個網頁(?:的本機模型)?) *'
    rf'(?:寫(?:程式碼|程式)|撰寫程式(?:碼)?|解說程式碼) *{_COST} *{_YES_NO}', re.I)
_COST_FOLLOWUP = re.compile(rf'(?:(?:那(?:麼)?|這樣)[, ]*)?{_COST} *{_YES_NO}')
_ANSWERS_V1 = {
    'overview': ('我能查本機專案的 Git 提交、逐字讀取指定版本的檔案、查閱本對話已匯入的文件，'
                 '也能用明寫的算式精確計算。開啟「使用模型」後，我也能寫程式草稿、整理資料和摘要 Git 提交。'
                 '\n\n例如，輸入「查看本機專案最近三次提交。」就能看到完整提交編號。'),
    'github': ('我可以讀取 F 槽助理專案的本機 Git。輸入「查看本機專案最近三次提交。」可查看已在這台電腦保存的提交。'
               '要查 GitHub 遠端儲存庫、PR 或即時更新，這個網頁還需要連接 GitHub 並取得對應儲存庫的讀取權限。'),
    'game': ('我能幫你完成遊戲設計、程式碼與測試步驟。開啟「使用模型」後，告訴我要玩的平台和核心玩法，'
             '我可以先給你一個最小可玩版本的程式碼。若要我直接在電腦建立專案、執行測試或發布，'
             '這個網頁還需要接入工作區和執行工具。'),
}
_ANSWERS_V2 = {
    **_ANSWERS_V1,
    'overview': _ANSWERS_V1['overview'] + '\n\n也可製作反應遊戲、直接試玩並下載 HTML。',
    'game': ('我可以製作可試玩、可下載的 HTML 反應遊戲。輸入以下指令即可建立。'
             '\n製作 HTML 反應遊戲「太空訊號」，時限 10 秒。'
             '\n\n其他玩法可開啟「使用模型」，請我協助遊戲設計、程式碼與測試步驟。'),
}
_ANSWERS_V3 = {
    **_ANSWERS_V2,
    'game': (_ANSWERS_V2['game'] + '\n\n也可用自然語言讓模型提議範本設定。開啟「使用模型」後輸入以下指令。'
             '\n用模型製作反應遊戲：叫夜班訊號，給我十二秒和六個格子。'),
}
_ANSWERS_V4 = {
    **_ANSWERS_V3,
    'game': _ANSWERS_V3['game'] + '\n\n遊戲建立後，可接著說「上一個遊戲時限改成二十秒。」其他設定會沿用。',
}
_ANSWERS_V5 = {
    **_ANSWERS_V4,
    'github': ('可以查閱 peca12968/personal-ai-assistant 公開庫的遠端提交。'
               '輸入「查看 GitHub 公開庫最近三次提交。」可查預設分支並開啟提交來源。'
               '要查 F 槽已保存的版本，請輸入「查看本機專案最近三次提交。」'),
}
_ANSWERS_V6 = {
    **_ANSWERS_V5,
    'github': _ANSWERS_V5['github'] + '想查兩邊差異，可輸入「比較本機專案與 GitHub 的版本。」',
}
_ANSWERS_V7 = {
    **_ANSWERS_V6,
    'github': (_ANSWERS_V6['github'] + '\n\n取得完整提交編號後，可用以下格式查當時版本的檔案原文。'
               '\n查閱 GitHub 提交 <編號> 的「README.md」第 1–3 行。'),
}
_ANSWERS_V8 = {
    **_ANSWERS_V7,
    'game': (_ANSWERS_V7['game'] + '\n\n也可製作依序點亮格子的記憶遊戲。'
             '\n製作 HTML 記憶遊戲「航道燈號」，共 3 關。'),
    'github': (_ANSWERS_V7['github'] + '\n\n也可在列出清單後依順序選取。'
               '\n查閱剛列出的第二筆 GitHub 提交的「README.md」第 1–3 行。'),
}
_ANSWERS_V9 = {
    **_ANSWERS_V8,
    'game': (_ANSWERS_V8['game'] + '\n\n也可先開啟「使用模型」，用玩法描述讓模型選擇範本。'
             '\n用模型製作遊戲：叫極光索引，讓我記住燈號出現的順序，共五關。'),
}
_ANSWERS_V10 = {
    **_ANSWERS_V9,
    'overview': ('我能讀本機專案的 Git 提交、查指定 GitHub 公開庫的遠端提交和原文、讀已匯入的文件、'
                 '精確計算，以及製作可試玩或下載的 HTML 反應與記憶遊戲。'
                 '\n\n查看本機專案最近三次提交。\n查看 GitHub 公開庫最近三次提交。'
                 '\n製作 HTML 記憶遊戲「航道燈號」，共 3 關。'
                 '\n\n開啟「使用模型」後，可以「用工具處理：」加上工作描述，由本機模型選工具。'
                 '私人庫、任意執行程式及發布需要另外接入對應工具與權限。'),
}
_ANSWERS_V11 = {
    **_ANSWERS_V10,
    'github': _ANSWERS_V10['github'] + '\n\n也可以問「我的 GitHub 最近兩筆改了什麼？」查看變更的檔案。',
}
_ANSWERS_V12 = {
    **_ANSWERS_V11,
    'game': _ANSWERS_V11['game'] + '\n\n按「存成本機專案」可將同一版遊戲保存為可編輯的離線 HTML。',
}
_ANSWERS_V13 = {
    **_ANSWERS_V12,
    'overview': _ANSWERS_V12['overview'] + ('\n\n新增技能可直接從聊天使用。\n'
                                           '做一個貪食蛇。\n2028-02-29 是星期幾？\n2.5 公斤換算成公克。'),
    'game': _ANSWERS_V12['game'] + ('\n\n也能直接做貪食蛇，指定棋盤、速度及目標分數。\n'
                                   '製作 HTML 貪食蛇「溫室巡航」，棋盤 10×8，目標 5 分，慢速。'),
}
_BRIEF_ANSWERS = {
    'overview': ('我能用已接好的工具查指定的 GitHub 公開庫、讀本機提交與匯入文件、精確計算及交付 HTML 遊戲。'
                 '開啟「使用模型」後可用「用工具處理：」讓模型幫你選工具。'),
    'github': ('可以查 peca12968/personal-ai-assistant 公開庫。'
               '輸入「查看 GitHub 公開庫最近三次提交。」即可查遠端提交。私人庫需要另外授權。'),
    'game': ('可以製作可試玩、可下載的 HTML 反應與記憶遊戲。'
             '\n製作 HTML 記憶遊戲「航道燈號」，共 3 關。'),
}
_BRIEF_V13 = {
    **_BRIEF_ANSWERS,
    'overview': _BRIEF_ANSWERS['overview'] + '也可直接算日期、換算單位和做可試玩的貪食蛇。',
    'game': ('可以做反應遊戲、記憶遊戲和貪食蛇。輸入「做一個貪食蛇。」可試玩、下載或存成本機專案。'),
}
_HANDOFF_EXPORT_EXAMPLE = '把交接 #123 的已確認工作匯出成 CSV。依序保留工作、欄位、交付值、來源訊息編號。'
_HANDOFF_OPEN_EXAMPLE = ('交班前幫我核對「上午點收」和「下午移交」的箱號。按這個順序給一行 JSON，'
                         '工作名稱當欄名，另加「追問」。沒定案的欄填 null，只問還缺的那件。')
_HANDOFF_SUMMARY = '模型關閉時也能核對同一段對話的兩件工作、補答待確認欄位，並把已確認的部分匯出成 CSV。'
_ANSWERS_V14 = {
    **_ANSWERS_V13,
    'overview': _ANSWERS_V13['overview'] + '\n\n' + _HANDOFF_SUMMARY + '可問「模型關閉時還能交接嗎？」查看做法。',
    'handoff': ('可以。只要兩件工作在同一段對話各有可核對的正式紀錄，模型關閉時也能交接。'
                '有撤回或尚待確認的欄位時，會保留已確認的值，只問下一個缺欄。'
                '知道新值後，可在同一段對話直接回覆。\n就用「A-02」。'
                '\n\n兩件工作已有正式原話時，可送出下列寫法，將名稱和欄位換成你的資料。\n'
                f'{_HANDOFF_OPEN_EXAMPLE}'),
    'handoff_csv': ('可以。先展開同一段對話的交接回答，找到「交接答覆」編號，再把範例中的 #123 換成該編號。\n\n'
                    f'{_HANDOFF_EXPORT_EXAMPLE}\n\n'
                    '按「下載已確認工作 CSV」。檔案會保留已確認的值及來源訊息編號。'
                    '如果當前交接還有待補欄位，可以接著回覆原追問。\n就用「A-02」。'),
}
_BRIEF_V14 = {
    **_BRIEF_V13,
    'overview': _BRIEF_V13['overview'] + _HANDOFF_SUMMARY,
    'handoff': ('可以。用同一段對話裡兩件工作的正式原話交接。已撤回或待確認的欄位會逐一追問。'
                '知道新值後可在原對話回覆。\n就用「A-02」。'),
    'handoff_csv': ('可以。把 #123 換成同一段對話裡的交接答覆編號並送出。'
                    f'\n{_HANDOFF_EXPORT_EXAMPLE}\n再按「下載已確認工作 CSV」。'),
}
_CODING_SUMMARY = '開啟「使用模型」後，可用所選的本機模型草擬、解說程式碼並提供測試範例。'
_ANSWERS_V15 = {
    **_ANSWERS_V14,
    'overview': _ANSWERS_V14['overview'] + '\n\n' + _CODING_SUMMARY + '可問「你有辦法寫程式碼嗎？」查看做法。',
    'coding': (_CODING_SUMMARY + '請在對話指定語言、用途和預期輸入輸出。'
               '\n請用 Python 寫一個把攝氏轉成華氏的函式，附兩個測試例。'
               '\n\n模型關閉時，可查閱本機助理專案已提交的程式碼，也可製作、試玩及下載支援的 HTML 遊戲。'
               '\n\n一般聊天會把程式草稿交在回覆中。直接修改其他專案的檔案或執行任意程式，需要對應的工作區工具與權限。'),
}
_BRIEF_V15 = {
    **_BRIEF_V14,
    'overview': _BRIEF_V14['overview'] + _CODING_SUMMARY,
    'coding': (_CODING_SUMMARY + '模型關閉時可查本機 Git 已提交的程式碼或製作支援的 HTML 遊戲。'
               '直接改檔或執行外部專案需要對應工具與權限。'),
}
_CODING_COST_ANSWER = ('用這個個人助理網頁的本機 Qwen 寫程式，推理在你的電腦執行，OpenAI API 費用為零。'
                       '運算會使用本機硬體和電力。若你的程式另外呼叫外部 API 或雲端服務，費用由該服務決定。')
_ANSWERS_V16 = {**_ANSWERS_V15, 'coding_cost': _CODING_COST_ANSWER}
_BRIEF_V16 = {**_BRIEF_V15, 'coding_cost': _CODING_COST_ANSWER}
_ANSWERS = {1: _ANSWERS_V1, 2: _ANSWERS_V2, 3: _ANSWERS_V3, 4: _ANSWERS_V4, 5: _ANSWERS_V5,
            6: _ANSWERS_V6, 7: _ANSWERS_V7, 8: _ANSWERS_V8, 9: _ANSWERS_V9, 10: _ANSWERS_V10,
            11: _ANSWERS_V11, 12: _ANSWERS_V12, 13: _ANSWERS_V13, 14: _ANSWERS_V14, 15: _ANSWERS_V15,
            16: _ANSWERS_V16}


def requested_topic(question, *, version=VERSION):
    if version >= 10 and isinstance(question, str):
        question = question.strip().removeprefix(BRIEF_MESSAGE_PREFIX).lstrip()
    if isinstance(question, str) and len(question) <= 80:
        normalized = unicodedata.normalize('NFKC', question).strip()
        match = _QUESTION.fullmatch(normalized)
        if match:
            return match.lastgroup
        if version >= 10 and _TOOL_QUESTION.fullmatch(normalized):
            return 'overview'
        if version >= 13 and _SKILL_QUESTION.fullmatch(normalized):
            return 'overview'
        if version >= 14 and _HANDOFF_CSV.fullmatch(normalized):
            return 'handoff_csv'
        if version >= 14 and _HANDOFF_HELP.fullmatch(normalized):
            return 'handoff'
        if version >= 15 and _CODING_HELP.fullmatch(normalized):
            return 'coding'
        if version >= 16 and _CODING_COST.fullmatch(normalized):
            return 'coding_cost'
    return None


def cost_followup(question):
    if not isinstance(question, str):
        return False
    text = question.strip().removeprefix(BRIEF_MESSAGE_PREFIX).lstrip()
    return len(text) <= 80 and _COST_FOLLOWUP.fullmatch(unicodedata.normalize('NFKC', text)) is not None


def is_coding_plan(plan):
    return (isinstance(plan, dict) and type(plan.get('version')) is int and plan['version'] in _ANSWERS
            and requested_topic(plan.get('request'), version=plan['version']) == 'coding')


def capture_cost_followup(db, sid, before, question):
    if not cost_followup(question):
        return None
    rows = db.execute('''SELECT m.id, m.role, CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                         FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
                         WHERE m.session_id=? AND m.id<? ORDER BY m.id DESC LIMIT 2''',
                      (local_answer_receipts.MAX_JSON_BYTES, sid, before)).fetchall()
    if len(rows) != 2 or rows[0][1] != 'assistant' or rows[0][2] is None or rows[1][1] != 'user':
        return None
    mid, _, raw = rows[0]
    context = local_answer_receipts.load_context(raw)
    if not isinstance(context, dict) or context.get('response_mode') != MODE:
        return None
    receipt = context.get(FIELD)
    if not isinstance(receipt, dict) or not is_coding_plan(receipt.get('plan')):
        return None

    def check_origin(db, session, user_id, plan):
        if session != sid or user_id != rows[1][0]:
            raise ValueError(COST_SOURCE_CHANGED)

    local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate, validate_origin=check_origin)
    return {'request': question, 'version': VERSION, 'parent': mid}


def accepts_cost_followup(store, sid, question, before):
    if store is None or sid is None or not cost_followup(question):
        return False
    with store.connect() as db:
        db.execute('BEGIN')
        return capture_cost_followup(db, sid, before, question) is not None


def plan(question):
    return {'request': question, 'version': VERSION} if requested_topic(question) is not None else None


def evaluate(plan):
    if (not isinstance(plan, dict) or set(plan) not in ({'request', 'version'}, {'request', 'version', 'parent'})
            or type(plan['version']) is not int or plan['version'] not in _ANSWERS):
        raise ValueError('功能說明紀錄與原問不符。')
    if 'parent' in plan:
        if (plan['version'] < 16 or type(plan['parent']) is not int or not 0 < plan['parent'] < 2**63
                or not cost_followup(plan['request'])):
            raise ValueError('功能說明紀錄與原問不符。')
        topic = 'coding_cost'
    else:
        topic = requested_topic(plan['request'], version=plan['version'])
    if topic is None:
        raise ValueError('功能說明紀錄與原問不符。')
    answers = _ANSWERS[plan['version']]
    if plan['request'].strip().startswith(BRIEF_MESSAGE_PREFIX):
        answers = {13: _BRIEF_V13, 14: _BRIEF_V14, 15: _BRIEF_V15, 16: _BRIEF_V16}.get(plan['version'], _BRIEF_ANSWERS)
    output = answers[topic]
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('功能說明紀錄格式不符。')
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or question != expected['plan']['request']:
        raise ValueError('回答與當時的功能說明紀錄不符。')
    return receipt


def validate_origin(db, sid, user_id, plan):
    if 'parent' in plan:
        captured = capture_cost_followup(db, sid, user_id, plan['request'])
        if captured is None or captured['parent'] != plan['parent']:
            raise ValueError(COST_SOURCE_CHANGED)
