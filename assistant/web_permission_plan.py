"""Bind a proposed preparation step to the user's stated permissions and requirements."""
import re

from .acceptance import strict_json
from .goal_guidance_sources import standalone_clauses


SCOPE = 'local_web_permission_plan_v1'
FIELD = 'permission_plan'
METHOD = 'web_permission_plan_v1'
BINDING_ERROR = '許可規劃與本輪原話、操作對象或交件條件不符。'
GUIDANCE = (
    '依使用者原話，從「可先做」選出最符合本輪目標的一項。只回 JSON {"先做":1}，數字為選項編號。'
    '許可對象與交件步驟已由程式核對和輸出，不能改選、補寫或省略。'
)
_SELF = re.compile(
    r'(?P<correction>更正[：:]\s*)?(?P<owner>我(?:自己|本人)?的|本人的)(?P<scope>[^。，,：:]{0,44}?)(?:許可|授權)'
    r'(?:(?P<pending>(?:仍|目前)?(?:待確認|未確認|尚未確認|還沒確認))|'
    r'(?P<denied>已(?:被|遭|正式)?(?:拒絕|駁回))|(?P<revoked>已(?:被|遭|正式)?(?:撤回|取消|收回))|'
    r'(?P<approved>已(?:被|正式)?(?:核准|批准)))')
_STATES = {'pending': '待確認', 'denied': '已拒絕', 'revoked': '已撤回', 'approved': '已核准'}
_PERSON = r'(?!我|你|本人)[\u3400-\u9fff]{2,4}?'
_OPERATION = r'(?:操作|使用|拍照|匯出|用|借用|複製|進入)[^。，,]{2,70}'
_GRANT = re.compile(rf'(?:(?:[^。，,]{{2,18}})已(?:同意|允許|核准)\s*(?P<authorized>{_PERSON})|'
                    rf'(?P<named>{_PERSON})(?:已)?獲准)(?P<operation>{_OPERATION})')
_VIEW = re.compile(r'我(?P<place>在[^。，,]{1,20}?)?(?:只|僅)(?:准|能|可)(?P<operation>查看[^。，,]{0,24}|看|閱覽[^。，,]{0,24}|預覽[^。，,]{0,24})')
_PERMISSION_WORD = re.compile(r'許可|授權|獲准|允許|(?:只|僅)(?:准|能|可)(?:看|查看|閱覽|預覽)')
_OTHER_STATUS = re.compile(r'撤回|取消|收回|失效|拒絕|駁回|否決|沒獲准|未獲准|未確認|待確認')
_PREPARE = re.compile(r'(?:(?:我)?手(?:上|邊)(?:有|只有|已備好)(?P<materials>[^，,]{1,45})[，,]\s*)?'
                      r'(?:我)?(?:也|現在)?(?:能|可|可以)先(?P<step>[^，,。]{2,75})')
_OPERATION_AS_PREPARATION = re.compile(r'^(?:操作|使用|啟動|開啟|進入|借用|匯出|拍照|複製|上傳|寄出|刪除|登入)')
# This grammar also replays v1 receipts. Keep it independent of ordinary chat routing.
_PLAN_REQUEST = re.compile(r'我(?:應)?該|怎[麼樣](?:先|開始|做|處理|安排|準備|規劃)|'
                           r'(?:現在|目前)(?:可以|能|要|先){0,3}(?:做|用|選)哪(?:一)?個')
_DELIVER = r'(?:交(?:給|出|付|件|印|出去)|掛(?:出|上)|公開|發布|發佈|上架|寄出|提交|送(?:出|交|印))'
_REQUIRED = re.compile(
    rf'{_DELIVER}[^，,。]{{0,14}}(?:之前|以前|前)\s*(?:仍)?(?:一定要|必須|需要|要|須)\s*\S{{2}}|'
    rf'(?:要先|(?:需要|必須|須)先?|先完成|等)\s*[^。]{{2,105}}?(?:才(?:能|可)?|後再|再)\s*{_DELIVER}|'
    rf'{_DELIVER}\s*[，,]\s*(?:要先|需要先|必須先|須先)\s*\S{{2}}')
_CONDITIONAL = re.compile(r'如果|假設|除非|只要|要是|不一定|聽說|據說|提案|原以為|尚未獲准|未曾|原本|曾經')
_SEPARATOR = re.compile(r'\s*')


def proposal_plan(question):
    """Capture an explicit, self-contained planning request and its literal sources."""
    from .context import _instruction_text
    if not isinstance(question, str) or len(question) > 1500 or not _PLAN_REQUEST.search(question):
        return None
    choices, gates, facts, subjects = [], [], [], {}
    for _, source, query in standalone_clauses(question):
        if query:
            continue
        plain = _instruction_text(source, mask_unclosed=True)
        authoritative = not _CONDITIONAL.search(plain) and not any(char in source for char in '「」『』`“”')
        if not authoritative:
            if _PERMISSION_WORD.search(plain):
                return None
            continue
        if match := _PREPARE.fullmatch(source):
            if _OPERATION_AS_PREPARATION.search(match['step']):
                return None
            choices.append({'source': source, 'step': match['step'], 'materials': match['materials']})
        if len(source) <= 180 and _REQUIRED.search(plain):
            gates.append(source)
        fragments, pending = [], []
        for _, fragment, _ in standalone_clauses(source, comma_before=_SEPARATOR):
            if personal := _SELF.fullmatch(fragment):
                scope = personal['scope'].strip()
                status = _STATES[personal.lastgroup]
                if scope in subjects and subjects[scope] != status:
                    return None
                subjects[scope] = status
                pending.append({'holder': 'self', 'scope': scope, 'status': status, 'source': fragment})
                fragments.append('你的' + fragment[personal.end('owner'):])
            elif grant := _GRANT.fullmatch(fragment):
                actor = grant['named'] or grant['authorized']
                if _OTHER_STATUS.search(fragment) or re.search(r'與|和|及|這位|所有', actor):
                    return None
                pending.append({'holder': actor, 'scope': grant['operation'], 'status': '已核准', 'source': fragment})
                fragments.append(fragment)
            elif view := _VIEW.fullmatch(fragment):
                scope = (view['place'] or source[:source.rfind(fragment)]).rstrip('，, ')
                pending.append({'holder': 'self', 'scope': scope, 'status': '限查看', 'source': fragment})
                fragments.append('你' + fragment[1:])
            else:
                if _OTHER_STATUS.search(fragment):
                    return None
                fragments.append(fragment)
        if pending:
            facts.append({'source': source, 'records': pending, 'statement': '，'.join(fragments)})
    if (not subjects or not 1 <= len(choices) <= 3 or not 1 <= len(gates) <= 3 or len(facts) > 8
            or not any(record['status'] == '已核准' and record['holder'] != 'self'
                       for row in facts for record in row['records'])):
        return None
    return {'request': question, 'permissions': facts, 'preparation': choices, 'delivery': gates}


def prepare(context):
    from .local_chat_budget import _FRESH_CHAT_FIELDS, _FRESH_COLLECTION_FIELDS, _FRESH_EMPTY_FIELDS, _ASSISTANT_REFERENCE
    from .companion_profile import DEFAULTS

    selection = context.get('engine_selection') or {}
    question = context.get('current_request', '')
    settings = (context.get('companion_profile') or {}).get('settings') or {}
    if (selection.get('precision') != 'Q8_0' or set(context) - _FRESH_CHAT_FIELDS
            or any(context.get(key) for key in _FRESH_EMPTY_FIELDS - {'recent_conversation', 'conversation_tail'})
            or any(not isinstance(value, dict) or any(value.values())
                   for key in _FRESH_COLLECTION_FIELDS if (value := context.get(key)))
            or (context.get('conversation_tail') or {}).get('local_memory')
            or _ASSISTANT_REFERENCE.search(question)
            or re.search(r'只回|只輸出|JSON|CSV|逐字|照錄|延續|引用|引述|\[D[0-9]+:L|'
                         r'(?:你|我)的(?:語氣|稱呼|口吻)|上網|查(?:網站|網頁)|翻成', question, re.I)
            or settings != {**DEFAULTS, 'tone': settings.get('tone')}):
        return None
    history = context.get('recent_conversation', ())
    if history and ('更正' not in question or any(row.get('truncated') is not False for row in history)):
        return None
    return proposal_plan(question)


def messages(plan):
    from .response_delivery import scoped_prompt_data

    data = {'本輪': plan['request'], '可先做': [choice['step'] for choice in plan['preparation']]}
    return [{'role': 'system', 'content': GUIDANCE}, {'role': 'user', 'content': scoped_prompt_data(data)}]


def selected_preparation(plan, raw):
    try:
        answer = strict_json(raw)
    except (TypeError, ValueError, RecursionError):
        return None
    if isinstance(answer, dict) and set(answer) == {'先做'}:
        candidate = answer['先做']
        if type(candidate) is int and 1 <= candidate <= len(plan['preparation']):
            return candidate
    return None


def render_model_answer(plan, raw):
    if not isinstance(plan, dict) or proposal_plan(plan.get('request')) != plan:
        raise ValueError(BINDING_ERROR)
    choices = plan['preparation']
    selected = selected_preparation(plan, raw)
    lines = ['許可：' + '。'.join(row['statement'] for row in plan['permissions']) + '。']
    steps = [('用' + choice['materials'] + '，' if choice['materials'] else '') + choice['step'] for choice in choices]
    if selected is not None or len(choices) == 1:
        lines.append('可先做：' + steps[(selected or 1) - 1] + '。')
    else:
        lines.append('可先做的選項：' + '。'.join(steps) + '。')
    lines.append('交件條件：' + '。'.join(plan['delivery']) + '。')
    return '\n'.join(lines)
