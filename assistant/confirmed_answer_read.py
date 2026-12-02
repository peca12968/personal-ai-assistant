"""Read the latest explicitly confirmed answer for a complete question."""
import json
import re
import sqlite3

from . import answer_feedback, confirmed_field_reference, confirmed_subject_reference, current_chat_field, learning_queue
from . import current_handoff_context, current_handoff_reply, current_line_delivery, named_setting_read, paired_handoff_export, personal_format_delivery
from . import schedule_add, schedule_confirmation, schedule_intent, schedule_lookup, schedule_updates, schedule_versions
from .chat_history import session_id
from .context import context_reset, is_followup


MODE = 'local_web_confirmed_answer'
FIELD = 'confirmed_answer_read'
_QUEUE_POLICY = 'chat_confirmation_v2'
_SCOPE_POLICY = 'chat_confirmation_scope_v3'
_REBOUND_POLICY = 'chat_confirmation_scope_v4'
_REPEAT_POLICY = 'chat_confirmation_repeat_v5'
_LOCAL_SCOPE_POLICY = 'chat_confirmation_local_scope_v6'
_REBOUND_POLICIES = (_REBOUND_POLICY, _REPEAT_POLICY, _LOCAL_SCOPE_POLICY)
_REBOUND_ORDER = 'rebound_order'
_CONFIRMATION_ORDER = 'confirmation'
_PERSONAL_POLICY = 'personal_confirmation_v7'
_PERSONAL_JSON_POLICY = 'personal_confirmation_json_v1'
_PERSONAL_HANDOFF_POLICY = 'personal_confirmation_handoff_v1'
_PERSONAL_PAIR_POLICY = 'personal_named_setting_pair_v1'
_PERSONAL_POLICIES = (_PERSONAL_POLICY, _PERSONAL_JSON_POLICY)
_NAMED_POLICY = 'named_confirmation_v8'
_NAMED_FOLLOWUP = 'named_confirmation_followup_v9'
_NAMED_SELECTION = 'named_confirmation_selection_v10'
_NAMED_CONTEXT = 'named_confirmation_context_v11'
NAMED_SUBJECT_POLICY = 'named_confirmation_subject_v12'
_NAMED_RECALL = 'named_confirmation_context_v13'
_COMPARISON_POLICY = 'named_confirmation_comparison_v1'
_SCOPED_COMPARISON = 'named_confirmation_comparison_v2'
_COMPARISON_OPTIONS = 'named_confirmation_comparison_v3'
_COMPARISON_JSON = 'named_confirmation_comparison_json_v1'
_COMPARISON_REPLY = 'named_confirmation_comparison_reply_v1'
_COMPARISON_RECHECK = 'named_confirmation_comparison_recheck_v1'
_COMPARISON_REPLIES = (_COMPARISON_REPLY, _COMPARISON_RECHECK)
_SELECTABLE_COMPARISONS = (_COMPARISON_OPTIONS, _COMPARISON_JSON)
_SCOPED_COMPARISONS = (_SCOPED_COMPARISON, *_SELECTABLE_COMPARISONS)
COMPARISON_POLICIES = (_COMPARISON_POLICY, *_SCOPED_COMPARISONS, *_COMPARISON_REPLIES)
_COMPARISON_SOURCES = ('本對話更正', '獨立紀錄')
NAMED_CONTEXT_POLICIES = (_NAMED_CONTEXT, _NAMED_RECALL)
_NAMED_POLICIES = (_NAMED_POLICY, _NAMED_FOLLOWUP, _NAMED_SELECTION, NAMED_SUBJECT_POLICY, *NAMED_CONTEXT_POLICIES)
NAMED_PARENT_CHANGED = '上一則的對象或可查欄位已變更，請重新核對欄位。'
NAMED_CHOICES_SHOWN = 8
_SCOPED_POLICIES = (_SCOPE_POLICY, _REBOUND_POLICY, _REPEAT_POLICY, _LOCAL_SCOPE_POLICY, *_PERSONAL_POLICIES)
_PREFIX = r'(?:請)?(?:查|查閱|讀取)已確認的答案[：:][ \t]*'
_REQUEST = re.compile(_PREFIX + r'(.{1,2000})')
_QUOTED_REQUEST = re.compile(_PREFIX + r'(?:「([^「」\x00]{1,2000})」|『([^『』\x00]{1,2000})』)')
_DIALOGUE = r'(?:這段|這個|本)對話(?:裡|內|中)?'
_LOCAL_REQUEST = re.compile(
    rf'(?:請問[，, \t]*)?(?:在)?{_DIALOGUE}[，, \t]*'
    r'(?:「([^「」\r\n\x00]{1,2000})」|『([^『』\r\n\x00]{1,2000})』)[，, \t]*'
    r'(?:之前|先前|已)?確認(?:過)?的答案(?:是什麼|為何)[？?]')
_SPOKEN_QUOTED_DETAIL = (
    r'(?:對|針對)[ \t]*(?:「([^「」\r\n\x00]{1,2000})」|『([^『』\r\n\x00]{1,2000})』)'
    r'[，, \t]*(?:這(?:道|個|一)題[，, \t]*)?(?:之前|先前|最後|已)?(?:正式)?'
    r'(?:確認(?:過)?|定案|核定)的(?:答案|答覆|原話)(?:是什麼|為何)[？?]'
)
_SPOKEN_QUOTED_REQUEST = re.compile(r'(?:請問[，, \t]*)?我' + _SPOKEN_QUOTED_DETAIL)
_SPOKEN_LOCAL_REQUEST = re.compile(
    rf'(?:請問[，, \t]*)?(?:(?:在)?{_DIALOGUE}[，, \t]*我|我在{_DIALOGUE}[ \t]*)' + _SPOKEN_QUOTED_DETAIL
)
_RELATIVE_QUESTION = re.compile(r'目前|現在|最新|即時|今天|明天|昨天|今日|明日|昨日|剛才|上次|上[一個]?[輪批則]|'
                                r'[本今上下][週周年月]|這(?:一)?[次輪批件筆]|那(?:一)?[次輪批件筆]|本[次輪批]|'
                                r'\b(?:today|now|latest|current)\b', re.I)
_PERSONAL_READING = r'(?:請)?(?:逐字|完整)(?:寫出|列出|讀出|照錄)我(?:已|原來|先前)確認的'
_PERSONAL_WORDING = r'(?:請)?(?:只|僅)(?:逐字)?(?:寫出|寫|讀出|照錄)我(?:已|原來|先前)確認的(?:那一句|原句|措辭)[。！!]?'
_APPROVED = r'我(?:已經|早已|已|先前|之前|原先)(?:正式)?(?:確認|確定|定案|核定|定下)的'
_ORIGINAL = r'(?:原話|原句|原文|措辭)'
_ONLY_ORIGINAL = (r'(?:請)?(?:只|僅)(?:逐字)?(?:回覆|回|寫出|寫|貼出|貼|列出|照錄)'
                  rf'(?:那(?:一)?句|那個|這(?:一)?句)?{_ORIGINAL}[。．.!！]?')
_LITERAL_READ = r'(?:請)?(?:逐字|照原文|照原句|原封不動)(?:寫出|貼出|列出|讀出|照錄)'
_TRAINING_FIELD = (r'(?:(?:(?:個人|自己的|我的)?(?:AI[ ]?)?(?:助理|模型))的?訓練方案'
                   r'|(?:模型)?底座(?:和|與|及|、)訓練環境(?:的?(?:安排|方案|設定))?)')
_TRAINING_INTRO = (r'(?:(?:我要|我準備|我打算)(?:開始)?(?:微調|訓練)'
                   r'(?:自己的|我的)(?:AI[ ]?)?(?:助理|模型)[。．.!！][ \t]*)?')
_LEARNING_TIMING = r'本機(?:模型)?(?:持續)?學習的?(?:時機|開始條件)'
_TONE_FIELD = r'(?:(?:回覆|說話|回答)風格|(?:回覆|說話)?語氣)'
_TONE_DEFAULT = r'(?:平常|平時|日常|預設)的?'
_TONE_CONDITION = (r'(?:平常|平時|日常)(?:沒有|沒|未)(?:特別|另外|另行)'
                   r'(?:交代|指定|要求)(?:回覆|說話)?語氣(?:時)?[，,][ \t]*')


def _approved_original(field):
    return (rf'(?:{_LITERAL_READ}{_APPROVED}{field}(?:的?{_ORIGINAL})?'
            rf'(?:[，,。；;][ \t]*{_ONLY_ORIGINAL}|[。．.!！]?)'
            rf'|(?:請問[，,]?)?{_APPROVED}{field}的?{_ORIGINAL}(?:是什麼|是哪一?句)[？?]'
            rf'(?:[ \t]*{_ONLY_ORIGINAL})?)')


_CONFIRMED_PAST = r'我(?:當初|原先|先前|以前|之前)(?:一併|曾|已)?(?:正式)?(?:確認|定案|核定|確定)的'
_READ_PAST_WORDING = rf'{_CONFIRMED_PAST}(?:那一句|(?:完整)?{_ORIGINAL})[。．.!！]?'
_HANDOFF_RECALL = (
    r'(?:要|想|準備)(?:替|幫)我(?:寫|做|整理)(?:一張|一份)?交接(?:卡|文件|紀錄)[。．.!！][ \t]*'
    r'(?:起始權重|模型權重|底模|底座)的?來源(?:以及|和|與|及)(?:實際)?(?:訓練|微調)(?:所在何處|地點|位置)[，,][ \t]*'
    r'(?:請)?(?:直接)?(?:貼出|貼|照錄|寫出)' + _READ_PAST_WORDING
)
_REINSTALL_RECALL = (
    r'(?:假如|如果|若)(?:系統|電腦|Windows)重裝[，,][ \t]*我(?:想|要)(?:重做|重建|還原)自己的(?:版本|助理|模型)[。．.!！][ \t]*'
    r'(?:當初|原先)?(?:底模|底座)(?:要)?從哪裡來(?:[、，,](?:以及|和|與)?|以及|和|與)'
    r'(?:在哪台(?:設備|電腦)|在哪裡)(?:進行)?(?:微調|訓練)[？?][ \t]*'
    r'(?:回覆只要|(?:請)?只(?:回覆|回|貼出|照錄))' + _READ_PAST_WORDING
)
_RESUME_TONE_RECALL = (
    r'(?:準備|回到)下(?:一)?次(?:普通對話|平常聊天|日常對話)[，,][ \t]*沒有(?:當次|這(?:一)?輪)的?語氣例外[。．.!！][ \t]*'
    r'(?:請)?把' + _CONFIRMED_PAST + rf'(?:說話偏好|{_TONE_FIELD})(?:逐字寫完整|完整寫出|完整照錄|逐字照錄)[。．.!！]?'
)
_OWN_MODEL_REBUILD = (
    r'(?:我)?(?:準備|打算|想|要)(?:依|照|按|沿用)(?:舊決定|(?:原先|先前|之前)的?(?:決定|定案)|原定方案)'
    r'(?:再)?(?:重建|重做|還原)(?:我的|自己的)[ ]?(?:(?:AI[ ]?)?(?:模型|助理|版本)|AI)[。．.!！][ \t]*'
)
_BASE_ORIGIN_QUESTION = r'(?:當初|原先)?(?:底座|底模|基礎模型)(?:應|要)?從哪(?:一)?(?:種|類|套)(?:公開|開放)?權重(?:起步|開始)'
_TRAINING_SITE_QUESTION = (
    r'(?:當初|原先)?(?:要|該|應)?(?:在哪裡|在哪(?:一)?台(?:設備|電腦|機器))(?:進行)?'
    r'(?:練成(?:我的|自己的)版本|(?:微調|訓練)(?:成(?:我的|自己的)版本)?)'
)
_RECALL_JOIN = r'(?:[、，,][ \t]*(?:以及|並且|和|與)?|以及|和|與|及)[ \t]*'
_RECALL_COPY = r'(?:請)?(?:只|僅)(?:逐字)?(?:還原|回覆|回|貼出|寫出|列出|交出|照錄)'
_PRIOR_WORDING = (
    rf'(?:{_CONFIRMED_PAST}|(?:當初|原先|先前|以前|之前)我(?:曾|已)?(?:正式)?(?:確認|定案|核定|確定)的)'
    rf'(?:那(?:一)?句|完整(?:的)?(?:那)?一句|(?:完整)?{_ORIGINAL})[。．.!！]?'
)
_REBUILD_RECALL = (
    rf'{_OWN_MODEL_REBUILD}(?:{_BASE_ORIGIN_QUESTION}{_RECALL_JOIN}{_TRAINING_SITE_QUESTION}'
    rf'|{_TRAINING_SITE_QUESTION}{_RECALL_JOIN}{_BASE_ORIGIN_QUESTION})[？?][ \t]*{_RECALL_COPY}{_PRIOR_WORDING}'
)
_OWN_ASSISTANT = r'(?:(?:個人|私人|本機)[ ]?)?(?:AI[ ]?)?助理'
_PLAN_REBUILD = (
    rf'(?:換(?:一)?台電腦後[，,][ \t]*我(?:想|要)沿用(?:原本|原先)(?:打造|建立){_OWN_ASSISTANT}的做法'
    rf'|(?:我的|自己的)[ ]?{_OWN_ASSISTANT}(?:得|要|需要)(?:從頭|重新)(?:建立|打造|建置))'
    r'[。，,．.!！][ \t]*(?:原(?:先|本|定)?(?:方案|計畫)對)?'
)
_PLAN_BASE = r'(?:起始權重|(?:底模|底座)來源)'
_PLAN_FIT = r'(?:(?:微調|訓練)(?:環境|地點|位置))'
_PLAN_RECALL = (
    rf'{_PLAN_REBUILD}(?:{_PLAN_BASE}{_RECALL_JOIN}{_PLAN_FIT}|{_PLAN_FIT}{_RECALL_JOIN}{_PLAN_BASE})'
    rf'(?:該分別準備什麼|(?:各|分別)(?:該|要)?(?:怎麼|如何)安排)[？?][ \t]*{_RECALL_COPY}'
    r'(?:那(?:一)?句方案|原(?:方案|計畫)的(?:那(?:一)?句|完整(?:的)?一句|原句))[。．.!！]?'
)
_DEFAULT_TONE_RECALL = (
    r'(?:這次|本輪|這一輪)(?:先)?(?:不要|不用|不必|無須)(?:另行|另外|另|再)(?:訂|定|設定|指定)'
    r'(?:口吻|語氣|回覆風格)[。．.!！][ \t]*' + _RECALL_COPY +
    r'我(?:先前|之前|原先|以前)?(?:已)?(?:定下來|定案|確認|核定)[，、,][ \t]*'
    r'每次(?:新(?:的)?對話|新(?:的)?聊天)(?:平常|平時|預設)(?:要|會|應)?(?:採用|使用)的'
    r'(?:那(?:一)?句)?(?:語氣偏好|說話偏好|回覆風格|回答風格)[。．.!！]?'
)

_PRIOR_TONE = (
    r'我(?:當初|當時|原先|以前|之前|先前)(?:曾|已)?(?:確認(?:過)?|核准|核定|定下(?:來)?|選定)的'
    r'(?:平日|平常|平時|日常|長期|預設)的?'
    rf'(?:{_TONE_FIELD}|(?:講話|談話|說話|回話|回答|回覆|聊天)(?:方式|風格|口吻|措辭)|口吻)'
)
_SPOKEN_TONE_RECALL = (
    rf'(?:請)?把{_PRIOR_TONE}(?:照原樣|照原文|逐字|原封不動)'
    r'(?:照錄|抄|寫|貼|讀)(?:出來|出|成?一[行句])?[。．.!！]?'
    rf'|(?:請問[，,]?)?{_PRIOR_TONE}(?:是什麼|是哪一?句)[？?][ \t]*{_ONLY_ORIGINAL}'
)

_PERSONAL_REQUESTS = {
    'timing': re.compile(
        _approved_original(_LEARNING_TIMING)
        + rf'|(?:請問[，,]?)?{_APPROVED}{_LEARNING_TIMING}(?:是什麼|為何|是何時|是什麼時候)[？?]'),
    'training': re.compile(
        _PERSONAL_READING + r'(?:助理|個人模型)的?訓練方案(?:原句|原文)?[。！!]?' r'|'
        r'(?:(?:這個|我的|個人)?(?:AI ?)?助理(?:要)?(?:延續|沿用)原定訓練方案[。；])?'
        r'底座(?:和|與)訓練環境(?:要)?(?:怎麼|如何)安排[？?]' + _PERSONAL_WORDING
        + '|' + _TRAINING_INTRO + _approved_original(_TRAINING_FIELD)
        + '|' + _HANDOFF_RECALL + '|' + _REINSTALL_RECALL + '|' + _REBUILD_RECALL + '|' + _PLAN_RECALL),
    'tone': re.compile(
        _PERSONAL_READING + r'(?:平常|平時|預設)的?(?:回覆|說話)風格(?:原句|原文)?[。！!]?' r'|'
        r'(?:平常|平時)(?:沒有|未)另外指定語氣時[，,]我希望這位 ?AI ?夥伴'
        r'(?:用什麼方式回話|用什麼語氣回答)[？?]' + _PERSONAL_WORDING
        + '|' + _approved_original(_TONE_DEFAULT + _TONE_FIELD)
        + '|' + _TONE_CONDITION + _approved_original(f'(?:{_TONE_DEFAULT})?{_TONE_FIELD}')
        + '|' + _RESUME_TONE_RECALL + '|' + _DEFAULT_TONE_RECALL + '|' + _SPOKEN_TONE_RECALL),
}

_PERSONAL_JSON = re.compile(
    r'([^\r\n]{1,500}[。．！？.!?])[ \t]*(?:請)?只輸出[ \t]*JSON[，,][ \t]*'
    r'鍵名為[ \t]*([A-Za-z_][A-Za-z0-9_]{0,31})。'
    r'[ \t]*無法確認時填[ \t]*null[。．.]?'
)
_HANDOFF_FIELD = r'([A-Za-z_][A-Za-z0-9_]{0,31})[ \t]*(?:為|填)已確認的(日常語氣|訓練方案)'
_PERSONAL_HANDOFF = re.compile(
    rf'(?:交付|匯出)我的(?:個人)?助理設定(?:交接)?[ \t]*JSON。[ \t\r\n]*鍵名[ \t]*{_HANDOFF_FIELD}'
    rf'[，,、][ \t]*{_HANDOFF_FIELD}。[ \t\r\n]*無法確認的欄位填[ \t]*null[。．.]?'
)
_QUOTED_HANDOFF = re.compile(
    r'(?:請)?(?:交接|匯出)我的(?:個人)?助理設定[，,][ \t]*(?:請)?只(?:交|回|輸出)'
    r'(?:一行|單行)[ \t]*JSON。[ \t\r\n]*(?P<fields>[^。\r\n]{1,240})。'
    r'[ \t\r\n]*(?:(?:缺資料|無法確認的欄位)填[ \t]*null|(?P<ask>缺資料只問缺少的欄位))[。．.]?'
)
_QUOTED_HANDOFF_KEY = r'「([\u3400-\u9fffA-Za-z_][\u3400-\u9fffA-Za-z0-9_]{0,31})」'
_QUOTED_HANDOFF_TOPICS = {
    '日常語氣': 'tone', '回覆語氣': 'tone', '平常的回覆風格': 'tone',
    '訓練方案': 'training', '底座與訓練方式': 'training', '底座來源與本機訓練做法': 'training',
    '本機學習時機': 'timing', '本機學習開始條件': 'timing',
}
_QUOTED_HANDOFF_TOPIC = '(' + '|'.join(_QUOTED_HANDOFF_TOPICS) + ')'
_QUOTED_HANDOFF_FIELD = re.compile(
    rf'{_QUOTED_HANDOFF_KEY}[ \t]*(?:填|為){_APPROVED}{_QUOTED_HANDOFF_TOPIC}'
    rf'|填{_QUOTED_HANDOFF_KEY}[ \t]*為{_APPROVED}{_QUOTED_HANDOFF_TOPIC}'
)
_PLAIN_TONE = r'(?:(?:平常|平時|日常|預設)的?)?(?:回覆方式|說話方式|' + _TONE_FIELD + ')'
_PLAIN_TRAINING = r'(?:(?:本機|原定)的?)?(?:訓練|微調)(?:方案|安排|設定)'
_PLAIN_TOPICS = {'tone': _PLAIN_TONE, 'training': _PLAIN_TRAINING, 'timing': _LEARNING_TIMING}
_PLAIN_SETTING = '(?:' + '|'.join(_PLAIN_TOPICS.values()) + ')'
_PLAIN_SETTINGS = re.compile(
    rf'(?:(?:請問[，,]?)|(?P<list>(?:請)?(?:分別列出|列出|讀回|讀出)))?[ \t]*'
    rf'{_APPROVED}(?P<first>{_PLAIN_SETTING})[ \t]*(?:以及|和|與|跟|及|、)[ \t]*(?P<second>{_PLAIN_SETTING})'
    r'(?P<question>(?:各|分別)?(?:是什麼|為何))?[。．！？.!?]?',
)
_PAIR_KEY = r'[A-Za-z_][A-Za-z0-9_]{0,31}'
_PERSONAL_PAIR = re.compile(
    rf'(?:請)?(?:分別列出|比較)我(?:和|與)(?P<owner>{named_setting_read._NAME})已確認的助理'
    rf'(?P<field>{named_setting_read._FIELDS})。[ \t]*(?:請)?只輸出[ \t]*JSON[，,][ \t]*'
    rf'鍵名依序為[ \t]*(?P<own>{_PAIR_KEY})[、，,][ \t]*(?P<peer>{_PAIR_KEY})[，,][ \t]*缺資料填[ \t]*null[。.]?'
)
_HANDOFF_TOPICS = {'日常語氣': 'tone', '訓練方案': 'training', '本機學習時機': 'timing'}
_TOPIC_LABELS = {topic: label for label, topic in _HANDOFF_TOPICS.items()}
_PERSONAL_MESSAGES = {
    'missing': '找不到這項設定的確認原句。若有保存過，請用原問題查閱。',
    'ambiguous': '這項設定有多筆確認紀錄。請到「本機模型學習」核對要查的問題與版本。',
}

# The saved questions identify independent defaults. Conversation feedback and one-off preferences
# stay in their original scope, even when they mention the same topic.
_PERSONAL_PROMPTS = {
    'timing': re.compile(r'你希望本機(?:模型)?(?:持續)?學習(?:平常)?(?:何時|什麼時候)(?:進行|開始|執行)'),
    'training': re.compile(r'你希望(?:自己的|你的|個人)模型從哪裡開始訓練'),
    'tone': re.compile(r'你希望這位 ?AI ?夥伴(?:平常|平時)採用哪種(?:說話|回覆)風格'),
}
# Saved questions name both parts explicitly. Comparing whole labels prevents a similarly
# named item or a condition attached to an original question from becoming an alias.
_NAME = r'「([^「」\r\n\x00]{1,60})」'
_NAMED_QUERY = re.compile(r'(?:請問[，,]?)?' + _NAME + '已確認的' + _NAME + r'(?:是什麼|為何|怎麼寫)[？?]')
_NAMED_READ = re.compile(r'(?:請)?(?:查閱|查|讀取)' + _NAME + '已確認的' + _NAME + r'[。！!]?')
_NAMED_FIELDS = re.compile(r'(?:請問[，,]?)?' + _NAME + r'有哪些已確認的(?:資料|欄位)[？?]')
_NAMED_COMPARISON = re.compile(
    r'(?:請問[，,]?)?' + _NAME + '(?:和|與)' + _NAME
    + '(?:目前|現在)的' + _NAME + r'各是(?:多少|什麼)[？?]'
    + r'(?P<json>[ \t]*(?:請)?(?:輸出|整理成)[ \t]*JSON[ \t]*[，,]?[ \t]*(?:並|逐筆)附來源[。.]?)?'
)
_COMPARISON_CHOICE = re.compile(
    r'比較[ \t]+#([1-9][0-9]{0,18})[，,][ \t]*採用' + _NAME + r'的(本對話更正|獨立紀錄)[。.]?'
)
_COMPARISON_RECHECK_REQUEST = re.compile(r'(?:重新核對|重查)比較[ \t]+#([1-9][0-9]{0,18})[。.]?')
_NAMED_PROMPT = re.compile(_NAME + r'(?:的|已確認的)' + _NAME + r'(?:是什麼|為何|怎麼寫)')
_STATEMENTS = {
    'missing': '找不到這個完整問題的確認答案。',
    'withdrawn': '這個問題的確認答案已撤回。',
    'source_changed': '原更正已變更，請重新核對確認紀錄。',
    'ambiguous': '多段對話都保存了這個問題的確認紀錄。請切換到要查閱的對話，再送出相同查詢。',
}


def conversation_question(request):
    if match := _LOCAL_REQUEST.fullmatch(request) or _SPOKEN_LOCAL_REQUEST.fullmatch(request):
        question = (match[1] or match[2]).strip()
        if question and not is_followup(question):
            return question
    return None


def lookup_question(request):
    if local_question := conversation_question(request):
        return local_question
    if match := _QUOTED_REQUEST.fullmatch(request) or _SPOKEN_QUOTED_REQUEST.fullmatch(request):
        question = (match[1] or match[2]).strip()
        return question if question and not is_followup(question) else None
    if match := _REQUEST.fullmatch(request):
        question = match[1].strip()
        if answer_feedback.question_variant_key(question) and not is_followup(question):
            return question
    return None


def personal_question(request):
    if delivery := _PERSONAL_JSON.fullmatch(request):
        request = delivery[1]
    return next((subject for subject, pattern in _PERSONAL_REQUESTS.items() if pattern.fullmatch(request)), None)


def _json_handoff(request):
    if match := _PERSONAL_HANDOFF.fullmatch(request):
        first_key, first_topic, second_key, second_topic = match.groups()
        if first_key != second_key and first_topic != second_topic:
            return ((first_key, _HANDOFF_TOPICS[first_topic]), (second_key, _HANDOFF_TOPICS[second_topic]))
    if match := _QUOTED_HANDOFF.fullmatch(request):
        declarations = re.split(r'[，,、][ \t]*(?:並[ \t]*)?', match['fields'])
        if len(declarations) > len(_TOPIC_LABELS):
            return None
        fields = []
        for declaration in declarations:
            if not (field := _QUOTED_HANDOFF_FIELD.fullmatch(declaration)):
                return None
            key, topic = (field[1], field[2]) if field[1] is not None else (field[3], field[4])
            fields.append((key, _QUOTED_HANDOFF_TOPICS[topic]))
        if len({key for key, _ in fields}) == len({topic for _, topic in fields}) == len(fields):
            return tuple(fields)
    return None


def asks_handoff_missing(request):
    match = _QUOTED_HANDOFF.fullmatch(request) if isinstance(request, str) else None
    return bool(match and match['ask'])


def personal_handoff(request):
    if fields := _json_handoff(request):
        return fields
    if match := _PLAIN_SETTINGS.fullmatch(request):
        if not (match['list'] or match['question']):
            return None
        first, second = (next(topic for topic, pattern in _PLAIN_TOPICS.items() if re.fullmatch(pattern, label))
                         for label in match.group('first', 'second'))
        if first != second:
            return ((_TOPIC_LABELS[first], first), (_TOPIC_LABELS[second], second))
    return None


def _personal_pair(request):
    match = _PERSONAL_PAIR.fullmatch(request)
    if match and match['own'] != match['peer']:
        return match
    return None


def _paired_named_request(pair):
    return f'逐字查閱{pair["owner"]}的助理{pair["field"]}。'


def personal_json_notice(plan):
    if plan.get('policy') == _PERSONAL_JSON_POLICY:
        state = plan['state']
        return _PERSONAL_MESSAGES.get(state) or _STATEMENTS.get(state)
    if plan.get('policy') in (_PERSONAL_HANDOFF_POLICY, personal_format_delivery.HANDOFF_REPLY_POLICY):
        fills = {fill['key']: fill for fill in plan.get('fills', ())}
        details = []
        for item in plan['items']:
            if fill := fills.get(item['key']):
                detail = f'本次補答 · 使用者訊息 #{fill["id"]}'
            elif item['state'] == 'found':
                record = item['record']
                detail = f'確認紀錄 {record["id"][:8]} · 版本 {record["revision"]}'
            else:
                detail = _PERSONAL_MESSAGES.get(item['state']) or _STATEMENTS[item['state']]
            details.append(f'{item["key"]} · {detail}')
        return '\n'.join(details)
    if plan.get('policy') == _PERSONAL_PAIR_POLICY:
        pair = _personal_pair(plan['request'])
        item = plan['own']
        record = item['record']
        own = (f'個人確認紀錄 {record["id"][:8]} · 版本 {record["revision"]}'
               if item['state'] == 'found' else _PERSONAL_MESSAGES.get(item['state']) or _STATEMENTS[item['state']])
        owner, _, state, _ = named_setting_read.confirmed_value(plan['named'])
        if state == 'found':
            peer = f'{owner} · 本對話訊息 #{plan["named"]["sources"][-1]["id"]}'
        else:
            peer = {'ambiguous': '本對話有不同確認值', 'missing': '本對話沒有有效設定',
                    'overflow': '本對話的相關訊息超過可核對範圍'}[state]
        return f'{pair["own"]} · {own}\n{pair["peer"]} · {peer}'
    return None


def named_question(request):
    match = _NAMED_QUERY.fullmatch(request) or _NAMED_READ.fullmatch(request)
    if match:
        subject, field = (value.strip() for value in match.groups())
        return (subject, field) if subject and field else None
    match = _NAMED_FIELDS.fullmatch(request)
    return (match[1].strip(), None) if match and match[1].strip() else None


def comparison_question(request):
    if match := _NAMED_COMPARISON.fullmatch(request):
        first, second, field = (label.strip() for label in match.group(1, 2, 3))
        if first and second and field and first != second:
            return first, second, field
    return None


def _comparison_requests_json(request):
    match = _NAMED_COMPARISON.fullmatch(request)
    return match is not None and match['json'] is not None


def personal_settings_read(request):
    return bool(personal_question(request) or personal_handoff(request) or _personal_pair(request))


def independent_lookup(request):
    return bool(personal_settings_read(request) or personal_format_delivery.parse(request)
                or named_question(request) or comparison_question(request)
                or _comparison_operation(request)
                or confirmed_subject_reference.matches(request) or confirmed_field_reference.matches(request)
                or current_chat_field.named_revision(request)
                or paired_handoff_export.source(request)
                or current_chat_field.matches(request))


def _comparison_operation(request):
    if match := _COMPARISON_RECHECK_REQUEST.fullmatch(request):
        mid = int(match[1])
        return (mid, None, None) if mid < 2**63 else None
    if match := _COMPARISON_CHOICE.fullmatch(request):
        mid = int(match[1])
        subject = match[2].strip()
        if mid < 2**63 and subject:
            return mid, subject, match[3]
    return None


def selected_field(request, choices):
    matches = [field for field in choices if request in (
        field, f'「{field}」', f'查{field}', f'查「{field}」', f'查詢{field}', f'查詢「{field}」',
    )]
    return matches[0] if len(matches) == 1 else None


def _selection_number(request):
    match = re.fullmatch(r'(?:請)?選(?:擇)?第[ \t]*([1-8])[ \t]*筆[。！!]?', request)
    return int(match[1]) if match else None


def _offered_records(db, plan):
    refs = {(entry['id'], entry['revision']) for entry in plan['candidates']}
    records = []
    for row in _latest_records(db, plan['through']):
        if (row['id'], row['revision']) in refs and row['status'] == 'confirmed':
            records.append(learning_queue.decode(row))
            if len(records) == NAMED_CHOICES_SHOWN:
                break
    return records


def named_reply(db, plan, request):
    if plan['policy'] in (schedule_lookup.POLICY, schedule_intent.POLICY):
        return schedule_lookup.choose(plan, request)
    if plan['state'] in ('choose_field', 'choose_subject'):
        return selected_field(request, plan['choices'][:NAMED_CHOICES_SHOWN])
    number = _selection_number(request)
    records = _offered_records(db, plan) if number is not None else []
    return records[number - 1] if number is not None and number <= len(records) else None


def named_options(db, parent):
    if parent is None:
        return None
    mid, plan = parent
    if plan['policy'] in (schedule_lookup.POLICY, schedule_intent.POLICY):
        return {'id': str(mid), 'kind': 'schedule'}
    if plan['state'] == 'choose_field':
        return {'id': str(mid), 'choices': plan['choices'][:NAMED_CHOICES_SHOWN]}
    if plan['state'] == 'choose_subject':
        return {'id': str(mid), 'choices': plan['choices'], 'kind': 'subject'}
    records = _offered_records(db, plan)
    if records:
        through = _tip(db)
        offered = []
        for record in records:
            current = _current_named_record(db, record['id'], through)
            state = _selection_state(record, current)
            text = record['answer'] if state == 'found' else _STATEMENTS[state]
            offered.append({'question': record['prompt'], 'revision': record['revision'], 'state': state,
                            'preview': text[:160] + ('…' if len(text) > 160 else '')})
        return {'id': str(mid), 'records': offered}
    return None


def named_parent(db, sid, before=2**63 - 1):
    from .local_answer_receipts import checked_row, load_context

    row = db.execute('''SELECT m.id,c.payload FROM messages m
        LEFT JOIN answer_contexts c ON c.message_id=m.id AND m.role='assistant'
        LEFT JOIN answer_runs r ON r.answer_message_id=m.id AND r.session_id=m.session_id AND r.status='succeeded'
        WHERE m.id=(SELECT id FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1)
        AND r.id IS NOT NULL''', (sid, before)).fetchone()
    if row is None or row[1] is None:
        return None
    context = load_context(row[1])
    if not isinstance(context, dict) or context.get('response_mode') != MODE:
        return None
    receipt = context.get(FIELD)
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    if not isinstance(plan, dict):
        return None
    if plan.get('policy') in (schedule_lookup.POLICY, schedule_intent.POLICY):
        available = plan.get('state') == 'choose_schedule'
    else:
        available = (plan.get('policy') in (*_NAMED_POLICIES, *confirmed_field_reference.START_POLICIES)
                     and plan.get('state') in ('choose_field', 'choose_subject', 'ambiguous'))
    if not available:
        return None
    checked_row(db, row[0], context, MODE, FIELD, validate, validate_origin=validate_origin)
    return row[0], plan


def accepts(engine, request, *, store=None, sid=None, before=2**63 - 1):
    from .engine import IIS_CHAT_INTERFACE
    from scripts.learning.runtime import web_lookup_allowed

    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE
            and bool(lookup_question(request) or independent_lookup(request) or schedule_updates.matches(request)
                     or schedule_confirmation.parse(request) or schedule_versions.parse(request)
                     or schedule_lookup.accepts(store, sid, request, before)
                     or schedule_intent.accepts(store, sid, request, before) or schedule_add.parse(request)
                     or current_chat_field.accepts_followup(store, sid, request, before)
                     or current_chat_field.accepts_structured(store, sid, request, before)
                     or current_line_delivery.accepts(store, sid, request, before))
            and web_lookup_allowed())


def repeat_question(request):
    return (answer_feedback.question_variant_key(request) is not None and not lookup_question(request)
            and not context_reset(request) and not is_followup(request) and not _RELATIVE_QUESTION.search(request))


def repeating(plan):
    return isinstance(plan, dict) and plan.get('policy') == _REPEAT_POLICY


def matching_repeat(store, engine, sid, request, *, before=2**63 - 1):
    from .engine import IIS_CHAT_INTERFACE
    from scripts.learning.runtime import web_lookup_allowed

    if getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed():
        return find_repeat(store, sid, request, before=before)
    return None


def find_repeat(store, sid, request, *, before=2**63 - 1):
    if current_chat_field.followup_field(request) is not None or not repeat_question(request):
        return None
    with store.connect() as db:
        db.execute('BEGIN')
        latest = db.execute('''SELECT content FROM messages WHERE session_id=? AND role='user' AND id<?
                              ORDER BY id DESC LIMIT 1''', (sid, before)).fetchone()
        variant = answer_feedback.question_variant_key(request)
        if latest is None or not answer_feedback.matches_question(request, variant, latest[0]):
            return None
        return capture(store, db, sid, request, repeat=True, before=before)


def _repeat_anchor(db, sid, request, record, before):
    if not record or not _chat_confirmation(record):
        return None
    message_id = record['source']['message_id']
    rows = db.execute('''SELECT u.id,u.content FROM answer_runs r JOIN messages u ON u.id=r.user_message_id
        WHERE r.session_id=? AND u.session_id=r.session_id AND u.role='user'
        AND r.status='succeeded' AND r.answer_message_id=? AND u.id<r.answer_message_id AND r.answer_message_id<?
        LIMIT 2''', (sid, message_id, before)).fetchall()
    if len(rows) != 1:
        return None
    user_id, question = rows[0]
    variant = answer_feedback.question_variant_key(request)
    if not answer_feedback.matches_question(request, variant, question):
        return None
    intervening = db.execute('''SELECT content FROM messages WHERE session_id=? AND role='user' AND id>? AND id<?''',
                             (sid, user_id, before))
    if any(not answer_feedback.matches_question(request, variant, row[0]) for row in intervening):
        return None
    return user_id


def _tip(db):
    return db.execute('SELECT COALESCE(MAX(rowid), 0) FROM learning_examples').fetchone()[0]


def _chat_confirmation(record):
    source = record['source']
    return source is not None and record['answer'] == source['correction']


def _latest_records(db, through):
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    return cursor.execute('''SELECT q.*, q.rowid AS saved_at, prior.rowid AS previous_at FROM learning_examples q JOIN
        (SELECT id,MAX(revision) AS revision FROM learning_examples WHERE rowid<=? GROUP BY id) last
        ON last.id=q.id AND last.revision=q.revision LEFT JOIN learning_examples prior
        ON prior.id=q.id AND prior.revision=q.revision-1 ORDER BY q.rowid DESC''', (through,))


def _matching_records(db, question, through, *, include_rebound=False, personal=None):
    variant = answer_feedback.question_variant_key(question) if personal is None else None
    for row in _latest_records(db, through):
        if personal is not None:
            if row['source_json'] == 'null' and _PERSONAL_PROMPTS[personal].fullmatch(
                    answer_feedback.question_variant_key(row['prompt']) or ''):
                yield learning_queue.decode(row)
        elif answer_feedback.matches_question(question, variant, row['prompt']):
            yield learning_queue.decode(row)
    if include_rebound and personal is None:
        yield from answer_feedback.rebound_confirmations(db, question, variant, through=through)


def _confirmation_order(record):
    # Rank a linked withdrawal by the confirmation it modified.
    if record['status'] == 'withdrawn' and _chat_confirmation(record):
        return record['previous_at'] or 0
    return record['saved_at']


def _saved_order(plan):
    if plan.get(_REBOUND_ORDER) == _CONFIRMATION_ORDER:
        return _confirmation_order
    # Earlier receipts ranked a moved correction by the date of the move.
    return lambda record: record['rebound_at'] if 'rebound_at' in record else _confirmation_order(record)


def _observed_scopes(db, records):
    ids = {record['id']: record['source']['message_id'] for record in records if record['source'] is not None}
    if not ids:
        return {}
    positions = ','.join('?' for _ in ids)
    rows = db.execute(f'''SELECT m.id,m.session_id,h.session_id IS NULL FROM messages m
        LEFT JOIN chat_history_state h ON h.session_id=m.session_id
        WHERE m.role='assistant' AND m.id IN ({positions})''', tuple(ids.values()))
    by_message = {mid: [sid, bool(active)] for mid, sid, active in rows}
    return {rid: by_message.get(mid) for rid, mid in ids.items()}


def _scoped_record(records, scopes, sid, *, local_only=False, order=_confirmation_order):
    active = [(record, source[0]) for record in records
              if (source := scopes.get(record['id'])) is not None and source[1]]
    local = [record for record, origin in active if origin == sid]
    if local:
        return max(local, key=order), 'here'
    if local_only:
        return None, 'missing'
    independent = [record for record in records if record['source'] is None]
    if independent:
        return max(independent, key=order), 'independent'
    if not active:
        return None, 'missing'
    if len({origin for _, origin in active}) > 1:
        return None, 'ambiguous'
    return max((record for record, _ in active), key=order), 'other'


def _reference(record):
    return {key: record[key] for key in ('id', 'revision', 'fingerprint')} if record else None


def _personal_record(records):
    if len(records) == 1:
        return records[0], 'independent'
    return None, 'ambiguous' if records else 'missing'


def _personal_item(key, topic, records):
    record, state = _personal_record(records)
    answer = None
    if record is not None:
        state = 'withdrawn' if record['status'] == 'withdrawn' else 'found'
        if state == 'found':
            answer = record['answer']
    return {'key': key, 'topic': topic, 'state': state, 'record': _reference(record), 'answer': answer}


def _capture_personal_handoff(db, request, fields, through):
    items = [_personal_item(key, topic, list(_matching_records(db, None, through, personal=topic)))
             for key, topic in fields]
    return {'policy': _PERSONAL_HANDOFF_POLICY, 'request': request, 'through': through, 'items': items}


def pending_handoff_item(plan):
    if asks_handoff_missing(plan.get('opening', plan['request'])):
        supplied = {fill['key'] for fill in plan.get('fills', ())}
        return next((item for item in plan['items'] if item['state'] != 'found' and item['key'] not in supplied), None)
    return None


def capture_handoff_reply(db, pending, request, user_id, through, answer):
    opening = pending.get('opening', pending['request'])
    current = _capture_personal_handoff(db, opening, personal_handoff(opening), through)
    key = pending_handoff_item(pending)['key']
    fills = [*pending.get('fills', ()), {'key': key, 'id': user_id, 'value': answer}]
    plan = {**current, 'policy': personal_format_delivery.HANDOFF_REPLY_POLICY, 'request': request,
            'opening': opening, 'fills': fills}
    plan['state'] = 'pending' if pending_handoff_item(plan) else 'found'
    return plan


def handoff_json_output(plan):
    supplied = {fill['key']: fill['value'] for fill in plan.get('fills', ())}
    line = json.dumps({item['key']: supplied.get(item['key'], item['answer']) for item in plan['items']},
                      ensure_ascii=False, separators=(',', ':'))
    if item := pending_handoff_item(plan):
        key = item['key']
        return f'{line}\n「{key}」要填什麼？可回覆 這次「{key}」填「完整原句」。'
    return line


def _capture_personal_pair(db, sid, request, before, through, pair):
    topic = 'training' if pair['field'].startswith('訓練') else 'tone'
    records = list(_matching_records(db, None, through, personal=topic))
    return {'policy': _PERSONAL_PAIR_POLICY, 'request': request, 'through': through,
            'own': _personal_item(pair['own'], topic, records),
            'named': named_setting_read.capture(db, sid, _paired_named_request(pair), before=before)}


def _capture_personal_format(db, sid, request, before, through, contract, *, allow_choices=True):
    records = list(_matching_records(db, None, through, personal=contract.topic))
    independent = _personal_item(contract.key, contract.topic, records)
    if allow_choices and independent['state'] == 'ambiguous':
        active = [row for row in records if row['status'] == 'confirmed']
        if (2 <= len(active) <= personal_format_delivery.MAX_CHOICES
                and all(personal_format_delivery._usable_value(row['answer']) for row in active)):
            independent['choices'] = [{'answer': row['answer'], 'source': None, 'record': _reference(row)}
                                      for row in active]
    return personal_format_delivery.capture(db, sid, request, before, through, contract, independent,
                                            allow_choices=allow_choices)


def _capture_named(db, request, names, through):
    subject, field = names
    candidates = []
    available = set()
    for row in _latest_records(db, through):
        if row['source_json'] != 'null':
            continue
        match = _NAMED_PROMPT.fullmatch(answer_feedback.question_variant_key(row['prompt']) or '')
        if not match or match[1].strip() != subject:
            continue
        saved_field = match[2].strip()
        if (field is not None and saved_field == field
                or field is None and saved_field and row['status'] == 'confirmed'):
            candidates.append(learning_queue.decode(row))
            available.add(saved_field)
    record, state = None, 'missing'
    if field is None and available:
        state = 'choose_field'
    elif len(candidates) > 1:
        state = 'ambiguous'
    elif candidates:
        record = candidates[0]
        state = 'found' if record['status'] == 'confirmed' else 'withdrawn'
    return {'policy': _NAMED_POLICY, 'request': request, 'through': through, 'state': state,
            'record': _reference(record), 'answer': record['answer'] if state == 'found' else None,
            'candidates': [_reference(entry) for entry in candidates],
            'choices': sorted(available) if state == 'choose_field' else []}


def _comparison_requests(names):
    first, second, field = names
    return [(subject, field, f'「{subject}」已確認的「{field}」是什麼？') for subject in (first, second)]


def _capture_comparison(db, request, names, through):
    return {'policy': _COMPARISON_POLICY, 'request': request, 'through': through,
            'items': [_capture_named(db, query, (subject, field), through)
                      for subject, field, query in _comparison_requests(names)]}


def _scoped_named_records(db, sid, subjects, field, before, through, *, order=_confirmation_order):
    def scope(prompt):
        match = _NAMED_PROMPT.fullmatch(answer_feedback.question_variant_key(prompt) or '')
        return tuple(label.strip() for label in match.groups()) if match else None

    by_subject = {subject: [] for subject in subjects}
    for row in _latest_records(db, through):
        if row['source_json'] == 'null':
            continue
        match = scope(row['prompt'])
        if match and match[0] in by_subject and match[1] == field:
            record = learning_queue.decode(row)
            if _chat_confirmation(record):
                by_subject[match[0]].append(record)
    for subject, records in by_subject.items():
        records.extend(answer_feedback.rebound_confirmations(
            db, None, None, through=through, sid=sid, matches=lambda prompt: scope(prompt) == (subject, field)))
        scopes = _observed_scopes(db, records)
        yield max((record for record in records if (origin := scopes.get(record['id'])) and origin[0] == sid
                   and record['source']['message_id'] < before), key=order, default=None)


def _confirmation_state(store, db, record):
    if 'rebound_at' in record:
        return 'source_changed', False
    if record['status'] == 'withdrawn':
        if _chat_confirmation(record):
            source = record['source']
            if learning_queue.source_current(store, db, source):
                return 'found', True
            feedback = db.execute('SELECT rating,correction FROM feedback WHERE message_id=?',
                                  (source['message_id'],)).fetchone()
            if feedback is None or feedback[0] != -1 or feedback[1].strip():
                return 'source_changed', False
        return 'withdrawn', False
    return ('found' if learning_queue.source_current(store, db, record['source']) else 'source_changed'), False


def _capture_scoped_comparison(store, db, sid, request, names, before, through):
    plan = _capture_comparison(db, request, names, through)
    first, second, field = names
    corrections = [_scoped_correction(store, db, record)
                   for record in _scoped_named_records(db, sid, (first, second), field, before, through)]
    policy = _COMPARISON_JSON if _comparison_requests_json(request) else _COMPARISON_OPTIONS
    return {**plan, 'policy': policy, 'corrections': corrections, _REBOUND_ORDER: _CONFIRMATION_ORDER}


def _scoped_correction(store, db, record):
    if record is None:
        return None
    state, retained = _confirmation_state(store, db, record)
    return {'record': _reference(record), 'state': state, 'training_only': retained,
            'answer': record['answer'] if state == 'found' else None,
            'source_message_id': record['source']['message_id']}


def comparison_snapshot(plan):
    return plan['snapshot'] if plan.get('policy') in _COMPARISON_REPLIES else plan


def _comparison_changed(plan):
    changed = plan.get('changed')
    return (changed,) if isinstance(changed, str) else changed or ()


def _comparison_source(snapshot, index, kind):
    sources = snapshot['corrections'] if kind == '本對話更正' else snapshot['items']
    source = sources[index]
    return source if source and source['state'] == 'found' else None


def _selectable_conflict(snapshot, index):
    left, right = (_comparison_source(snapshot, index, kind) for kind in _COMPARISON_SOURCES)
    return bool(left and right and left['answer'] != right['answer'])


def _comparison_offers(plan, snapshot, index, subject):
    if plan.get('selected', [None, None])[index] is not None:
        return ()
    if _selectable_conflict(snapshot, index):
        return _COMPARISON_SOURCES
    if plan['policy'] == _COMPARISON_RECHECK and subject in _comparison_changed(plan):
        return tuple(kind for kind in _COMPARISON_SOURCES if _comparison_source(snapshot, index, kind) is not None)
    return ()


def comparison_options(plan, mid):
    snapshot = comparison_snapshot(plan)
    if snapshot.get('policy') not in _SCOPED_COMPARISONS:
        return []
    subjects = comparison_question(snapshot['request'])[:2]
    return [{'subject': subject, 'source': kind,
             'preview': _comparison_source(snapshot, index, kind)['answer'][:160],
             'request': f'比較 #{mid}，採用「{subject}」的{kind}。'}
            for index, subject in enumerate(subjects)
            for kind in _comparison_offers(plan, snapshot, index, subject)]


def comparison_supports_json(plan):
    return comparison_snapshot(plan).get('policy') == _COMPARISON_JSON


def _comparison_parent(db, sid, mid, before, *, verify_reply=False):
    from .local_answer_receipts import checked_row, load_context

    row = db.execute('''SELECT c.payload FROM messages m JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id=? AND m.id<? AND m.role='assistant' ''', (sid, mid, before)).fetchone()
    if row is None:
        return None
    context = load_context(row[0])
    if not isinstance(context, dict) or context.get('response_mode') != MODE:
        return None
    receipt = context.get(FIELD)
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    if not isinstance(plan, dict) or plan.get('policy') not in (*_SCOPED_COMPARISONS, *_COMPARISON_REPLIES):
        return None
    origin_check = (validate_origin if verify_reply else
                    lambda db, sid, uid, plan: validate_origin(db, sid, uid, comparison_snapshot(plan)))
    checked_row(db, mid, context, MODE, FIELD, validate, validate_origin=origin_check)
    return plan


def _comparison_decision(parent, snapshot, subject, kind):
    prior = comparison_snapshot(parent)
    subjects = comparison_question(prior['request'])[:2]
    if snapshot['request'] != prior['request']:
        return None
    requested = list(parent.get('selected', [None, None]))
    if kind is None:
        if not comparison_supports_json(parent):
            return None
    elif subject in subjects:
        index = subjects.index(subject)
        if kind not in _comparison_offers(parent, prior, index, subject):
            return None
        requested[index] = kind
    else:
        return None
    selected = [name if name and _same_comparison_source(prior, snapshot, offset, name) else None
                for offset, name in enumerate(requested)]
    if kind is not None and parent['policy'] != _COMPARISON_RECHECK:
        return _COMPARISON_REPLY, selected, subject if selected[index] is None else None
    changed = [name for name, prior_kind, new_kind in zip(subjects, requested, selected)
               if new_kind is None and (prior_kind or name in _comparison_changed(parent))]
    return _COMPARISON_RECHECK, selected, changed


def _same_comparison_source(prior, snapshot, index, kind):
    before = _comparison_source(prior, index, kind)
    after = _comparison_source(snapshot, index, kind)
    return bool(before and after and before['record'] == after['record'])


def _capture_comparison_reply(store, db, sid, request, choice, before):
    mid, subject, kind = choice
    parent = _comparison_parent(db, sid, mid, before)
    if parent is None:
        raise ValueError('找不到這段對話中可接續的比較答覆。')
    original_request = comparison_snapshot(parent)['request']
    snapshot = _capture_scoped_comparison(store, db, sid, original_request, comparison_question(original_request),
                                          before, _tip(db))
    decision = _comparison_decision(parent, snapshot, subject, kind)
    if decision is None:
        raise ValueError('請使用待交付答覆的重新核對按鈕，或選擇原答覆提供的來源。')
    policy, selected, changed = decision
    return {'policy': policy, 'request': request, 'snapshot': snapshot,
            'selected': selected, 'changed': changed}


def _capture_named_context(db, sid, request, before, through, policy=_NAMED_RECALL):
    focus = confirmed_subject_reference.resolve(db, sid, before, include_replies=policy == _NAMED_RECALL)
    subject = focus['subject']
    if subject is None:
        choices = focus['candidates']
        plan = {'request': request, 'through': through, 'record': None, 'answer': None, 'candidates': [],
                'state': 'choose_subject' if choices else 'unknown_subject', 'choices': choices}
    else:
        plan = _capture_named(db, request, (subject, None), through)
    plan.update(policy=policy, subject=subject, focus=focus)
    return plan


def _current_named_record(db, item_id, through):
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    row = cursor.execute('''SELECT * FROM learning_examples WHERE id=? AND rowid<=?
                            ORDER BY revision DESC LIMIT 1''', (item_id, through)).fetchone()
    return learning_queue.decode(row) if row else None


def _selection_state(record, current):
    if current and current['status'] == 'withdrawn':
        return 'withdrawn'
    return 'found' if _reference(current) == _reference(record) else 'source_changed'


def _capture_named_followup(db, sid, request, parent_id, before, through, *, store=None):
    parent = named_parent(db, sid, before)
    if parent is None or parent[0] != parent_id:
        return None
    prior = parent[1]
    if prior['policy'] == schedule_lookup.POLICY:
        return schedule_lookup.followup(prior, request, parent_id, before)
    if prior['policy'] == schedule_intent.POLICY:
        return schedule_intent.followup(prior, request, parent_id, before)
    if prior['through'] > through or not (selection := named_reply(db, prior, request)):
        return None
    if prior['policy'] in confirmed_field_reference.START_POLICIES:
        return (confirmed_field_reference.capture(store, db, sid, request, before, through, parent=(parent_id, prior))
                if store is not None else None)
    if isinstance(selection, dict):
        reference = _reference(selection)
        latest = _current_named_record(db, reference['id'], through)
        state = _selection_state(selection, latest)
        return {'policy': _NAMED_SELECTION, 'parent': parent_id, 'request': request, 'through': through,
                'record': reference, 'state': state, 'answer': latest['answer'] if state == 'found' else None,
                'candidates': [reference], 'choices': []}
    if prior['state'] == 'choose_subject':
        plan = _capture_named(db, request, (selection, None), through)
        plan.update(policy=NAMED_SUBJECT_POLICY, parent=parent_id, subject=selection)
        return plan
    subject = (prior['subject'] if prior['policy'] in (*NAMED_CONTEXT_POLICIES, NAMED_SUBJECT_POLICY)
               else named_question(prior['request'])[0])
    plan = _capture_named(db, request, (subject, selection), through)
    plan.update(policy=_NAMED_FOLLOWUP, parent=parent_id)
    return plan


def capture(store, db, sid, request, *, repeat=False, before=2**63 - 1, named_parent_id=None):
    if named_parent_id is not None:
        return _capture_named_followup(db, sid, request, named_parent_id, before, _tip(db), store=store)
    if repeat and (not repeat_question(request) or db.execute('''SELECT 1 FROM documents WHERE session_id=?
            UNION ALL SELECT 1 FROM session_briefs WHERE session_id=?
            UNION ALL SELECT 1 FROM autonomous_goals WHERE session_id=?
            UNION ALL SELECT 1 FROM task_runs WHERE session_id=? LIMIT 1''', (sid, sid, sid, sid)).fetchone()):
        return None
    if not repeat and paired_handoff_export.source(request):
        return paired_handoff_export.capture(db, sid, request, before)
    if not repeat and current_handoff_context.requested_fields(request):
        return current_handoff_context.capture_local(db, sid, request, before)
    if not repeat and schedule_lookup.parse(request):
        return schedule_lookup.capture(db, sid, before, request)
    if not repeat and schedule_intent.parse(request):
        return schedule_intent.capture(db, sid, before, request)
    if not repeat and schedule_add.parse(request):
        return schedule_add.capture(db, sid, before, request)
    if not repeat and schedule_versions.parse(request):
        return schedule_versions.capture(db, sid, before, request)
    if not repeat and schedule_confirmation.parse(request):
        return schedule_confirmation.capture(db, sid, before, request)
    if not repeat and schedule_updates.matches(request):
        return schedule_updates.capture(db, sid, before, request)
    if not repeat and current_chat_field.named_revision(request):
        return current_chat_field.capture_named_revision(db, sid, request, before)
    if not repeat and (policy := current_chat_field.structured_read_policy(request)):
        return current_chat_field.capture(db, sid, request, before, policy=policy)
    if not repeat and (policy := current_chat_field.update_policy(request)):
        plan = current_chat_field.capture_update(db, sid, request, before, policy)
        if plan is not None:
            return plan
        if policy == current_chat_field.JSON_REPLY_POLICY and (plan := current_handoff_reply.capture(db, sid, request, before)):
            return plan
    if not repeat and (current_chat_field.matches(request) or current_chat_field.followup_field(request)):
        return current_chat_field.capture(db, sid, request, before)
    if not repeat and (line := current_line_delivery.capture(db, sid, request, before)):
        return line
    if not repeat and (fields := personal_handoff(request)):
        return _capture_personal_handoff(db, request, fields, _tip(db))
    if not repeat and (pair := _personal_pair(request)):
        return _capture_personal_pair(db, sid, request, before, _tip(db), pair)
    if not repeat and (contract := personal_format_delivery.parse(request)):
        return _capture_personal_format(db, sid, request, before, _tip(db), contract)
    if not repeat and (plan := personal_format_delivery.capture_reply(db, sid, request, before)):
        return plan
    if not repeat and (names := comparison_question(request)):
        return _capture_scoped_comparison(store, db, sid, request, names, before, _tip(db))
    if not repeat and (choice := _comparison_operation(request)):
        return _capture_comparison_reply(store, db, sid, request, choice, before)
    if not repeat and (names := named_question(request)):
        return _capture_named(db, request, names, _tip(db))
    if not repeat and confirmed_subject_reference.matches(request):
        return _capture_named_context(db, sid, request, before, _tip(db))
    if not repeat and confirmed_field_reference.matches(request):
        return confirmed_field_reference.capture(store, db, sid, request, before, _tip(db))
    question = request if repeat else lookup_question(request)
    personal = personal_question(request) if question is None and not repeat else None
    if question is None and personal is None:
        return None
    local_only = not repeat and conversation_question(request) is not None
    through = _tip(db)
    records = list(_matching_records(db, question, through, include_rebound=True, personal=personal))
    scopes = _observed_scopes(db, records)
    record, scope = _personal_record(records) if personal else _scoped_record(records, scopes, sid, local_only=local_only)
    if repeat:
        if scope != 'here' or not (anchor := _repeat_anchor(db, sid, request, record, before)):
            return None
    answer = None
    training_only = False
    if record is None:
        state = scope
    else:
        state, training_only = _confirmation_state(store, db, record)
        answer = record['answer'] if state == 'found' else None
    plan = {'request': request, 'through': through, 'record': _reference(record), 'state': state, 'answer': answer,
            'policy': _REBOUND_POLICY, 'training_only': training_only, 'sources': scopes, 'scope': scope}
    if repeat:
        plan.update(policy=_REPEAT_POLICY, repeat_anchor=anchor)
    elif local_only:
        plan.update(policy=_LOCAL_SCOPE_POLICY, source_message_id=record['source']['message_id'] if record else None)
    elif personal:
        plan['policy'] = _PERSONAL_JSON_POLICY if _PERSONAL_JSON.fullmatch(request) else _PERSONAL_POLICY
    if any('rebound_at' in candidate for candidate in records):
        plan[_REBOUND_ORDER] = _CONFIRMATION_ORDER
    return plan


def _comparison_value(item, correction, *, can_select=False, render=None):
    if correction is None:
        if render is not None and item['state'] == 'found':
            return render(item['answer'])
        return output(item)
    if correction['state'] != 'found':
        return _STATEMENTS[correction['state']]
    if (item['state'] == 'ambiguous'
            or item['state'] == 'found' and item['answer'] != correction['answer']):
        if can_select and item['state'] == 'found':
            return '這個欄位有多筆確認紀錄。請選擇採用本對話更正或獨立紀錄。'
        return '這個欄位有多筆確認紀錄。請在「本機模型學習」核對本對話的更正與獨立紀錄。'
    value = correction['answer']
    return render(value) if render is not None else value


def _comparison_json_rows(plan):
    snapshot = comparison_snapshot(plan)
    if snapshot.get('policy') != _COMPARISON_JSON:
        return []
    names = comparison_question(snapshot['request'])
    selected = plan.get('selected', (None, None))
    changed = _comparison_changed(plan)
    rows = []
    for index, (subject, field, _) in enumerate(_comparison_requests(names)):
        kind = selected[index]
        item = snapshot['items'][index]
        correction = snapshot['corrections'][index]
        row = {'subject': subject, 'field': field, 'value': None, 'source': None}
        if subject in changed:
            state = 'source_changed'
        elif kind is None and correction and correction['state'] != 'found':
            state = correction['state']
        elif kind is None and _selectable_conflict(snapshot, index):
            state = 'choice_required'
        else:
            state = 'ambiguous' if kind is None and item['state'] == 'ambiguous' else None
        kind = kind or ('本對話更正' if correction else '獨立紀錄')
        current = _comparison_source(snapshot, index, kind) if state is None else None
        if current is None:
            row['state'] = state or item['state']
            rows.append(row)
            continue
        record = current['record']
        reference = {'kind': 'chat_correction' if kind == '本對話更正' else 'independent',
                     'id': record['id'], 'revision': record['revision']}
        if kind == '本對話更正':
            reference['message_id'] = current['source_message_id']
            if current['training_only']:
                reference['training_only'] = True
        rows.append({**row, 'value': current['answer'], 'source': reference})
    return rows


def comparison_json(plan):
    rows = _comparison_json_rows(plan)
    if rows and all(row['source'] is not None for row in rows):
        return json.dumps(rows, ensure_ascii=False, indent=2)


def comparison_partial_json(plan):
    rows = _comparison_json_rows(plan)
    if 0 < sum(row['source'] is not None for row in rows) < len(rows):
        return json.dumps(rows, ensure_ascii=False, indent=2)


def download_comparison_json(store, sid, answer_id):
    return _download_comparison(store, sid, answer_id, comparison_json, '請選擇可下載的完整比較。')


def download_comparison_partial(store, sid, answer_id):
    return _download_comparison(store, sid, answer_id, comparison_partial_json, '請選擇一則仍有已核對欄位的待確認比較。')


def _download_comparison(store, sid, answer_id, render, unavailable):
    from .chat_history import assert_active

    sid = session_id(sid)
    before = 2**63 - 1
    if not 0 < answer_id < before:
        raise ValueError(unavailable)
    with store.connect() as db:
        db.execute('BEGIN')
        assert_active(db, sid)
        plan = _comparison_parent(db, sid, answer_id, before, verify_reply=True)
        if plan is None or (artifact := render(plan)) is None:
            raise ValueError(unavailable)
        snapshot = comparison_snapshot(plan)
        request = snapshot['request']
        current = _capture_scoped_comparison(store, db, sid, request, comparison_question(request), before, _tip(db))
        policy, selected, changed = _comparison_decision(plan, current, None, None)
        checked = {'policy': policy, 'snapshot': current, 'selected': selected, 'changed': changed}
        if render(checked) != artifact:
            raise ValueError('比較的來源已變更，請重新核對比較再下載。')
        return artifact


def output(plan):
    if plan.get('policy') == current_handoff_context.LOCAL_POLICY:
        return current_handoff_context.render(plan['scope'])
    if plan.get('policy') in paired_handoff_export.POLICIES:
        return paired_handoff_export.output(plan)
    if plan.get('policy') == current_handoff_reply.POLICY:
        return current_handoff_reply.output(plan)
    if plan.get('policy') in personal_format_delivery.POLICIES:
        return personal_format_delivery.output(plan)
    if plan.get('policy') == schedule_lookup.POLICY:
        return schedule_lookup.output(plan)
    if plan.get('policy') == schedule_intent.POLICY:
        return schedule_intent.output(plan)
    if plan.get('policy') in (schedule_add.POLICY, schedule_add.REVISED):
        return schedule_add.output(plan)
    if plan.get('policy') == schedule_versions.POLICY:
        return schedule_versions.output(plan)
    if plan.get('policy') == schedule_confirmation.POLICY:
        return schedule_confirmation.output(plan)
    if plan.get('policy') in schedule_updates.POLICIES:
        return schedule_updates.output(plan)
    if plan.get('policy') in current_chat_field.POLICIES:
        return current_chat_field.output(plan)
    if plan.get('policy') in current_line_delivery.POLICIES:
        return plan['answer']
    if plan.get('policy') in confirmed_field_reference.POLICIES:
        return confirmed_field_reference.output(plan)
    if plan.get('policy') in COMPARISON_POLICIES:
        if artifact := comparison_json(plan):
            return artifact
        snapshot = comparison_snapshot(plan)
        names = comparison_question(snapshot['request'])
        corrections = snapshot.get('corrections', (None, None))
        selected = plan.get('selected', (None, None))
        values = []
        for index, ((subject, field, _), item, correction, kind) in enumerate(
                zip(_comparison_requests(names), snapshot['items'], corrections, selected)):
            if subject in _comparison_changed(plan):
                value = '所選的來源已變更。請核對新版本後再選擇。'
            elif kind:
                value = _comparison_source(snapshot, index, kind)['answer']
            else:
                value = _comparison_value(item, correction, can_select=snapshot['policy'] in _SELECTABLE_COMPARISONS)
            values.append(f'「{subject}」的「{field}」\n{value}')
        return '\n\n'.join(values)
    if plan.get('policy') in (*NAMED_CONTEXT_POLICIES, NAMED_SUBJECT_POLICY):
        if plan['state'] == 'choose_subject':
            first, second = plan['choices']
            return f'你指的是「{first}」還是「{second}」？'
        if plan['state'] == 'unknown_subject':
            return '你指的是哪一份？請提供要查的完整名稱。'
        if plan['state'] == 'missing':
            return f'「{plan["subject"]}」目前沒有可查的確認欄位。'
        if plan['state'] == 'choose_field':
            choices = plan['choices'][:NAMED_CHOICES_SHOWN]
            return '\n'.join(choices) + ('\n…' if len(plan['choices']) > len(choices) else '')
    if plan.get('policy') == _NAMED_SELECTION and plan['state'] == 'source_changed':
        return '這筆確認紀錄已變更。請重新查詢欄位後再選擇。'
    if plan.get('policy') in _NAMED_POLICIES:
        if plan['state'] == 'choose_field':
            subject, _ = named_question(plan['request'])
            choices = '、'.join('「' + name + '」' for name in plan['choices'][:NAMED_CHOICES_SHOWN])
            example = f'「{subject}」已確認的「{plan["choices"][0]}」是什麼？'
            ending = '等。' if len(plan['choices']) > NAMED_CHOICES_SHOWN else '。'
            return f'請指定要查的欄位。目前已確認的欄位有{choices}{ending}\n可以這樣問\n{example}'
        if plan['state'] == 'ambiguous':
            return '這個欄位有多筆確認紀錄。請到「本機模型學習」核對要查的版本。'
        if plan['state'] == 'missing':
            return '找不到符合指定對象與欄位的確認紀錄。'
    if plan.get('policy') == _LOCAL_SCOPE_POLICY and plan['state'] == 'missing':
        return '在這段對話裡找不到這個完整問題的確認答案。'
    if plan.get('policy') == _PERSONAL_HANDOFF_POLICY:
        if _json_handoff(plan['request']):
            return handoff_json_output(plan)
        values = []
        for item in plan['items']:
            state = item['state']
            value = item['answer'] if state == 'found' else _PERSONAL_MESSAGES.get(state) or _STATEMENTS[state]
            values.append(f'{item["key"]} · {value}')
        return '\n'.join(values)
    if plan.get('policy') == _PERSONAL_PAIR_POLICY:
        pair = _personal_pair(plan['request'])
        _, _, _, value = named_setting_read.confirmed_value(plan['named'])
        return json.dumps({pair['own']: plan['own']['answer'], pair['peer']: value},
                          ensure_ascii=False, separators=(',', ':'))
    if plan.get('policy') == _PERSONAL_JSON_POLICY:
        delivery = _PERSONAL_JSON.fullmatch(plan['request'])
        value = plan['answer'] if plan['state'] == 'found' else None
        return json.dumps({delivery[2]: value}, ensure_ascii=False, separators=(',', ':'))
    if plan.get('policy') == _PERSONAL_POLICY and plan['state'] in _PERSONAL_MESSAGES:
        return _PERSONAL_MESSAGES[plan['state']]
    return plan['answer'] if plan['state'] == 'found' else _STATEMENTS[plan['state']]


def _valid_scope_fields(plan):
    scopes = plan['sources']
    if (plan['scope'] not in ('here', 'other', 'independent', 'missing', 'ambiguous')
            or not isinstance(scopes, dict) or len(scopes) > learning_queue.MAX_ITEMS):
        return False
    try:
        for record_id, source in scopes.items():
            if not isinstance(record_id, str) or not re.fullmatch('[0-9a-f]{32}', record_id):
                return False
            if source is not None:
                if not isinstance(source, list) or len(source) != 2 or type(source[1]) is not bool:
                    return False
                session_id(source[0])
    except ValueError:
        return False
    return True


def _valid_scoped_correction(entry):
    return entry is None or (
        isinstance(entry, dict) and set(entry) == {'record', 'state', 'answer', 'training_only', 'source_message_id'}
        and entry['state'] in ('found', 'source_changed', 'withdrawn')
        and type(entry['training_only']) is bool and (not entry['training_only'] or entry['state'] == 'found')
        and type(entry['source_message_id']) is int and 1 <= entry['source_message_id'] < 2**63
        and isinstance(entry['record'], dict)
        and (isinstance(entry['answer'], str) and 1 <= len(entry['answer']) <= 2000
             if entry['state'] == 'found' else entry['answer'] is None)
    )


def _validate_comparison(plan, delivered, question):
    fault = '比較的確認答案與來源紀錄不符。'
    names = comparison_question(question)
    items = plan.get('items')
    through = plan.get('through')
    keys = {'policy', 'request', 'through', 'items'}
    if plan['policy'] in _SCOPED_COMPARISONS:
        keys.add('corrections')
        if plan.get(_REBOUND_ORDER) == _CONFIRMATION_ORDER:
            keys.add(_REBOUND_ORDER)
    if (set(plan) != keys or plan['request'] != question or not names
            or _comparison_requests_json(question) != (plan['policy'] == _COMPARISON_JSON)
            or type(through) is not int or not 0 <= through < 2**63
            or not isinstance(items, list) or len(items) != 2):
        raise ValueError(fault)
    for (_, _, query), item in zip(_comparison_requests(names), items):
        if (not isinstance(item, dict) or item.get('policy') != _NAMED_POLICY
                or item.get('through') != through
                or item.get('state') not in ('found', 'missing', 'withdrawn', 'ambiguous')):
            raise ValueError(fault)
        try:
            validate({'plan': item}, output(item), query)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(fault) from exc
    if plan['policy'] in _SCOPED_COMPARISONS:
        corrections = plan['corrections']
        if not isinstance(corrections, list) or len(corrections) != 2 or not all(map(_valid_scoped_correction, corrections)):
            raise ValueError(fault)
    if output(plan) != delivered:
        raise ValueError(fault)


def _validate_comparison_reply(plan, delivered, question):
    operation = _comparison_operation(question)
    snapshot = plan.get('snapshot')
    selected = plan.get('selected')
    if (set(plan) != {'policy', 'request', 'snapshot', 'selected', 'changed'}
            or plan['request'] != question or operation is None
            or not isinstance(snapshot, dict) or snapshot.get('policy') not in _SELECTABLE_COMPARISONS
            or not isinstance(selected, list) or len(selected) != 2
            or any(kind not in (None, *_COMPARISON_SOURCES) for kind in selected)):
        raise ValueError('比較補答的來源紀錄不符。')
    try:
        _validate_comparison(snapshot, output(snapshot), snapshot['request'])
        subjects = comparison_question(snapshot['request'])[:2]
        _, subject, kind = operation
        changed = plan['changed']
        if plan['policy'] == _COMPARISON_RECHECK:
            valid_change = (snapshot['policy'] == _COMPARISON_JSON and isinstance(changed, list)
                            and changed == [name for name, choice in zip(subjects, selected)
                                            if name in changed and choice is None])
            valid_request = valid_change and (subject is None or subject in subjects)
        else:
            valid_request = kind is not None and subject in subjects and changed in (None, subject)
        if (not valid_request or any(source and _comparison_source(snapshot, index, source) is None
                                     for index, source in enumerate(selected))
                or output(plan) != delivered):
            raise ValueError('比較補答的來源紀錄不符。')
    except (KeyError, TypeError) as exc:
        raise ValueError('比較補答的來源紀錄不符。') from exc


def _validate_personal_item(item, key, topic):
    error = '個人設定交接的欄位、來源或保存結果不符。'
    if (not isinstance(item, dict) or set(item) != {'key', 'topic', 'state', 'record', 'answer'}
            or (item['key'], item['topic']) != (key, topic)):
        raise ValueError(error)
    state, record, answer = item['state'], item['record'], item['answer']
    if state in ('found', 'withdrawn'):
        if (not isinstance(record, dict) or set(record) != {'id', 'revision', 'fingerprint'}
                or not isinstance(record['id'], str) or not re.fullmatch('[0-9a-f]{32}', record['id'])
                or type(record['revision']) is not int or record['revision'] < 1
                or not isinstance(record['fingerprint'], str) or not re.fullmatch('[0-9a-f]{64}', record['fingerprint'])):
            raise ValueError(error)
    elif state not in ('missing', 'ambiguous') or record is not None:
        raise ValueError(error)
    if state == 'found':
        if not isinstance(answer, str) or not 1 <= len(answer) <= 2000:
            raise ValueError(error)
    elif answer is not None:
        raise ValueError(error)


def _validate_personal_handoff(plan, delivered, question):
    error = '個人設定交接的欄位、來源或保存結果不符。'
    fields = personal_handoff(question)
    items = plan.get('items')
    if (fields is None or set(plan) != {'policy', 'request', 'through', 'items'} or plan['request'] != question
            or type(plan['through']) is not int or not 0 <= plan['through'] < 2**63
            or not isinstance(items, list) or len(items) != len(fields)):
        raise ValueError(error)
    for (key, topic), item in zip(fields, items, strict=True):
        _validate_personal_item(item, key, topic)
    if output(plan) != delivered:
        raise ValueError(error)


def validate_handoff_reply(plan, delivered, question):
    match = personal_format_delivery.reply(question)
    fields = personal_handoff(plan['opening']) if asks_handoff_missing(plan.get('opening')) else None
    expected = {'policy', 'request', 'opening', 'through', 'items', 'fills', 'state', 'question_id'}
    if (set(plan) != expected or plan['request'] != question or not fields or not match or match.value is None
            or type(plan['through']) is not int or not 0 <= plan['through'] < 2**63
            or type(plan['question_id']) is not int or plan['question_id'] < 1
            or not isinstance(plan['items'], list) or len(plan['items']) != len(fields)
            or not isinstance(plan['fills'], list) or not 1 <= len(plan['fills']) <= len(fields)):
        raise ValueError(personal_format_delivery.ERROR)
    for (key, topic), item in zip(fields, plan['items'], strict=True):
        _validate_personal_item(item, key, topic)
    valid_keys = {key for key, _ in fields}
    previous_id = 0
    for fill in plan['fills']:
        if (not isinstance(fill, dict) or set(fill) != {'key', 'id', 'value'} or not isinstance(fill['key'], str)
                or fill['key'] not in valid_keys or type(fill['id']) is not int or not previous_id < fill['id'] < 2**63
                or not personal_format_delivery._usable_value(fill['value'])):
            raise ValueError(personal_format_delivery.ERROR)
        valid_keys.remove(fill['key'])
        previous_id = fill['id']
    last = plan['fills'][-1]
    if ((last['key'], last['value']) != (match.scope, match.value) or plan['question_id'] >= last['id']
            or plan['state'] != ('pending' if pending_handoff_item(plan) else 'found')
            or handoff_json_output(plan) != delivered):
        raise ValueError(personal_format_delivery.ERROR)


def _validate_personal_pair(plan, delivered, question):
    error = '並列的個人與具名設定和原始要求或來源不符。'
    pair = _personal_pair(question)
    if (pair is None or set(plan) != {'policy', 'request', 'through', 'own', 'named'} or plan['request'] != question
            or type(plan['through']) is not int or not 0 <= plan['through'] < 2**63):
        raise ValueError(error)
    topic = 'training' if pair['field'].startswith('訓練') else 'tone'
    _validate_personal_item(plan['own'], pair['own'], topic)
    if (not isinstance(plan['named'], dict) or plan['named'].get('request') != _paired_named_request(pair)
            or output(plan) != delivered):
        raise ValueError(error)


def validate(receipt, delivered, question):
    if isinstance(receipt, dict) and set(receipt) == {'plan'} and isinstance(question, str):
        plan = receipt['plan']
        fields = {'request', 'through', 'record', 'state', 'answer'}
        if isinstance(plan, dict):
            policy = plan.get('policy')
            if policy == current_handoff_context.LOCAL_POLICY:
                current_handoff_context.validate_local(plan, delivered, question)
                return receipt
            if policy in paired_handoff_export.POLICIES:
                paired_handoff_export.validate(plan, delivered, question)
                return receipt
            if policy == current_handoff_reply.POLICY:
                current_handoff_reply.validate(plan, delivered, question)
                return receipt
            if policy == _PERSONAL_HANDOFF_POLICY:
                _validate_personal_handoff(plan, delivered, question)
                return receipt
            if policy == _PERSONAL_PAIR_POLICY:
                _validate_personal_pair(plan, delivered, question)
                return receipt
            if policy in personal_format_delivery.POLICIES:
                personal_format_delivery.validate(plan, delivered, question)
                return receipt
            if policy == schedule_lookup.POLICY:
                schedule_lookup.validate(plan, delivered, question)
                return receipt
            if policy == schedule_intent.POLICY:
                schedule_intent.validate(plan, delivered, question)
                return receipt
            if policy in (schedule_add.POLICY, schedule_add.REVISED):
                schedule_add.validate(plan, delivered, question)
                return receipt
            if policy == schedule_versions.POLICY:
                schedule_versions.validate(plan, delivered, question)
                return receipt
            if policy == schedule_confirmation.POLICY:
                schedule_confirmation.validate(plan, delivered, question)
                return receipt
            if policy in schedule_updates.POLICIES:
                schedule_updates.validate(plan, delivered, question)
                return receipt
            if policy in current_chat_field.POLICIES:
                current_chat_field.validate(plan, delivered, question)
                return receipt
            if policy in current_line_delivery.POLICIES:
                current_line_delivery.validate(plan, delivered, question)
                return receipt
            if policy in confirmed_field_reference.POLICIES:
                confirmed_field_reference.validate(plan, delivered, question)
                return receipt
            if policy in _COMPARISON_REPLIES:
                _validate_comparison_reply(plan, delivered, question)
                return receipt
            if policy in (_COMPARISON_POLICY, *_SCOPED_COMPARISONS):
                _validate_comparison(plan, delivered, question)
                return receipt
            if policy in _NAMED_POLICIES:
                expected = fields | {'policy', 'candidates', 'choices'}
                states = ('found', 'withdrawn', 'missing', 'ambiguous', 'choose_field')
                if policy in NAMED_CONTEXT_POLICIES:
                    expected.update(('subject', 'focus'))
                    states = ('choose_subject', 'unknown_subject', 'choose_field', 'missing')
                    subject = plan.get('subject')
                    resolved = plan.get('state') in ('choose_field', 'missing')
                    valid_query = (confirmed_subject_reference.matches(question) and isinstance(plan.get('focus'), dict)
                                   and (isinstance(subject, str) and 1 <= len(subject) <= 60 if resolved else subject is None))
                elif policy != _NAMED_POLICY:
                    expected.add('parent')
                    valid_query = (type(plan.get('parent')) is int and 1 <= plan['parent'] < 2**63
                                   and (policy == NAMED_SUBJECT_POLICY or plan.get('state') != 'choose_field'))
                    if policy == _NAMED_SELECTION:
                        states = ('found', 'withdrawn', 'source_changed')
                        valid_query = valid_query and _selection_number(question)
                    if policy == NAMED_SUBJECT_POLICY:
                        expected.add('subject')
                        states = ('choose_field', 'missing')
                        valid_query = valid_query and isinstance(plan.get('subject'), str) and 1 <= len(plan['subject']) <= 60
                else:
                    valid_query = named_question(question)
                if (set(plan) == expected and valid_query and plan['request'] == question
                        and type(plan['through']) is int and 0 <= plan['through'] < 2**63
                        and plan['state'] in states
                        and (isinstance(plan['record'], dict) if plan['state'] in ('found', 'withdrawn', 'source_changed')
                             else plan['record'] is None)
                        and (isinstance(plan['answer'], str) and 1 <= len(plan['answer']) <= 2000
                             if plan['state'] == 'found' else plan['answer'] is None)
                        and isinstance(plan['candidates'], list) and len(plan['candidates']) <= learning_queue.MAX_ITEMS
                        and isinstance(plan['choices'], list) and len(plan['choices']) <= learning_queue.MAX_ITEMS
                        and (bool(plan['choices']) == (plan['state'] in ('choose_field', 'choose_subject')))
                        and (plan['state'] != 'choose_subject' or len(plan['choices']) == 2)
                        and all(isinstance(choice, str) and 1 <= len(choice) <= 60 for choice in plan['choices'])
                        and output(plan) == delivered):
                    return receipt
                raise ValueError('具名確認答案的來源紀錄不符。')
            expected = fields if policy is None else fields | {'policy', 'training_only'}
            if policy in _SCOPED_POLICIES:
                expected |= {'sources', 'scope'}
            if policy in _REBOUND_POLICIES and plan.get(_REBOUND_ORDER) == _CONFIRMATION_ORDER:
                expected.add(_REBOUND_ORDER)
            if policy == _REPEAT_POLICY:
                expected |= {'repeat_anchor'}
                if (not repeat_question(question) or plan.get('scope') != 'here'
                        or type(plan.get('repeat_anchor')) is not int or plan['repeat_anchor'] < 1):
                    raise ValueError('再次提問的原對話來源紀錄不符。')
            elif policy in _PERSONAL_POLICIES:
                if (not personal_question(question)
                        or bool(_PERSONAL_JSON.fullmatch(question)) != (policy == _PERSONAL_JSON_POLICY)
                        or plan.get('sources') != {} or plan.get('training_only') is not False
                        or plan.get('scope') not in ('independent', 'missing', 'ambiguous')
                        or plan.get('state') not in ('found', 'missing', 'withdrawn', 'ambiguous')):
                    raise ValueError('個人設定的確認來源不符。')
            elif not lookup_question(question):
                raise ValueError('確認答案的查閱問題不符。')
            if policy == _LOCAL_SCOPE_POLICY:
                expected |= {'source_message_id'}
                source = plan.get('source_message_id')
                valid_source = ((plan.get('scope') == 'missing' and source is None)
                                or (plan.get('scope') == 'here' and type(source) is int and 1 <= source < 2**63))
                if not conversation_question(question) or not valid_source:
                    raise ValueError('這段對話的確認來源不符。')
            elif conversation_question(question):
                raise ValueError('這段對話的確認來源不符。')
            if set(plan) != expected or policy not in (None, _QUEUE_POLICY, *_SCOPED_POLICIES):
                raise ValueError('確認答案的文字或來源紀錄不符。')
            reference, state, answer = plan['record'], plan['state'], plan['answer']
            if (plan['request'] == question and type(plan['through']) is int and 0 <= plan['through'] < 2**63
                    and (policy is None or (type(plan['training_only']) is bool
                                                  and (not plan['training_only'] or state == 'found')))
                    and (policy not in _SCOPED_POLICIES or _valid_scope_fields(plan))
                    and (state in ('found', 'missing', 'withdrawn', 'source_changed')
                         or (policy in _SCOPED_POLICIES and state == 'ambiguous'))
                    and (reference is None if state in ('missing', 'ambiguous') else isinstance(reference, dict))
                    and (isinstance(answer, str) and 1 <= len(answer) <= 2000 if state == 'found' else answer is None)
                    and output(plan) == delivered):
                return receipt
    raise ValueError('確認答案的文字或來源紀錄不符。')


def _scope_sources_match(db, records, saved):
    current = _observed_scopes(db, records)
    if current.keys() != saved.keys():
        return False
    for key, source in saved.items():
        observed = current[key]
        if observed is not None:
            if source is None or source[0] != observed[0]:
                return False
        elif source is not None and not db.execute(
                "SELECT 1 FROM chat_history_state WHERE session_id=? AND state='purged'", (source[0],)).fetchone():
            return False
    # A later trash or restore changes today's eligibility, while a receipt
    # retains the conversation visibility captured when the answer started.
    return True


def _comparison_correction_matches(record, saved):
    if record is None or saved is None:
        return record is None and saved is None
    if (_reference(record) != saved['record']
            or record['source']['message_id'] != saved['source_message_id']):
        return False
    if 'rebound_at' in record:
        return saved['state'] == 'source_changed'
    if saved['state'] == 'found':
        return saved['answer'] == record['answer'] and saved['training_only'] == (record['status'] == 'withdrawn')
    return saved['state'] == 'source_changed' or record['status'] == 'withdrawn'


def validate_origin(db, sid, user_message_id, plan):
    policy = plan.get('policy')
    if policy == current_handoff_context.LOCAL_POLICY:
        return current_handoff_context.validate_local_origin(db, sid, user_message_id, plan)
    if policy in paired_handoff_export.POLICIES:
        return paired_handoff_export.validate_origin(db, sid, user_message_id, plan)
    if policy == current_handoff_reply.POLICY:
        return current_handoff_reply.validate_origin(db, sid, user_message_id, plan)
    if policy in personal_format_delivery.REPLY_POLICIES:
        previous_fills = len(plan['fills']) - 1 if policy == personal_format_delivery.HANDOFF_REPLY_POLICY else None
        if personal_format_delivery.capture_reply(db, sid, plan['request'], user_message_id,
                                                  through=plan.get('through'), previous_fills=previous_fills) != plan:
            raise ValueError(personal_format_delivery.ERROR)
        return
    if policy in personal_format_delivery.OPENING_POLICIES:
        request, through = plan['request'], plan['through']
        contract = personal_format_delivery.parse(request)
        if (not contract or through > _tip(db)
                or _capture_personal_format(db, sid, request, user_message_id, through, contract,
                                            allow_choices=policy == personal_format_delivery.CHOICE_POLICY) != plan):
            raise ValueError(personal_format_delivery.ERROR)
        return
    if policy == _PERSONAL_HANDOFF_POLICY:
        fields = personal_handoff(plan['request'])
        if (not fields or plan['through'] > _tip(db)
                or _capture_personal_handoff(db, plan['request'], fields, plan['through']) != plan):
            raise ValueError('個人設定交接與當時確認的來源不符。')
        return
    if policy == _PERSONAL_PAIR_POLICY:
        request, through = plan['request'], plan['through']
        pair = _personal_pair(request)
        if (pair is None or through > _tip(db)
                or _capture_personal_pair(db, sid, request, user_message_id, through, pair) != plan):
            raise ValueError('並列的個人或具名設定來源已變更。')
        return
    if policy == schedule_lookup.POLICY:
        return schedule_lookup.validate_origin(db, sid, user_message_id, plan)
    if policy == schedule_intent.POLICY:
        return schedule_intent.validate_origin(db, sid, user_message_id, plan)
    if policy in (schedule_add.POLICY, schedule_add.REVISED):
        return schedule_add.validate_origin(db, sid, user_message_id, plan)
    if policy == schedule_versions.POLICY:
        return schedule_versions.validate_origin(db, sid, user_message_id, plan)
    if policy == schedule_confirmation.POLICY:
        return schedule_confirmation.validate_origin(db, sid, user_message_id, plan)
    if policy in schedule_updates.POLICIES:
        return schedule_updates.validate_origin(db, sid, user_message_id, plan)
    if policy in current_chat_field.POLICIES:
        return current_chat_field.validate_origin(db, sid, user_message_id, plan)
    if policy in current_line_delivery.POLICIES:
        return current_line_delivery.validate_origin(db, sid, user_message_id, plan)
    if policy in confirmed_field_reference.POLICIES:
        return confirmed_field_reference.validate_origin(db, sid, user_message_id, plan)
    if policy in _COMPARISON_REPLIES:
        mid, subject, kind = _comparison_operation(plan['request'])
        parent = _comparison_parent(db, sid, mid, user_message_id)
        snapshot = plan['snapshot']
        if parent is None or _comparison_decision(parent, snapshot, subject, kind) != (
                policy, plan['selected'], plan['changed']):
            raise ValueError('比較補答與當時提供的來源選項不符。')
        validate_origin(db, sid, user_message_id, snapshot)
        return
    if policy in (_COMPARISON_POLICY, *_SCOPED_COMPARISONS):
        request, through = plan['request'], plan['through']
        names = comparison_question(request)
        independent = {key: value for key, value in plan.items() if key not in ('corrections', _REBOUND_ORDER)}
        independent['policy'] = _COMPARISON_POLICY
        if through > _tip(db) or _capture_comparison(db, request, names, through) != independent:
            raise ValueError('比較的確認答案與當時保存的來源不符。')
        if policy in _SCOPED_COMPARISONS:
            first, second, field = names
            records = _scoped_named_records(db, sid, (first, second), field, user_message_id, through,
                                            order=_saved_order(plan))
            if not all(_comparison_correction_matches(record, saved)
                       for record, saved in zip(records, plan['corrections'])):
                raise ValueError('比較的確認答案與當時保存的對話更正不符。')
        return
    if policy in _NAMED_POLICIES:
        if policy in NAMED_CONTEXT_POLICIES:
            observed = _capture_named_context(db, sid, plan['request'], user_message_id, plan['through'], policy)
        elif policy != _NAMED_POLICY:
            observed = _capture_named_followup(db, sid, plan['request'], plan['parent'], user_message_id, plan['through'])
        else:
            names = named_question(plan['request'])
            observed = _capture_named(db, plan['request'], names, plan['through']) if names else None
        if plan['through'] > _tip(db) or observed != plan:
            raise ValueError('具名確認答案與當時保存的來源不符。')
        return
    question = plan['request'] if policy == _REPEAT_POLICY else lookup_question(plan['request'])
    personal = personal_question(plan['request']) if policy in _PERSONAL_POLICIES else None
    records = _matching_records(db, question, plan['through'],
                                include_rebound=policy in _REBOUND_POLICIES, personal=personal)
    if policy in _SCOPED_POLICIES:
        records = list(records)
        scopes = plan['sources']
        record, scope = (_personal_record(records) if personal else
                         _scoped_record(records, scopes, sid, local_only=policy == _LOCAL_SCOPE_POLICY,
                                        order=_saved_order(plan)))
        if (scope != plan['scope'] or (record is None and scope != plan['state'])
                or not _scope_sources_match(db, records, scopes)):
            raise ValueError('確認答案與當時保存的對話來源不符。')
        if policy == _REPEAT_POLICY and _repeat_anchor(db, sid, question, record, user_message_id) != plan['repeat_anchor']:
            raise ValueError('再次提問與當時的確認來源不符。')
        if policy == _LOCAL_SCOPE_POLICY and plan['source_message_id'] != (record['source']['message_id'] if record else None):
            raise ValueError('這段對話的確認來源不符。')
    elif policy == _QUEUE_POLICY:
        record = max(records, key=_confirmation_order, default=None)
    else:
        record = next(records, None)
    retained = plan.get('training_only', False)
    state = plan['state']
    status_matches = not retained and (record is None or (record['status'] == 'withdrawn') == (state == 'withdrawn'))
    if record and 'rebound_at' in record:
        status_matches = state == 'source_changed' and not retained
    elif policy in (_QUEUE_POLICY, *_SCOPED_POLICIES) and record and record['status'] == 'withdrawn' and _chat_confirmation(record):
        status_matches = retained == (state == 'found')
    if (plan['through'] > _tip(db) or _reference(record) != plan['record']
            or not status_matches
            or (state == 'found' and record['answer'] != plan['answer'])
            or (state == 'source_changed' and record['source'] is None)):
        raise ValueError('確認答案與當時保存的來源不符。')


def still_current(store, db, sid, plan, user_message_id):
    policy = plan.get('policy')
    if policy == current_handoff_context.LOCAL_POLICY:
        return current_handoff_context.local_still_current(db, sid, user_message_id, plan)
    if policy in paired_handoff_export.POLICIES:
        return paired_handoff_export.capture(db, sid, plan['request'], user_message_id) == plan
    if policy == current_handoff_reply.POLICY:
        return current_handoff_reply.still_current(db, sid, user_message_id, plan)
    if policy in personal_format_delivery.REPLY_POLICIES:
        current = personal_format_delivery.capture_reply(db, sid, plan['request'], user_message_id)
        if current is not None and 'through' in plan:
            current['through'] = plan['through']
        return current == plan
    if policy in personal_format_delivery.OPENING_POLICIES:
        request = plan['request']
        current = _capture_personal_format(db, sid, request, user_message_id, _tip(db),
                                           personal_format_delivery.parse(request))
        return {**current, 'through': plan['through']} == plan
    if policy == _PERSONAL_HANDOFF_POLICY:
        fields = personal_handoff(plan['request'])
        return bool(fields and _capture_personal_handoff(db, plan['request'], fields, _tip(db))['items'] == plan['items'])
    if policy == _PERSONAL_PAIR_POLICY:
        request = plan['request']
        current = _capture_personal_pair(db, sid, request, user_message_id, _tip(db), _personal_pair(request))
        return {**current, 'through': plan['through']} == plan
    if policy == schedule_confirmation.POLICY:
        return schedule_confirmation.still_current(db, sid, user_message_id, plan)
    if policy == schedule_versions.POLICY:
        return schedule_versions.still_current(db, sid, user_message_id, plan)
    if policy == schedule_lookup.POLICY:
        return schedule_lookup.still_current(db, sid, user_message_id, plan)
    if policy == schedule_intent.POLICY:
        return schedule_intent.still_current(db, sid, user_message_id, plan)
    if policy in (schedule_add.POLICY, schedule_add.REVISED):
        return schedule_add.still_current(db, sid, user_message_id, plan)
    if policy in schedule_updates.POLICIES:
        return schedule_updates.capture(db, sid, user_message_id, plan['request'], policy=policy) == plan
    if policy in current_chat_field.POLICIES:
        return current_chat_field.still_current(db, sid, user_message_id, plan)
    if policy in current_line_delivery.POLICIES:
        return current_line_delivery.still_current(db, sid, user_message_id, plan)
    if policy in NAMED_CONTEXT_POLICIES:
        current = _capture_named_context(db, sid, plan['request'], user_message_id, _tip(db), policy)
    else:
        current = capture(store, db, sid, plan['request'], repeat=repeating(plan), before=user_message_id,
                          named_parent_id=plan.get('parent'))
    if policy in confirmed_field_reference.POLICIES:
        return confirmed_field_reference.still_current(plan, current)
    if policy in COMPARISON_POLICIES:
        if current is None:
            return False
        prior_snapshot = comparison_snapshot(plan)
        current_snapshot = comparison_snapshot(current)
        return (all({**item, 'through': prior_snapshot['through']} == saved
                        for item, saved in zip(current_snapshot['items'], prior_snapshot['items']))
                and (policy == _COMPARISON_POLICY or current_snapshot['corrections'] == prior_snapshot['corrections'])
                and current.get('selected') == plan.get('selected') and current.get('changed') == plan.get('changed'))
    if policy in _NAMED_POLICIES:
        return current is not None and {**current, 'through': plan['through']} == plan
    return current is not None and all(current.get(key) == plan.get(key)
                                       for key in ('record', 'state', 'answer', 'scope', 'repeat_anchor', 'source_message_id'))
