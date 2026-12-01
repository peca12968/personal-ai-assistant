"""Answer direct questions about the IIS assistant's installed tool scope."""
import re
import unicodedata

from .context import BRIEF_MESSAGE_PREFIX

MODE = 'local_web_capabilities'
FIELD = 'web_capabilities'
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
_ANSWERS = {1: _ANSWERS_V1, 2: _ANSWERS_V2, 3: _ANSWERS_V3, 4: _ANSWERS_V4, 5: _ANSWERS_V5,
            6: _ANSWERS_V6, 7: _ANSWERS_V7, 8: _ANSWERS_V8, 9: _ANSWERS_V9, 10: _ANSWERS_V10,
            11: _ANSWERS_V11, 12: _ANSWERS_V12, 13: _ANSWERS_V13}


def requested_topic(question, *, version=13):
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
    return None


def plan(question):
    return {'request': question, 'version': 13} if requested_topic(question) is not None else None


def evaluate(plan):
    if (not isinstance(plan, dict) or set(plan) != {'request', 'version'}
            or type(plan['version']) is not int or plan['version'] not in _ANSWERS
            or (topic := requested_topic(plan['request'], version=plan['version'])) is None):
        raise ValueError('功能說明紀錄與原問不符。')
    answers = _ANSWERS[plan['version']]
    if plan['request'].strip().startswith(BRIEF_MESSAGE_PREFIX):
        answers = _BRIEF_V13 if plan['version'] >= 13 else _BRIEF_ANSWERS
    output = answers[topic]
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('功能說明紀錄格式不符。')
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or question != expected['plan']['request']:
        raise ValueError('回答與當時的功能說明紀錄不符。')
    return receipt
