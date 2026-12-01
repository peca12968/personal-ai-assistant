"""Select a playable browser game from a single scoped model response."""
import re

from .acceptance import strict_json
from .web_game import memory_description, valid_memory_game


SCOPE = 'local_web_game_choice'
FIELD = 'web_game_choice'
METHOD = 'web_game_choice_v1'
BINDING_ERROR = '玩法設定與保存的使用者需求不符。'
GUIDANCE = (
    '依本輪遊戲需求選一種本機網頁範本，只回單一 JSON。保留明示設定。'
    '看到亮燈馬上按、限時比命中次數用反應；看完亮燈後按相同順序、逐關加長用記憶。'
    '反應回 {"玩法":"反應","名稱":"夜班訊號","秒數":12,"格數":6}。秒數5至60，格數2至9。'
    '記憶回 {"玩法":"記憶","名稱":"航道燈號","關數":5}。關數3至8，固定4格。'
    '名稱最多40字。沒指定的數值用15秒、4格或4關；沒取名用「反應遊戲」或「記憶遊戲」。'
    '玩法未選定或同一設定互相矛盾，回 {"待確認":"玩法"}，也可填「名稱」、「秒數」、「格數」或「關數」。'
    '其他玩法、多人連線、發布、使用自訂程式碼、或超出設定範圍，都回 {"無法製作":true}。'
)
_REQUEST = re.compile(r'(?:請)?用模型製作遊戲[：:] *(.+)', re.DOTALL)


def proposal_plan(question):
    if isinstance(question, str) and len(question) <= 800 and (match := _REQUEST.fullmatch(question)) and match[1].strip():
        return {'request': question}
    return None


def proposal(plan, raw):
    if not isinstance(plan, dict) or (expected := proposal_plan(plan.get('request'))) is None or expected != plan:
        raise ValueError(BINDING_ERROR)
    try:
        result = strict_json(raw) if isinstance(raw, str) and len(raw) <= 1000 else None
    except (ValueError, RecursionError):
        result = None
    if isinstance(result, dict):
        fields = set(result)
        if fields == {'待確認'}:
            choice = result['待確認']
            if choice == '玩法':
                return '請選擇玩法：亮了就按的反應遊戲，或重現亮燈順序的記憶遊戲。選好後可把選擇補到原需求。', None
            if choice in ('名稱', '秒數', '格數', '關數'):
                return f'請確認要使用的{choice}，再把設定補到原需求。', None
        if fields == {'無法製作'} and result['無法製作'] is True:
            return ('本機範本可製作單人反應遊戲（5 至 60 秒、2 至 9 格），'
                    '或亮燈記憶遊戲（3 至 8 關、4 格）。請提供其中一種玩法的設定。', None)
        if fields == {'玩法', '名稱', '關數'} and result['玩法'] == '記憶':
            game = {'kind': 'memory_v1', 'title': result['名稱'], 'rounds': result['關數']}
            if valid_memory_game(game):
                return f'模型選擇「{game["title"]}」。{memory_description(game)}', game
        if fields == {'玩法', '名稱', '秒數', '格數'} and result['玩法'] == '反應':
            title, seconds, slots = result['名稱'], result['秒數'], result['格數']
            if (isinstance(title, str) and 1 <= len(title) <= 40 and title.isprintable() and title == title.strip()
                    and type(seconds) is int and 5 <= seconds <= 60 and type(slots) is int and 2 <= slots <= 9):
                return (f'模型選擇反應遊戲「{title}」，{seconds} 秒、{slots} 格。可試玩或下載 HTML。',
                        {'kind': 'reaction_v2', 'title': title, 'seconds': seconds, 'slots': slots})
    raise ValueError('模型回傳的遊戲設定格式或範圍不符，請重試。')


def render_model_answer(plan, raw):
    return proposal(plan, raw)[0]
