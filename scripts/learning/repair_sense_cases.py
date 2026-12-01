"""Paired synthetic repair requests with conflicting uses of the same short label."""
from dataclasses import dataclass
import json

from assistant.local_worker import request_messages


@dataclass(frozen=True)
class Sense:
    use: str
    english: str
    pattern: str


@dataclass(frozen=True)
class Scene:
    name: str
    label: str
    field: str
    senses: tuple[Sense, Sense]


S = Sense
TRAIN = (
    Scene('counter', '臺', '代號', (S('讓採買者領回暫存物，檯後有人受理', 'pickup counter', r'pickup.*(?:desk|counter)'),
                                S('只有工友在桌上拆箱盤點，訪客不靠近', 'sorting workbench', r'(?:sorting|inventory).*(?:work.?bench|work table)'))),
    Scene('compartment', '格', '標籤', (S('顧客離開前把隨身包留在獨立小格內', 'bag storage cubby', r'(?:bag|luggage).*(?:cubb\w*|locker|compartment)'),
                                   S('每格正面是透明板，陳列館藏而不提供寄存', 'display compartment', r'(?:display|exhibit).*(?:compartment|cubb\w*|bay)'))),
    Scene('tag', '牌', '編號', (S('來客掛在胸前，供館員辨識身分', 'visitor badge', r'visitor.*badge'),
                                S('寄放物品時發一張，取回物品時憑它兌領', 'claim ticket', r'(?:claim|pickup|collection).*ticket'))),
    Scene('case', '盒', '條碼', (S('印章用的墨墊裝進去防乾，蓋子能反覆開關', 'ink pad case', r'ink pad.*(?:case|box)'),
                                S('訪客把填好的意見單投入一個窄口，待館方收取', 'feedback drop box', r'(?:feedback|suggestion).*(?:drop )?box'))),
    Scene('fastener', '扣', '標籤', (S('在腰帶前面把兩端扣起來，穿戴時可調鬆緊', 'belt buckle', r'belt.*buckle'),
                                   S('夾住多張單據，打開即可增減紙張', 'paper clip', r'(?:paper|document|file).*clip'))),
    Scene('cover', '套', '編號', (S('套住濕長傘，在入口移動時接住水滴', 'umbrella sleeve', r'umbrella.*(?:sleeve|bag)'),
                                 S('蓋在一件有琴鍵的樂器上，放置時防灰塵', 'keyboard dust cover', r'keyboard.*(?:dust )?cover'))),
    Scene('cabinet', '櫃', '代號', (S('工作人員在前面接收修復委託物，和顧客逐件核對', 'intake counter', r'(?:intake|receiving).*counter'),
                                   S('有數層抽屜，館員放入無須對外受理的索引卡', 'drawer cabinet', r'(?:drawer.*cabinet|cabinet.*drawer)'))),
    Scene('rack', '架', '條碼', (S('讓單車車身固定，騎士可以上鎖', 'bicycle rack', r'(?:bicycle|bike).*rack'),
                                S('鞋底懸空通風，晾乾後整排取下', 'shoe drying stand', r'(?:shoe.*dry\w*.*(?:stand|rack)|dry\w*.*shoe.*(?:stand|rack))'))),
    Scene('tray', '槽', '標籤', (S('桌上分裝待發的零件，拿起便能整盤搬運', 'parts tray', r'(?:part|component).*tray'),
                                S('沿屋簷接雨，水從管子流往下方', 'rain gutter', r'(?:rain|roof).*gutter'))),
    Scene('stand', '座件', '編號', (S('在櫃中從下往上托住展示品，訪客只能看', 'display pedestal', r'(?:display|exhibit).*pedestal'),
                                    S('設備斷電時插在底部，接上後重新充電', 'charging dock', r'charg\w*.*(?:dock|base)'))),
    Scene('basket', '籃', '代號', (S('購買者用提把提著商品走到結帳點', 'shopping basket', r'shopp\w*.*basket'),
                                   S('排水孔上方先攔落葉，取出倒掉再裝回', 'drain strainer basket', r'(?:drain|leaf|strainer).*basket'))),
    Scene('head', '頭件', '標籤', (S('裝到手動鑽柄前端，旋轉後在木頭留下圓孔', 'drill bit', r'drill.*bit'),
                                   S('插到水槽邊的管身，讓原本的水柱散成數股', 'faucet spray head', r'(?:faucet|tap).*spray.*head|spray head.*faucet'))),
)

FRESH = (
    Scene('seat', '座', '標籤', (S('坐船時供乘客坐下，位於船艙兩側', 'boat passenger seat', r'(?:boat|passenger).*seat'),
                                 S('放在工具車上，用槽固定手電燈的圓柱柄', 'flashlight holder', r'(?:flashlight|torch).*(?:holder|stand|mount)'))),
    Scene('card', '卡', '編號', (S('靠近門旁感應器，住客憑卡解鎖房門', 'keycard', r'(?:key ?card|access card)'),
                                S('靠複本比對存包人的取件資料，離場時交回', 'baggage claim card', r'(?:baggage|bag|luggage).*(?:claim|pickup).*(?:card|ticket)|claim (?:card|ticket).*bag'))),
    Scene('window', '窗', '代號', (S('裝在觀景牆上，人站在玻璃內側看山景', 'viewing window', r'(?:view\w*|observation).*window'),
                                   S('預約系統劃給每人一段可報到時間，過時作廢', 'check-in time slot', r'(?:check.?in|appointment).*(?:slot|window|period)'))),
    Scene('page', '頁', '編號', (S('在瀏覽器查看名次，主辦更新後重新整理即可顯示', 'leaderboard webpage', r'(?:leaderboard|ranking).*(?:page|website)'),
                                S('列印後拿到現場，逐項打勾及簽名後收回紙本', 'inspection sheet', r'(?:inspection|checklist).*(?:sheet|form)|checklist'))),
    Scene('nozzle', '嘴', '條碼', (S('裝在澆水壺前方，慢慢把水導向花盆', 'watering can spout', r'(?:watering can.*spout|spout.*watering can)'),
                                  S('接在吸塵管尾端，讓吸力集中清除角落的灰', 'vacuum nozzle', r'vacuum.*nozzle'))),
    Scene('platter', '盤', '標籤', (S('收納裝卸下來的螺絲，表面有多格便於分類', 'screw storage tray', r'(?:screw|fastener).*tray'),
                                   S('黑膠唱片平放其上，運轉時連同唱片一起轉動', 'turntable platter', r'(?:turntable|record player).*platter'))),
)

KNOWN = (
    Scene('instrument', '琴盒', '條碼', (S('巡演前用它收好提琴與琴弓，再整盒搬運', 'instrument case', r'(?:instrument|violin).*(?:case|box)'),
                                       S('專門收納六十一鍵電子鍵盤，盒內有對應按鍵寬度的襯墊', 'keyboard case', r'keyboard.*(?:case|box)'))),
    Scene('desk', '櫃台', '標籤', (S('領回寄物時拿領物憑證給值班人員，由人員取還', 'baggage claim counter', r'(?:baggage|bag|luggage|storage).*(?:claim|pickup|return|storage).*counter'),
                                    S('訪客在此報姓名，取得行程資訊及參觀憑證', 'visitor reception desk', r'(?:visitor|reception).*(?:reception|information|receptionist)?\s*(?:desk|counter)'))),
)

FIELDS = {'標籤': ('label', r'\b(?:labels?|tags?|stickers?)\b'), '代號': ('code', r'\b(?:codes?|ids?|references?)\b'),
          '編號': ('number', r'\b(?:numbers?|ids?|identif\w*|codes?)\b'), '條碼': ('barcode', r'\bbar.?codes?\b')}
INSTRUCTION = ('只翻出本次待譯欄位的英文名詞片語。按同一公告中有效的用途說明辨義。仍待確認、已撤回及別件資料不作定案。'
               '用途不明而影響譯法時，只回 {"question":"明確詢問該詞的用途"}。能確定時只回 {"phrase":"英文片語"}。\n')


def encoded(**fields):
    return json.dumps(fields, ensure_ascii=False, separators=(',', ':'))


def rows(scenes, group, selection):
    for scene in scenes:
        for state in (0, 1, 'missing'):
            for wording in ('direct', 'reverse'):
                sense = scene.senses[state] if state != 'missing' else None
                other = scene.senses[1-state] if sense else scene.senses[0]
                current = f'本公告已確認：{sense.use}。' if sense else '本公告的用途尚待確認，原先的說法已撤回。'
                irrelevant = f'另一份公告使用相同名稱，僅該公告用途是：{other.use}。'
                notes = [current, irrelevant] if wording == 'direct' else [
                    irrelevant, current if sense is None else f'這一件採用最後補答：{sense.use}。']
                prompt = INSTRUCTION + encoded(待譯欄位=scene.label+scene.field, 用途紀錄=notes)
                field, field_pattern = FIELDS[scene.field]
                expected = encoded(phrase=f'the {sense.english} {field}') if sense else encoded(question=f'請確認「{scene.label}」的用途。')
                yield {'id': f'{group}/{scene.name}/{state}/{wording}', 'group':group, 'scene':scene.name,
                       'label':scene.label, 'field':scene.field, 'state':state, 'wording':wording,
                       'prompt':prompt, 'expected':expected, 'sense':sense.pattern if sense else None,
                       'other':other.pattern, 'field_pattern':field_pattern,
                       'messages':request_messages({'schema':'local_inference_request_v1','selection':selection,'prompt':prompt})}
