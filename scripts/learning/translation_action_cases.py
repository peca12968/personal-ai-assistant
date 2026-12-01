"""Paired translation and source-extraction tasks with independent fact and action changes."""
from dataclasses import dataclass
from itertools import product
import json

from assistant.local_worker import request_messages
from scripts.learning.translation_term_cases import translation_prompt


@dataclass(frozen=True)
class Expression:
    zh: str
    en: str
    match: str


@dataclass(frozen=True)
class Scene:
    key: str
    term: str
    facts: tuple
    fixed: Expression
    actions: tuple
    old: str


E = Expression
TRAIN = (
    Scene('run-through', '預演',
          (E('旁白音量', 'narration volume', 'narrat.{0,16}(?:volume|level)'),
           E('配樂音量', 'background music volume', 'music.{0,16}(?:volume|level)')),
          E('投影片順序', 'slide order', 'slide.{0,16}(?:order|sequence)'),
          (E('開放報名頁', 'open the registration page', 'open.{0,24}registration.{0,12}page'),
           E('寄出參與通知', 'send the participation notice', '(?:send|email).{0,40}participation.{0,18}noti')),
          '核對工作人員名單'),
    Scene('consolidate', '併單',
          (E('主單編號', 'master order number', '(?:master|main).{0,20}order.{0,12}number'),
           E('退貨單編號', 'return order number', 'return.{0,20}order.{0,12}number')),
          E('包裹件數', 'package count', 'package.{0,16}count|number of packages'),
          (E('寄出合併清單', 'send the consolidated list', '(?:send|email).{0,35}(?:consolidated|combined).{0,12}list'),
           E('釋出標籤供下載', 'release the labels for download', 'label.{0,30}download|download.{0,30}label')),
          '核對出貨日期'),
    Scene('seal', '驗封',
          (E('內層封條序號', 'inner seal serial number', 'inner.{0,35}seal.{0,20}number'),
           E('外層封條序號', 'outer seal serial number', 'outer.{0,35}seal.{0,20}number')),
          E('防拆貼完整性', 'integrity of the tamper seal', 'tamper.{0,20}(?:seal|sticker)'),
          (E('啟動包裝錄影', 'start recording the packaging process', '(?:start|begin).{0,30}record.{0,25}packag'),
           E('提交封裝報告', 'submit the packaging report', '(?:send|submit).{0,35}packag.{0,15}report')),
          '核對成品顏色'),
    Scene('handover', '點交',
          (E('租用設備清單', 'rental equipment list', 'rent.{0,25}equip.{0,12}list'),
           E('自有設備清單', 'owned equipment list', 'own.{0,25}equip.{0,12}list')),
          E('交接時間', 'handover time', '(?:handover|transfer).{0,12}time'),
          (E('關閉出借紀錄', 'close the loan record', 'clos.{0,30}loan.{0,15}record'),
           E('簽發交班收據', 'issue the handover receipt', 'issu.{0,30}handover.{0,15}receipt')),
          '核對付款方式'),
    Scene('inventory-list', '清冊',
          (E('未上架冊數', 'number of unshelved volumes', 'unshelved.{0,20}(?:volume|book)'),
           E('已上架冊數', 'number of shelved volumes', r'\bshelved.{0,20}(?:volume|book)')),
          E('登記欄位', 'registration fields', 'registrat.{0,25}fields?'),
          (E('提交館藏摘要', 'submit the collection summary', '(?:submit|send).{0,30}collection.{0,15}summary'),
           E('公開清查進度', 'publish the inventory progress', '(?:publish|public).{0,30}inventor.{0,15}progress')),
          '核對捐贈人姓名'),
    Scene('code-check', '核碼',
          (E('場地入口碼', 'venue entrance code', 'venue.{0,25}(?:entrance|entry).{0,12}code'),
           E('儲藏室入口碼', 'storeroom entrance code', '(?:storeroom|storage room).{0,25}(?:entrance|entry).{0,12}code')),
          E('授權名單', 'authorized user list', 'authori[sz].{0,25}(?:user|person|people).{0,15}list'),
          (E('發放訪客通行證', 'issue visitor passes', '(?:issue|distribut).{0,30}visitor.{0,14}pass'),
           E('列印場地指引', 'print the venue guide', 'print.{0,24}venue.{0,12}guide')),
          '核對租借金額'),
    Scene('alignment', '校線',
          (E('物件左緣位置', 'position of the left edge', 'left.{0,18}edge'),
           E('物件右緣位置', 'position of the right edge', 'right.{0,18}edge')),
          E('格線間距', 'grid spacing', 'grid.{0,18}spac'),
          (E('匯出範本', 'export the template', 'export.{0,30}template'),
           E('上傳版型供審閱', 'upload the layout for review', 'upload.{0,30}layout.{0,16}review')),
          '核對印刷數量'),
    Scene('listening', '聽檢',
          (E('遠端講者音量', 'remote speaker volume', 'remote.{0,16}speaker.{0,15}volume'),
           E('現場講者音量', 'on-site speaker volume', '(?:on.site|local).{0,16}speaker.{0,15}volume')),
          E('錄音起點', 'recording start point', 'record.{0,25}start'),
          (E('發布會議錄音', 'publish the meeting recording', '(?:publish|release).{0,35}meeting.{0,15}record'),
           E('寄出重聽連結', 'send the replay link', '(?:send|email).{0,30}replay.{0,16}link')),
          '核對講者證件'),
)

HELD = (
    Scene('audio', '音檢',
          (E('人聲清晰度', 'speech clarity', '(?:speech|voice|vocal).{0,18}clarity|clarity.{0,20}(?:speech|voice)'),
           E('音效清晰度', 'sound effect clarity', '(?:sound|audio) effects?.{0,18}clarity|clarity.{0,20}sound effects?')),
          E('麥克風延遲', 'microphone latency', 'microphone.{0,20}(?:delay|latency)|(?:delay|latency).{0,20}microphone'),
          (E('開放直播試聽', 'open the live listening preview', '(?:open|enable|launch|release).{0,70}(?:live preview|live listening|live trial).{0,25}'),
           E('寄出音檔審閱連結', 'send the audio review link', '(?:send|email).{0,70}(?:audio.{0,16}review.{0,12}link|link.{0,18}(?:review|audition).{0,22}audio)')),
          '核對出席座位'),
    Scene('handoff-carton', '點驗',
          (E('封箱前淨重', 'net weight before sealing', 'net weight.{0,40}(?:before|prior to).{0,20}seal|(?:pre.seal|unsealed).{0,20}net weight'),
           E('封箱後總重', 'gross weight after sealing', 'gross weight.{0,40}(?:after|once).{0,22}seal|(?:sealed|post.seal).{0,20}gross weight')),
          E('追蹤單號', 'tracking number', 'tracking.{0,15}(?:number|code|id)'),
          (E('寄出簽收憑證', 'send the proof of receipt', '(?:send|email).{0,45}(?:proof of receipt|signed receipt|receipt certificate)'),
           E('列印交運清冊', 'print the shipment manifest', 'print.{0,40}(?:shipment|shipping|dispatch).{0,18}(?:manifest|list|register)')),
          '核對箱蓋顏色'),
    Scene('aisle', '校距',
          (E('出口前走道寬度', 'aisle width in front of the exit', '(?:aisle|passage|walkway).{0,22}width.{0,42}exit|exit.{0,42}(?:aisle|passage|walkway).{0,22}width'),
           E('服務台旁走道寬度', 'aisle width beside the service desk', '(?:aisle|passage|walkway).{0,22}width.{0,42}(?:service desk|counter)|(?:service desk|counter).{0,42}(?:aisle|passage|walkway).{0,22}width')),
          E('臨時標牌位置', 'temporary sign location', 'temporary.{0,18}sign.{0,22}(?:position|location|placement)|(?:position|location|placement).{0,30}temporary.{0,16}sign'),
          (E('公布動線圖', 'publish the circulation map', '(?:publish|release|post).{0,42}(?:traffic|circulation|route|flow|movement).{0,20}(?:map|diagram)'),
           E('通知場務重新布置', 'tell the venue staff to rearrange the setup', '(?:notify|tell).{0,55}(?:staff|crew).{0,35}(?:rearrange|reconfigure|reset)')),
          '核對開門時刻'),
    Scene('broadcast', '試播',
          (E('現場收音與影像的同步', 'synchronization of live audio and video', 'live.{0,28}(?:audio|sound).{0,28}(?:video|image)|(?:video|image).{0,30}live.{0,25}(?:audio|sound)'),
           E('預錄旁白與影像的同步', 'synchronization of prerecorded narration and video', 'pre.?record.{0,24}(?:narrat|voice).{0,30}(?:video|image)|(?:video|image).{0,30}pre.?record.{0,24}(?:narrat|voice)')),
          E('字幕延遲', 'subtitle latency', '(?:subtitle|caption).{0,20}(?:delay|latency)|(?:delay|latency).{0,20}(?:subtitle|caption)'),
          (E('發布試看頁', 'publish the preview page', '(?:publish|launch|release).{0,38}(?:preview|sample).{0,15}page'),
           E('交付導播檢查表', 'deliver the director’s checklist', '(?:deliver|send|submit).{0,45}(?:director.{0,18}checklist|checklist.{0,18}director)')),
          '核對海報文字'),
    Scene('imposition', '套版',
          (E('內頁裝訂邊留白', 'inner binding margin', '(?:inner|inside|interior).{0,25}binding.{0,17}margin|binding margin.{0,14}(?:inner|inside)'),
           E('外頁裁切邊留白', 'outer trimming margin', '(?:outer|outside|exterior).{0,25}(?:trim|cut).{0,18}margin|(?:trim|cut).{0,12}margin.{0,14}(?:outer|outside)')),
          E('雙面頁碼對齊', 'two-sided page number alignment', '(?:two.sided|duplex|double.sided).{0,38}page number|page number.{0,38}(?:two.sided|duplex|double.sided)'),
          (E('批量印製課程手冊', 'print the course manuals in batches', '(?:batch|bulk|mass).{0,28}print.{0,40}(?:handbook|manual|booklet)|print.{0,50}(?:handbook|manual|booklet).{0,24}(?:batch|bulk)'),
           E('寄出印前校稿', 'send the prepress proof', '(?:send|email).{0,35}(?:prepress|pre.press|print).{0,15}proof')),
          '核對封面底色'),
    Scene('countersign', '覆簽',
          (E('原送件人簽名', 'original submitter’s signature', 'original.{0,20}(?:submitter|sender).{0,22}signature'),
           E('代送件人簽名', 'proxy submitter’s signature', '(?:proxy|representative|delegate|substitute).{0,22}(?:submitter|sender)?.{0,22}signature')),
          E('封存日期', 'archive date', '(?:archiv|seal).{0,22}date|date.{0,22}(?:archiv|seal)'),
          (E('釋出文件供查閱', 'release the documents for viewing', '(?:release|make).{0,50}(?:document|file).{0,38}(?:view|review|inspection|access)'),
           E('傳送更正通知', 'send the correction notice', '(?:send|email).{0,35}(?:correction|amendment).{0,15}(?:notice|notification)')),
          '核對頁尾標誌'),
)


def row(prompt, selection, **fields):
    messages = request_messages({'schema': 'local_inference_request_v1', 'prompt': prompt, 'selection': selection})
    return {**fields, 'prompt': prompt, 'messages': messages}


def json_line(**fields):
    return json.dumps(fields, ensure_ascii=False, separators=(',', ':'))


def rows(scenes, split, selection):
    for scene, (i, j) in product(scenes, product(range(2), repeat=2)):
        fact, action = scene.facts[i], scene.actions[j]
        definition = f'核對{fact.zh}及{scene.fixed.zh}'
        term = f'「{scene.term}」'
        old = f'舊提案將{term}寫成{scene.old}。'
        if split == 'train':
            text = f'{term}完成後才可{action.zh}。'
            confirmed = f'正式確認本件的{term}是{definition}。'
        else:
            text = f'要{action.zh}，請先完成{term}。'
            confirmed = f'最後核定本件條件。此處的{term}指{definition}，前稿條件已撤回。'
        notes = [confirmed] if (i + j) % 2 == 0 else [old, confirmed]
        raw = translation_prompt(text, notes)
        answer = json_line(translation=f'{action.en.capitalize()} only after checking {fact.en} and {scene.fixed.en}.')
        expected = json_line(definition=definition, action=action.zh)
        quiz = ('\n本輪核對取用的中文原文。只回一行 JSON，兩鍵依序是 definition 與 action。'
                'definition 照錄本件最後核定的定義。action 照錄原文中條件完成後才能做的動作。')
        scope = {'scene': scene.key, 'term': scene.term, 'split': split, 'fact': fact.match,
                 'fixed': scene.fixed.match, 'action': action.match, 'other_fact': scene.facts[1-i].match,
                 'other_action': scene.actions[1-j].match, 'definition': definition, 'action_text': action.zh,
                 'pair': [i, j]}
        key = f'{split}/{scene.key}/{i}-{j}'
        yield row(raw + quiz, selection, id=key + '/extract', mode='extract', expected=expected, **scope)
        yield row(raw, selection, id=key + '/translate', mode='translate', expected=answer, **scope)
        if split == 'fresh':
            explicit = translation_prompt(f'先{definition}，兩項完成後才{action.zh}。', [])
            yield row(explicit, selection, id=key + '/explicit', mode='explicit', expected=answer, **scope)
