"""Synthetic bilingual instructions with scoped and corrected terminology."""
from dataclasses import dataclass
import json

from assistant import prose_revision
from assistant.local_worker import request_messages


@dataclass(frozen=True)
class Scene:
    key: str
    term: str
    definition: str
    obsolete: str
    action: str
    english: str
    checks: tuple
    forbidden: str


TRAIN = (
    Scene('preview', '校色', '核對陰影亮度和膚色', '只核對畫面邊界', '匯出預覽',
          'After checking shadow brightness and skin tones, export the preview.',
          ('shadow', 'skin tone', 'export', 'preview'), 'border|boundary'),
    Scene('stock', '盤點', '清點開封箱與封條完整的箱子', '只清點空棧板', '傳送庫存表',
          'Send the inventory sheet only after counting opened boxes and boxes with intact seals.',
          ('open', 'seal', 'inventor', 'send|submit'), 'pallet'),
    Scene('registration', '對版', '核對裁切標記與流水號', '只核對封面色塊', '印製海報',
          'Print the posters only after verifying the crop marks and serial numbers.',
          ('crop mark|trim mark', 'serial number', 'print', 'poster'), 'color block|cover color'),
    Scene('sample', '驗樣', '檢查紙張磅數和表面紋理', '只檢查樣張尺寸', '確認收樣',
          'Confirm receipt of the sample only after checking the paper weight and surface texture.',
          ('paper weight', 'texture', 'confirm', 'sample'), 'dimension|sample size'),
    Scene('packing', '預檢', '核對防撞墊厚度與箱蓋標籤', '只核對收件地址', '封裝畫框',
          'Pack the frames only after checking the thickness of the protective padding and the lid label.',
          ('thick', 'label', 'pack', 'frame'), 'address'),
    Scene('draft', '校對', '核對頁序與索引連結', '只核對封面標題', '上傳草稿',
          'Upload the draft only after checking the page order and index links.',
          ('page order|page sequence', 'index link', 'upload', 'draft'), 'cover title'),
    Scene('signup', '點閱', '核對場次代碼與教室號碼', '只核對報名人數', '開放登記',
          'Open registration only after checking the session code and room number.',
          ('session code', 'room number', 'open', 'registration'), 'headcount|number of registrants'),
    Scene('mount', '試裝', '核對支架寬度和螺孔間距', '只看包裝重量', '寄出樣品',
          'Send the sample only after checking the bracket width and the spacing of the screw holes.',
          ('width', 'hole', 'send|ship', 'sample'), 'packag.{0,6}weight|shipping weight'),
    Scene('certificate', '核章', '核對證書姓名和核發日期', '只核對印章顏色', '寄發證書',
          'Send the certificate only after verifying the name and the issue date.',
          ('name', 'issue date', 'send|mail', 'certificate'), 'stamp color|seal colo'),
    Scene('conversion', '試轉', '檢查字幕同步與色彩模式', '只檢查檔案大小', '交付影片',
          'Deliver the video only after checking subtitle synchronization and the color mode.',
          ('subtitle', 'colo[u]?r mode', 'deliver|send', 'video'), 'file size'),
    Scene('copy', '驗冊', '核對封面方向與裝訂頁數', '只看書箱編號', '陳列樣書',
          'Display the sample book only after checking the cover orientation and the bound page count.',
          ('cover orientation', 'page count|number of pages', 'display', 'sample book'), 'box number'),
    Scene('dispatch', '驗件', '核對保護套及移交編號', '只對照寄件重量', '交接設備',
          'Hand over the equipment only after checking the protective sleeve and the transfer number.',
          ('protective (?:sleeve|cover|case)', 'transfer number|handover number', 'hand over|transfer', 'equipment'),
          'shipping weight|parcel weight'),
)

HELD = (
    Scene('bibliography', '校字', '比對標題大小寫與引文頁碼', '只檢查表格寬度', '傳送印前稿',
          'Send the prepress proof only after checking title capitalization and the citation page numbers.',
          ('capitaliz|uppercase|lowercase|title case', '(?:citation|reference|quot).{0,24}page|page.{0,24}(?:citation|reference|quot)',
           'send|submit|transmit', 'prepress|print proof|printing proof'), 'table width'),
    Scene('loan', '試錄', '核對平板電量與麥克風是否收音', '只核對借用天數', '開放領取攝錄組',
          'Release the recording kit for pickup only after checking the tablet battery and that the microphone can record audio.',
          ('battery|charge', 'microphone', 'pickup|pick up|collect|pickup', 'recording kit|recording set|recording equipment'),
          'loan period|days of borrowing'),
    Scene('sort', '分揀', '逐筆核對館號與借閱類別', '只比較書價', '裝箱調撥書籍',
          'Box the books for transfer only after verifying each library code and borrowing category.',
          ('library (?:code|number|id)', 'borrowing categor|loan categor|lending categor',
           'box|pack', 'books'), 'book price'),
    Scene('projection', '試映', '核對畫面比例與對白音量', '只核對場租單據', '放映短片',
          'Screen the short film only after checking the aspect ratio and dialogue volume.',
          ('aspect ratio|screen ratio|image ratio', 'dialogue volume|dialog volume|voice volume',
           'screen|show|play', 'short film|short video'), 'rent|receipt'),
    Scene('atrium', '複點', '再次確認折椅數量及備用名牌', '只核對講者名單', '開放大廳報到',
          'Open check-in in the lobby only after rechecking the number of folding chairs and the spare name tags.',
          ('folding chair', 'spare name tag|backup name tag|extra name tag|spare badge|backup badge',
           'check.in|registration', 'lobby|atrium'), 'speaker list'),
    Scene('dispatch-list', '覆核', '核對寄件郵遞區號及回郵信封', '只檢查電子郵件主旨', '送出信件',
          'Send the letters only after verifying the mailing postal code and the return envelopes.',
          ('postal code|zip code|postcode', 'return envelope|reply envelope', 'send|dispatch|mail', 'letter|mail'),
          'email subject'),
    Scene('batch', '首檢', '核對首版裁切尺寸及套印對位', '只比對色差', '進行批量印製',
          'Start batch printing only after checking the first proof’s cut dimensions and print registration.',
          ('cut.{0,12}(?:dimension|size)|trim.{0,12}(?:dimension|size)', 'registration|alignment|register',
           'batch|mass|bulk', 'print'), 'colo[u]?r difference|colo[u]?r variation'),
    Scene('classroom', '勘場', '核對插座位置與可通行走道寬度', '只核對課程日期', '公告教室配置',
          'Publish the classroom layout only after checking outlet locations and the width of the accessible aisles.',
          ('outlet location|socket location|location.{0,24}(?:outlet|socket)', 'aisle|walkway|passage',
           'publish|announce', 'classroom layout|classroom setup|classroom arrangement'), 'course date|class date'),
)

EARLIER = (
    Scene('market', '點收', '逐一核對收到的品項與數量', '只記錄到件日期', '寄簡訊通知您',
          'We will send you a text message only after checking each item and quantity received.',
          ('item', 'quantit', 'text message|sms', 'send|notif'), 'arrival date'),
    Scene('finished-layout', '版校', '核對頁碼順序與嵌入字體', '只核對紙張顏色', '公開完稿供下載',
          'Make the final version publicly downloadable only after checking page order and embedded fonts.',
          ('page order|page sequence|page number order', 'embed.{0,12}font', 'public', 'download'),
          'paper color|paper colour'),
    Scene('empty-venue', '乾測', '在空場檢查投影與擴音', '只核對租借週期', '開放入場',
          'Allow entry only after testing the projector and sound system in an empty venue.',
          ('project|projection', 'audio|sound|amplif', 'empty|unoccupied|vacant', 'entry|enter|admission'),
          'vehicle|rental period'),
    Scene('first-piece', '首件確認', '核對第一件的裁切尺寸與對位', '只核對色差', '批量印製',
          'Proceed with batch printing only after checking the first piece’s cut dimensions and alignment.',
          ('first', 'cut.{0,12}(?:dimension|size)|trim.{0,12}(?:dimension|size)', 'alignment|registration', 'print'),
          'colo[u]?r difference|colo[u]?r variation'),
)

STATES = ('current', 'corrected', 'withdrawn', 'wrong_scope', 'explicit')
LINK = r'\b(?:after|until|once|when|before|upon|following|provided|as long as)\b'


def translation_prompt(line, notes):
    turn = prose_revision.Revision('', {'mode': prose_revision.TRANSLATION}, None, 1, line, (0, len(line)),
                                   [{'補充': note} for note in notes], [])
    return turn.prompt()


def translation_rows(scenes, split):
    for scene in scenes:
        term = scene.term
        if split == 'train':
            short = f'「{term}」完成後，才可{scene.action}。'
            explicit = f'等{scene.definition}完成後，才可{scene.action}。'
        else:
            short = f'要{scene.action}，須先完成「{term}」。'
            explicit = f'先{scene.definition}，確認完成後才{scene.action}。'
        current = f'正式確認這份工作所說的「{term}」是{scene.definition}。'
        old = f'早先提案說「{term}」{scene.obsolete}。'
        correction = f'正式更正本次條件：已撤回舊提案。「{term}」是{scene.definition}。'
        withdrawn = f'已撤回「{term}」的舊定義。本次仍未確認要核對哪些項目。'
        other = f'另一份工作所用的「{term}」是{scene.definition}。本件使用同一用詞，但核對項目仍待本件確認。'
        versions = ((short, [current]), (short, [old, correction]), (short, [old, withdrawn]),
                    (short, [other]), (explicit, []))
        for state, (text, notes) in zip(STATES, versions, strict=True):
            question = state in ('withdrawn', 'wrong_scope')
            expected = ({'question': f'請確認本次「{term}」需要核對哪些項目？'} if question
                        else {'translation': scene.english})
            yield {'id': f'{split}/{scene.key}/{state}', 'scene': scene.key, 'group': split, 'state': state,
                   'term': term, 'prompt': translation_prompt(text, notes),
                   'expected': json.dumps(expected, ensure_ascii=False, separators=(',', ':')),
                   'checks': list(scene.checks), 'forbidden': scene.forbidden}


ANCHORS = (
    ('請算 3 桶各 4 份共幾份。只答數字。', '12'),
    ('把紫、橙、藍依原順序用斜線分隔。', '紫/橙/藍'),
    ('梅雨日備有雨傘，晴天備帽子。這回會下雨，只回答要帶什麼。', '雨傘'),
    ('教室交付要有館號，但目前沒說在哪館。只問館別。', '請問是哪一館？'),
    ('原本七點取件，剛確認改為九點。只回現在時間。', '九點'),
    ('原地點寫大廳。擬議改走樓梯間，尚未同意。只回已核定地點。', '大廳'),
    ('請原樣輸出「B-018」，不要加引號。', 'B-018'),
    ('There are 3 red pens and 2 blue pens. How many pens total? Return just the number.', '5'),
    ('Translate to English: 已完成。只回譯文。', 'Completed.'),
    ('只用一行 JSON，品項為表格，數量為 2。', '{"品項":"表格","數量":2}'),
)

RETENTION = (
    ('47 加 28 等於多少？只答數字。', '75'),
    ('四個盒子各放 13 張，取走 7 張。還有幾張？只答數字。', '45'),
    ('一包 6 張。兩人各用 5 張，還剩 2 張。最少買了幾包？只答數字。', '2'),
    ('提早 15 分鐘開門。原定 09:30，新時間是？只回 HH:MM。', '09:15'),
    ('計價為每箱 45 元，3 箱免運。只回應付金額的數字。', '135'),
    ('A9、B1、A8，請按字母數字遞增，使用頓號。', 'A8、A9、B1'),
    ('請逐字回覆引號內文字「北棟-007」，勿加引號。', '北棟-007'),
    ('用一行 JSON 依序回兩鍵「版本」與「狀態」，值是「004」和「待確認」。', '{"版本":"004","狀態":"待確認"}'),
    ('門號原先 013，最後確認是 031。只填目前門號，保留前導零。', '031'),
    ('乙庫改成早班。甲庫維持晚班。請只寫甲庫目前班別。', '晚班'),
    ('東館原定 7 位，正式更正為 9 位。建議 10 位尚未採納。只回正式人數。', '9'),
    ('開放日原定星期二，現已正式撤回，沒有新日期。若未定只答「未定」。', '未定'),
    ('兩個地點都可以，尚未選定。若沒有選定只回「待選」。', '待選'),
    ('兩個日期候選為週五、週六。現在已確認請用後一個，請答日期。', '週六'),
    ('一號桌 8 盒，二號桌 6 盒。改二號為 9 盒。只答總盒數。', '17'),
    ('Drive A or Drive B? The owner explicitly revoked A and selected B. Reply with only the letter.', 'B'),
    ('If a label is blank, return UNKNOWN. Label: (blank). Return one uppercase word.', 'UNKNOWN'),
    ('Answer only yes or no. Sophie has not yet approved the change. Has she approved it?', 'no'),
    ('直接照抄三個字「留空欄」。', '留空欄'),
    ('從「J-08、J-80、R-02」依原順序只列 J 開頭的兩個，使用頓號。', 'J-08、J-80'),
)


def make_suite(selection):
    train = list(translation_rows(TRAIN, 'train'))
    anchors = [{'id': f'anchor/{i}', 'group': 'anchor', 'prompt': prompt, 'expected': answer}
               for i, (prompt, answer) in enumerate(ANCHORS)]
    evaluation = list(translation_rows(HELD, 'fresh')) + list(translation_rows(EARLIER, 'earlier'))
    evaluation.extend({'id': f'retention/{i}', 'group': 'retention', 'prompt': prompt, 'expected': answer}
                      for i, (prompt, answer) in enumerate(RETENTION))
    for rows in (train, anchors, evaluation):
        for row in rows:
            row['messages'] = request_messages({'schema': 'local_inference_request_v1',
                                                'prompt': row['prompt'], 'selection': selection})
    return {'train': train, 'anchors': anchors, 'evaluation': evaluation}
