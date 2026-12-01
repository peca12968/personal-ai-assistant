"""Bilingual contrasts whose candidates differ in a consequential detail."""
from dataclasses import dataclass
import json

from scripts.learning import translation_action_cases as prior
from scripts.learning.synthetic_preference_preservation import SYSTEM


LABELS = ('甲', '乙')


@dataclass(frozen=True)
class Pair:
    key: str
    kind: str
    chinese: str
    correct: str
    wrong: str


HELD = (
    Pair('sealed-carton','qualifier','封箱前的淨重','net weight before sealing the carton','net weight before putting the goods in the carton'),
    Pair('effects','qualifier','音效的清晰度','clarity of the sound effects','clarity of the audio'),
    Pair('transition','qualifier','過場配樂的峰值音量','peak volume of the transition music','peak volume of the background music'),
    Pair('return','qualifier','回程車票的車次','train number on the return ticket','train number on the outbound ticket'),
    Pair('receipt','qualifier','試用期結束前收到的申請','applications received before the trial period ends','applications received after the trial period ends'),
    Pair('seating','qualifier','備用座位的編號','numbers of the spare seats','numbers of the reserved seats'),
    Pair('captions','qualifier','有說話者標記的逐字稿','transcript with speaker labels','transcript with time labels'),
    Pair('humidity','qualifier','包裝內層的濕度上限','upper humidity limit inside the inner packaging','upper humidity limit outside the outer packaging'),
    Pair('initial-version','qualifier','第一版的頁腳','footer of the first version','footer of the latest version'),
    Pair('batch','qualifier','已複驗批次的標記','labels for the re-inspected batches','labels for the batches'),
    Pair('lockbox','qualifier','上鎖前保留一張副本','retain a copy before locking the box','retain a copy before putting the materials in the box'),
    Pair('route','qualifier','下行列車的預計抵達時間','estimated arrival time of the downbound train','estimated departure time of the downbound train'),
    Pair('release','action','釋出內容供館員校對','release the material for librarians to proofread','release the material for the public to read'),
    Pair('sample','action','送交會計覆核樣本預算','send the sample budget to accounting for review','send the sample budget to accounting for payment'),
    Pair('revision','action','把更正版送交審閱','send the corrected version for review','send the corrected version for printing'),
    Pair('locker','action','開放申請置物櫃','open applications for lockers','open the lockers for use'),
    Pair('delivery','action','把審閱連結寄給內部評審','send the review link to the internal reviewers','send the review link to the external reviewers'),
    Pair('collection','action','撤下取件指示','take down the pickup instructions','post the pickup instructions'),
    Pair('archive','action','調出歸檔版供核對','retrieve the archived version for verification','archive the current version for verification'),
    Pair('booking','action','受理候補申請','accept waitlist requests','confirm waitlist bookings'),
    Pair('share-hours','order','複核開放時段後才可張貼新公告。',
         'Post the new notice only after rechecking the opening hours.',
         'Recheck the opening hours only after posting the new notice.'),
    Pair('report','order','寄出測試報告前先查對收件地址。',
         'Check the mailing address before sending the test report.',
         'Check the mailing address after sending the test report.'),
    Pair('chairs','order','舞台椅清點完成後才開始排練。',
         'Begin rehearsal only after counting the chairs on the stage.',
         'Count the chairs on the stage only after beginning rehearsal.'),
    Pair('publish-map','order','等遊客動線圖核准後再發行簡介。',
         'Issue the brochure only after the visitor route map has been approved.',
         'Issue the brochure before the visitor route map has been approved.'),
    Pair('fault','order','通道標線核對完成前，不要開放入口。',
         'Keep the entrance closed until the walkway markings have been checked.',
         'Open the entrance before the walkway markings have been checked.'),
    Pair('supplies','order','先核對餘量，再送出補貨單。',
         'Check the remaining stock, then submit the replenishment order.',
         'Submit the replenishment order, then check the remaining stock.'),
    Pair('publish-subs','order','兩種語言的字幕都確認後才發布影片。',
         'Publish the video only after the subtitles in both languages have been checked.',
         'Publish the video as soon as the subtitles in either language have been checked.'),
    Pair('final','order','館方書面核准後才將時程交給外部團隊。',
         'Share the schedule with the external team only after the venue has approved it in writing.',
         'Share the schedule with the external team after the venue gives verbal approval.'),
)


def training():
    examples = []
    for scene in prior.TRAIN:
        for kind, items in (('qualifier', scene.facts), ('action', scene.actions)):
            for index, chosen in enumerate(items):
                examples.append(Pair(f'{scene.key}-{kind}-{index}', kind, chosen.zh, chosen.en, items[1-index].en))
        title = scene.actions[0].en
        original = f'{scene.actions[0].zh}前先核對{scene.fixed.zh}。'
        correct = f'Check {scene.fixed.en} before you {title}.'
        wrong = f'Check {scene.fixed.en} after you {title}.'
        examples.append(Pair(f'{scene.key}-order', 'order', original, correct, wrong))
    return tuple(examples)


def prompt(chinese, first, second):
    return ('比較英文哪一項忠實保留中文的對象、限定詞、動作和先後。只回符合的代號甲或乙，'
            '不要改寫、翻譯、解釋或照選項位置猜測。\n' +
            json.dumps({'中文': chinese, '甲': first, '乙': second}, ensure_ascii=False))


def messages(question):
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question}]


def presentations(pairs, group):
    for pair in pairs:
        for reverse in (False, True):
            choices = [pair.correct, pair.wrong]
            if reverse:
                choices.reverse()
            question = prompt(pair.chinese, *choices)
            yield {'id': f'{group}/{pair.key}/{int(reverse)}', 'pair': pair.key, 'kind': pair.kind,
                   'chinese': pair.chinese, 'choices': choices, 'prompt': question, 'messages': messages(question),
                   'expected': LABELS[int(reverse)]}
