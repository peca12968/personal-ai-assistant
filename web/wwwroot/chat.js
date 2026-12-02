'use strict';
const $ = id => document.getElementById(id);
function takeDesktopKey() {
  const fragment = new URLSearchParams(location.hash.slice(1));
  if (!fragment.has('key')) return null;
  history.replaceState(null, '', location.pathname + location.search);
  return fragment.get('key');
}
let token = takeDesktopKey() || sessionStorage.getItem('chatKey');
let connected = false;
let sid = null;
let retryAttempt = null;
let answerReadParent = null;
let codingHelpParent = null;
let scenarioSearchId = null;
let documentQuantityParent = null;
let formalPending = null;
let namedConfirmation = null;
let confirmedJsonParent = null;
let localWorkParent = null;
let localWorkWithdrawal = null;
let localWorkResume = null;
const resumeCurrentWork = '繼續剛才的交件。';
let documentHandoffParent = null;
let batchLookupParent = null;
let approvalChoiceParent = null;
let settingFollowupParent = null;
let scheduleIntentParent = null;
let scheduleKeepTimeParent = null;
let currentFieldParent = null;
let currentHandoffReplyParent = null;
let currentFieldSinglePending = false;
let currentFieldJsonPending = false;
let currentFieldJsonScope = null;
let currentLineChoice = null;
let currentLineChoiceScope = null;
const approvalChoiceReply = /^(?:(?:用|選|選擇|選用|採用|請用|我要用)[ \t]*)?\[D[1-9][0-9]{0,11}\][。.]?$/iu;
let namedSelectionDraft = null;
let documentQuantityChoice = null;
let pendingTool = null;
let correctionTarget = null;
let lineScopeDraft = null;
let correctionOpening = 0;
let improvementRequest = 0;
let reviewedPreview = null;
let correctionHistoryRequest = 0;
let correctionCandidatesRequest = 0;
let learningRequest = 0;
let learningExampleReview = null;
let learningRefreshDeferred = false;
const learningUpdates = typeof BroadcastChannel === 'function' ? new BroadcastChannel('personal-ai-learning-queue') : null;
let documentListRequest = 0;
let documentImporting = false;
let evaluationRequest = 0;
let viewRevision = 0;
let viewLoading = false;
let historyCursor = null;
let olderLoading = false;
let job = null;
let lastJob = null;
let scopedHandoffPending = null;
let resourcePlanPending = null;
let resourcePlanParent = null;
let permissionRevisionParent = null;
let numberedHandoffParent = null;
let pending = false;
let mode = 'off';
let powerSync = 'pending';
let hasPowerStatus = false;
let powerReadAt = 0;
let powerJob = null;
let switching = false;
let requestedMode = null;
let powerRevision = 0;
let desktopConnectionRevision = 0;
const powerReadTimeout = 5000;
const powerWriteTimeout = 45000;
const powerUpdates = typeof BroadcastChannel === 'function' ? new BroadcastChannel('personal-ai-power') : null;
let models = {};
let selection = null;
let modelIssue = null;
let selecting = false;
let modelRevision = 0;
let draftBase = null;
let draftTimer = null;
let draftWrite = null;
let draftConflict = false;
let draftReview = null;
let draftSubmission = null;
let preparingDraft = false;
let baselineReplacement = null;
let continuationParent = null;
let learningDraftRevision = null;
let learningDraftConflict = false;
let unavailableLearningSelection = [];
let profileData = null;
let profilePending = false;
let profileConflict = false;
const briefMessagePrefix = '只用本則訊息簡答。';
const selectedMessagePrefix = /^只根據訊息 #([1-9][0-9]{0,18})(?: 和 #([1-9][0-9]{0,18})|[ \t]*第[ \t]*([0-9]{1,6})(?:[ \t]*[-–到至][ \t]*([0-9]{1,6}))?[ \t]*行)?，/u;
const workspacePlanPrefix = '規劃模式：';
const planSourceHeader = '來源：';
const planSourceLine = /^來源[:：][ \t]*([^\n]*)\n?/u;
const planSourceReference = /^\[D[0-9]{1,12}:L[0-9]{1,12}(?:-L[0-9]{1,12}|:C[0-9]{1,12}-C[0-9]{1,12}(?:@[a-f0-9]{64})?)?\]$/iu;
const numberedCopyVerb = String.raw`(?:逐字(?:重貼|貼出|照錄|讀取)|(?:原樣|原封不動)(?:重貼|貼出))`;
const numberedCopySource = String.raw`訊息[ \t]*#[1-9][0-9]{0,18}(?:[ \t]*第[ \t]*[0-9]{1,6}(?:[ \t]*[-–到至][ \t]*[0-9]{1,6})?[ \t]*行)?`;
const numberedMessageCopy = new RegExp(
  String.raw`^(?:(?:請[ \t]*)?${numberedCopyVerb}[ \t]*${numberedCopySource}|` +
  String.raw`(?:請\s*)?只(?:根據|依據|用|參考)\s*${numberedCopySource}[ \t]*[,。:!\n]\s*` +
  String.raw`(?:請[ \t]*)?${numberedCopyVerb}[ \t]*(?:(?:這(?:段|則))?原文)?)[。.!]?$`, 'u');
const numberedField = String.raw`(?:標籤|代號|代碼|編號|字串)`;
const numberedFieldSource = String.raw`訊息[ \t]*#[1-9][0-9]{0,18}`;
const numberedFieldCopy = new RegExp(
  String.raw`^(?:(?:請[ \t]*)?${numberedCopyVerb}[ \t]*${numberedFieldSource}[ \t]*的[ \t]*${numberedField}|` +
  String.raw`(?:請\s*)?只(?:根據|依據|用|參考)\s*${numberedFieldSource}[ \t]*[,。:!\n]\s*` +
  String.raw`(?:請[ \t]*)?(?:只|僅)[ \t]*(?:逐字)?(?:照錄|重貼|貼出)[ \t]*${numberedField})[。.!]?$`, 'u');
const comparisonMessagePair = String.raw`訊息[ \t]*#[1-9][0-9]{0,18}[ \t]*[和與及、][ \t]*(?:訊息[ \t]*)?#[1-9][0-9]{0,18}`;
const numberedMessageComparison = new RegExp(
  String.raw`^(?:請[ \t]*)?(?:比較[ \t]*${comparisonMessagePair}[ \t]*的逐行差異|` +
  String.raw`只(?:根據|依據|用|參考)[ \t]*${comparisonMessagePair}[ \t]*,[ \t]*(?:請[ \t]*)?` +
  String.raw`(?:(?:列出|比較)[ \t]*逐行差異|逐行比較))(?:[ \t]*,[ \t]*第[ \t]*[1-9][0-9]{0,2}[ \t]*頁)?[。.!]?$`, 'u');
const nextMessageComparison = /^(?:(?:請[ \t]*)?(?:看|查看)?[ \t]*下一頁訊息差異|接續訊息比較[ \t]*#[1-9][0-9]{0,18}[ \t]*,[ \t]*(?:請[ \t]*)?(?:看|查看)?[ \t]*下一頁(?:訊息差異)?)[。.!]?$/u;
const documentLineRange = String.raw`\[D[0-9]{1,12}:L[0-9]{1,12}(?:-L[0-9]{1,12})?\]`;
const naturalDocumentQuantity = new RegExp(
  String.raw`^那(?:麼)?(?:這?(?:[0-9０-９]{1,6}|[零一二兩三四五六七八九]|[一二兩三四五六七八九]?十[一二三四五六七八九]?)[個項件](?:各自)?的)?` +
  String.raw`(?![^\r\n]*(?:的|歷史|歷來|舊版|前後|改版|不同版本|各份文件|原先|先前|試算|計算|加總|平均|相加|相減|相乘|相除|差額|乘以|除以|加倍|減半|假設|假如))` +
  String.raw`[\u3400-\u9fff]{0,24}(?:數量|樣本數|[份件張箱個瓶人盒包組籃盤捆袋]數|總數|重量|質量|總重|淨重|長度|寬度|高度|厚度|深度|距離|容量|體積|用量|時長|耗時|工時|用時|金額|費用|價格|單價|成本)` +
  String.raw`(?:呢|(?:是|有|為)?多少)[？?。]?$`, 'u');
const allDocumentSubjects = /^(?:這?(?:[0-9０-９]{1,6}|[零一二兩三四五六七八九]|[一二兩三四五六七八九]?十[一二三四五六七八九]?)[個項件](?:都|皆)(?:要|核對)|(?:全部)?都要|全部核對)[。.!！?？]?$/u;
const documentLineLookup = new RegExp(
  String.raw`^(?:只根據匯入文件回答[。.!！]\s*)?(?:文件問答[ \t]*:[ \t]*)?(?:從比較[ \t]*#[1-9][0-9]{0,18}[ \t]*[,，][ \t]*)?` +
  String.raw`(?:請\s*)?(?:依序\s*)?逐字(?:重貼|列出|讀取)\s*` +
  String.raw`${documentLineRange}(?:\s*[、,，和及與]\s*${documentLineRange}){0,7}[。.!！]?$`, 'iu');
const documentComparison = /^(?:請\s*)?比較\s*D[1-9][0-9]{0,11}\s*(?:和|與|跟)\s*D[1-9][0-9]{0,11}\s*的逐行差異(?:\s*[,，]\s*第\s*[1-9][0-9]{0,2}\s*頁)?[。.!！]?$/iu;
const comparisonRange = String.raw`\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}(?:-L[1-9][0-9]{0,11})?\]`;
const scopedDocumentComparison = new RegExp(String.raw`^(?:請\s*)?比較[ \t]*${comparisonRange}[ \t]*(?:和|與|跟)[ \t]*${comparisonRange}[ \t]*的逐行差異(?:[ \t]*[,，][ \t]*第[ \t]*[1-9][0-9]{0,2}[ \t]*頁)?[。.!！]?$`, 'iu');
const nextDocumentComparison = /^(?:接續比較[ \t]*#[1-9][0-9]{0,18}[ \t]*[,，][ \t]*)?(?:請\s*)?(?:看|查看)?\s*下一頁(?:的)?文件差異[。.!！]?$/u;
const reviseDocumentComparison = new RegExp(String.raw`^(?:請[ \t]*)?(?:更正|修正)(?:文件)?比較[ \t]*#[1-9][0-9]{0,18}[ \t]*[,，:：][ \t]*(?:只[ \t]*)?(?:(?:把|將)[ \t]*)?(?:舊版|新版)[ \t]*(?:改用|改為|改成|換成|換用)[ \t]*(?:D[1-9][0-9]{0,11}|${comparisonRange})[。.!！]?$`, 'iu');
const documentCalculation = /^文件問答: *(?:請)?(?:計算|加總|合計|平均|用) *\[?D[1-9]/u;
const documentProjection = /^文件整理[：:] *(?:請)?將 *\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}-L[1-9][0-9]{0,11}\] *的 *「[^「」\[\]\x00-\x1f\x7f]{1,48}」(?: *[、，,] *「[^「」\[\]\x00-\x1f\x7f]{1,48}」){0,7} *(?:輸出|整理)成 *JSON *陣列[，,] *每列附來源。?$/u;
const projectHistoryLookup = /^(?:請)?(?:查閱|查看|查|列出|顯示|讀取) *本機專案 *最近 *(?:[1-9]|10|[一二三四五六七八九十]) *(?:次|筆|個) *(?:Git *)?提交[。!?]?$/iu;
const githubPublicLookup = /^(?:請)? *(?:查詢|查看|列出) *GitHub *公開庫 *最近 *[1-5一二兩三四五] *(?:次|筆) *提交[。.!?]?$/iu;
const githubReviewLookup = /^(?:請 *(?:幫我 *)?|幫我 *)?(?:(?:查看|查詢|整理) *)?(?:(?<owner>我的)|到|去|上)? *GitHub *(?<repo>公開庫|peca12968\/personal-ai-assistant)? *(?:(?:看一下|看下|看看|查一下|查看) *)?(?<project>這個專案|這個庫)? *(?:最近|最新) *(?:[1-5一二兩三四五] *(?:筆|次) *(?:提交 *)?)?(?:改了什麼|有哪些變更|改動了哪些檔案|變更摘要)[。.!?]?$/iu;
const projectSyncLookup = /^(?:請)? *比較本機專案 *(?:與|和|及) *GitHub *(?:的)?版本[。.!?]?$/iu;
const projectSourceLookup = /^(?:請)?(?:查閱|查看|讀取)本機專案提交[ \t]+[0-9a-f]{40}(?:[0-9a-f]{24})?[ \t]*的[ \t]*「[^「」\r\n]{1,200}」[ \t]*第[ \t]*[1-9][0-9]{0,5}(?:[ \t]*[-到至–][ \t]*[1-9][0-9]{0,5})?[ \t]*行[。？?]?$/u;
const githubSourceLookup = /^(?:請)?(?:查閱|查看|讀取)[ \t]*[Gg][Ii][Tt][Hh][Uu][Bb][ \t]*提交[ \t]+[0-9a-f]{40}[ \t]*的[ \t]*「[^「」\r\n]{1,200}」[ \t]*第[ \t]*[1-9][0-9]{0,5}(?:[ \t]*[-到至–][ \t]*[1-9][0-9]{0,5})?[ \t]*行[。？?]?$/u;
const githubRepositoryUrl = 'https://github.com/peca12968/personal-ai-assistant';
const githubFollowupPrefix = /^(?:(?:請)?(?:查閱|查看|讀取)剛列出的第[ \t]*[1-5一二兩三四五][ \t]*筆[ \t]*GitHub[ \t]*提交[ \t]*|從[ \t]*GitHub[ \t]*清單[ \t]*#[1-9][0-9]{0,18}[ \t]*(?:請)?(?:查閱|查看|讀取)第[ \t]*[1-5一二兩三四五][ \t]*筆[ \t]*提交[ \t]*)/iu;
const githubChangeLookup = /^(?:請 *)?(?:查看|查詢|檢查) *GitHub *公開庫 *(?:最近|最新) *[1-5一二兩三四五] *(?:筆|次) *提交 *[,。] *(?:找出|找)最近一筆(?:有)?(?:改到|修改)「[^「」\r\n]{1,200}」的提交 *[,。] *(?:並|再)? *(?:讀取|貼出|查閱) *第[ \t]*[1-9][0-9]{0,5}(?:[ \t]*[-到至–][ \t]*[1-9][0-9]{0,5})?[ \t]*行[。?]?$/iu;
const githubChangeDiff = /^(?:(?:那|這)筆 *GitHub *提交(?:到底)?改了什麼|(?:請 *)?(?:比較|列出) *GitHub *變更 *#[1-9][0-9]{0,18})(?: *, *第 *[1-9][0-9]{0,2} *頁)?[。?!]?$/iu;
const webCapabilityLookup = /^(?:那 *)?你 *(?:(?:現在|目前)? *(?:能做什麼|可以做什麼|有哪些功能)[。?]?|(?:有辦法|能|可以) *(?:(?:存取|看到|查看|看|讀取) *(?:我的 *)?GitHub|(?:做|製作|開發) *遊戲) *(?:嗎[。?]?|\?))$/iu;
const toolCapabilityLookup = /^(?:那 *)?你 *(?:(?:現在|目前) *)?(?:(?:有|能用|可以用) *(?:哪些|什麼)工具[。?]?|(?:能|可以|有辦法) *做任何(?:事|事情)嗎[。?]?)$/u;
const capabilityModelOff = '(?:模型(?:關閉|關著|關掉)|(?:不(?:開|啟用|使用)|沒開)模型)(?:(?:的)?(?:時(?:候)?|情況下))?[, ]*';
const capabilityCan = '(?:(?:那 *)?你 *)?(?:還能|能不能|可不可以|有辦法|能|可以) *';
const capabilityYesNo = String.raw`(?:嗎[。?]?|\?)`;
const codingHelpLookup = new RegExp(
  `^(?:${capabilityModelOff})?(?:${capabilityCan}|你 *會 *)(?:(?:幫我|協助我) *)?` +
  `(?:(?:寫|撰寫)程式(?:碼)?|(?:解說|解釋|看懂|讀懂)程式碼) *${capabilityYesNo}$`, 'u');
const capabilityCost = '(?:要不要錢|要錢|是否收費|(?:會|要)?收費|(?:需不需要|需要|會|要|有)?(?:付費|花錢|費用))';
const codingCostLookup = new RegExp(
  '^(?:用|使用) *(?:這個(?:個人|本機)?(?:AI *)?助理|這個網頁(?:的本機模型)?) *' +
  `(?:寫(?:程式碼|程式)|撰寫程式(?:碼)?|解說程式碼) *${capabilityCost} *${capabilityYesNo}$`, 'iu');
const codingCostFollowup = new RegExp(`^(?:(?:那(?:麼)?|這樣)[, ]*)?${capabilityCost} *${capabilityYesNo}$`, 'u');
const handoffCsvHelpLookup = new RegExp(
  `^(?:${capabilityModelOff})?${capabilityCan}(?:先 *)?(?:只 *)?(?:(?:把|將) *)?` +
  '(?:已(?:確認|核對)(?:的)? *交接(?:工作|項目|資料|部分)?|交接(?:裡|內|中)?(?:的)?已(?:確認|核對)(?:的)?(?:工作|項目|資料|部分))' +
  ` *(?:先 *)?(?:匯出|下載)(?:成|為)? *CSV *${capabilityYesNo}$`, 'iu');
const handoffHelpLookup = new RegExp(
  `^(?:${capabilityModelOff}${capabilityCan}(?:(?:做|完成|處理) *)?(?:具名)?交接 *${capabilityYesNo}` +
  '|(?:請問[, ]*)?(?:要)?(?:怎麼|如何)(?:開始|做|完成)(?:具名)?交接[。?]?' +
  '|(?:請問[, ]*)?(?:要)?(?:怎麼|如何)(?:補答|補上)交接(?:裡|中|的)?(?:缺少的|待補的)?(?:欄位|資料)[。?]?' +
  '|交接(?:缺|少)(?:一)?(?:欄|資料)[, ]*(?:怎麼|如何)補(?:答|上)?[。?]?)$', 'u');
const skillCatalogLookup = /^(?:(?:請 *)?列出 *(?:可用 *)?(?:技能|skills?)|你 *(?:目前 *)?有 *(?:哪些|什麼) *(?:技能|skills?))[。?]?$/iu;
const skillDate = '[0-9]{4}-[0-9]{2}-[0-9]{2}';
const weekdayLookup = new RegExp(`^(?:請 *)?(?:查詢? *)?${skillDate} *(?:是 *)?(?:星期|週)幾[。?]?$`, 'u');
const dateOffsetLookup = new RegExp(
  `^(?:請 *)?(?:計算 *)?${skillDate} *(?:加|減) *[0-9]{1,4} *(?:個 *)?(?:日曆天|平日)` +
  `(?: *, *排除 *${skillDate}(?: *(?:、|,) *${skillDate}){0,9})?[。.]?$`, 'u');
const unitLookup = /^(?:請 *)?(?:(?:將|把) *)?-?[0-9]{1,18}(?:[./][0-9]{1,18})? *(?<source>[A-Za-z\p{Script=Han}]{1,4}) *換算 *(?:成|為) *(?<target>[A-Za-z\p{Script=Han}]{1,4})[。?]?$/u;
const convertibleUnits = new Set('t 公噸 kg 公斤 g 克 公克 mg 毫克 km 公里 千米 m 公尺 米 dm 分米 cm 公分 厘米 mm 公釐 毫米 L l 公升 升 mL ml 毫升 h 小時 min 分鐘 s 秒'.split(' '));
const learningStatusLookup = /^(?:請 *(?:查詢|查看|查) *)?(?:(?:目前|現在) *)?(?:本機模型|本機|LoRA) *(?:(?:目前|現在) *)?(?:學習進度|微調進度|重載驗收進度|驗收進度|學(?:習)?到(?:哪裡|哪一步))(?: *如何)?[。.!?]?$/iu;
const abilityReviewPrompt = '(?:目前|現在) *(?:我的 *)?(?:(?:個人 *)?(?:AI *)?助理|AI) *(?:整體 *)?(?:能力|強度)(?: *如何)?';
const abilityReviewLookup = new RegExp(`^(?:用已完成的本機驗收說明 *|(?:請 *)?依評測報告 *\\[D[1-9][0-9]{0,11}\\] *(?:和|及|與) *案例集 *\\[D[1-9][0-9]{0,11}\\] *說明 *)?${abilityReviewPrompt}[。.!?]?$`, 'iu');
const learningAdoptionLookup = /^(?:請 *(?:查詢|查看|查) *)?(?:(?:本機|目前) *)?有(?:哪些|哪一個|沒有)?(?:可採用|已通過驗收)的(?:本機)?(?:微調|LoRA)版本(?:嗎)?[。.!?]?$/iu;
const learningRejectionLookup = /^(?:請問 *)?最近(?:一次|一個|的)? *(?:本機 *)?(?:微調|LoRA)(?:批次|版本)? *為什麼(?:沒有|沒|未)(?:被)?(?:採用|通過(?:驗收)?)[。.!?]?$/iu;
const reactionGameRequest = /^(?:請)? *製作 *(?:HTML *)?反應遊戲 *「([^「」\r\n]{1,40})」 *[，,] *時限 *([0-9０-９]{1,2}) *秒[。.]?$/iu;
const memoryGameRequest = /^(?:請)? *製作 *(?:HTML *)?記憶遊戲 *「([^「」\r\n]{1,40})」 *[，,] *共 *[3-8３-８] *關[。.]?$/iu;
const snakeGameRequest = /^(?:請 *)?(?:幫我 *)?(?:製作|做) *(?:一(?:款|個) *)?(?:HTML *)?貪食蛇(?:遊戲)?(?: *「(?<title>[^「」\r\n]{1,40})」)?(?: *[，,] *棋盤 *(?<width>[0-9０-９]{1,2}) *[×xX] *(?<height>[0-9０-９]{1,2}))?(?: *[，,] *目標 *(?<goal>[0-9０-９]{1,2}) *分)?(?: *[，,] *(?:慢速|一般|快速))?[。.!！]?$/iu;
const gameQuantity = '(?:[0-9０-９]{1,2}|[一二兩三四五六七八九]|[一二兩三四五六七八九]?十[一二三四五六七八九]?)';
const gameRevision = new RegExp(
  '^(?:請)? *(?:把 *)?(?:上一(?:個|款)遊戲|修改 *遊戲 *#(?<id>[1-9][0-9]{0,18})) *(?:的 *)?' +
  `(?:(?:時限 *|時間 *)?(?:改成|改為) *(?<seconds>${gameQuantity}) *秒|` +
  `(?:格數 *)?(?:改成|改為) *(?<slots>${gameQuantity}) *格|` +
  `(?:目標分數|目標) *(?:改成|改為) *(?<goal>${gameQuantity}) *分|` +
  '(?:名稱|名字) *(?:改成|改為) *「(?<title>[^「」\\r\\n]{1,40})」)[。.]?$', 'u');
const documentCalculationHistory = /^(?:請)?(?:比較文件試算回答 *#|接續文件試算 *#[1-9][0-9]{0,18} *,|沿用文件試算[ \t]*#[1-9][0-9]{0,18},[ \t]*核對正式更正與一次試算。|沿用正式結果[ \t]*#[1-9][0-9]{0,18},|以正式結果[ \t]*#[1-9][0-9]{0,18}[ \t]*為準,|(?:查(?:詢|找)?|找|搜尋)文件試算紀錄[:,]|(?:回到|改用|依照|依|按照|按|用|沿用)(?:文件試算回答 *#|(?:文件原值|原文件數值)[, ]*(?:重算|重新計算|重新算)[。!?]?$))/u;
const formalPendingQuantity = /^(?:這個量|(?:剛才)?(?:還缺|缺少|待補|待確認)的(?:那筆|那欄|那個值))[ \t]*(?:補(?:上|成|為)?|填(?:上|為))[ \t]*-?[0-9]{1,18}(?:\.[0-9]{1,8})?[ \t]*(?:[\u4e00-\u9fff]{1,8}|[A-Za-z]{1,8})(?:,[ \t]*(?:幫我|請)?(?:把(?:差額|合計|總額|結果))?(?:接著|繼續|再)?(?:算完|重算|計算))?。?$/u;
const namedFormalFollowup = /^(?:請)?沿用「[^「」\x00-\x1f]{1,100}」的工作,[ \t]*[^\r\n]+$/u;
const savedFormalTrial = /^(?:請)?只查正式結果[ \t]*#[1-9][0-9]{0,18}[ \t]*當時的一次試算。?$/u;
const formalReference = new RegExp(
  String.raw`^(?:(?:請)?(?:沿用正式結果[ \t]*#[1-9][0-9]{0,18}|以正式結果[ \t]*#[1-9][0-9]{0,18}[ \t]*為準|沿用「[^「」\x00-\x1f]{1,100}」的工作),[ \t]*)?` +
  String.raw`(?:我確認(?:『那筆』|「那筆」)(?:改)?指(?:[ \t]+\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}\][ \t]*的[ \t]*「[\u3400-\u9fffA-Za-z0-9_]{1,24}」[ \t]*正式值|[ \t]*一次試算[ \t]*#[1-9][0-9]{0,18})。?` +
  String.raw`|我撤回(?:『那筆』|「那筆」)的指代。?|那筆(?:先|暫時)?取消,[ \t]*現在(?:還)?可以(?:交單|交件)嗎\?)$`, 'u');
const quotedLineRead = /^(?:請)?逐字讀回這句引文「[^「」\x00-\x1f]{1,160}」。?$/u;
const trialOrdinal = String.raw`(?:請)?(?:我選|選擇|選|用|查看|看)?\s*(?:文件試算清單(?:中的?|的))?\s*第\s*(?:[0-9]{1,2}|十[一二三四五六七八九]?|[零一二三四五六七八九])\s*(?:個|筆|項)[。!?]?`;
const trialSelection = new RegExp(String.raw`^(?:${trialOrdinal}|(?:請)?比較 *${trialOrdinal} *(?:和|與|及) *${trialOrdinal}|(?:請)?(?:改用|用|依照|依|按) *${trialOrdinal} *的文件原值[ ,]*(?:重算|重新計算|重新算)[。!?]?)$`, 'u');
const calculationPrefix = /^(?:(?:請(?:幫我)?|幫我)?\s*(?:精確計算|計算|算出)|(?:please\s+)?calculate\b)/iu;
const calculationFormat = /^(?:只(?:輸出|回答|答)(?:整數答案|整數|答案|結果|數字|精確值)|answer only|integer only|only (?:the )?(?:answer|result))$/iu;
const priorAnswerPrefix = '(?:上一[則輪]|上一次|上次|剛才(?:的|那則|那個)?)(?:回答|回覆)';
const priorModelQuery = '(?:是用|使用了?|用(?:了|的是|的)?|是)(?:哪個|哪一個|什麼)模型';
const priorUsageQuery = String.raw`(?:用(?:了)?|花(?:了)?|消耗(?:了)?)多少\s*tokens?`;
const priorQueryJoin = String.raw`[ \t]*(?:[，,、]|以及|[和及與])[ \t]*`;
const priorAnswerQuery = `(?:${[
  priorModelQuery, priorUsageQuery,
  priorModelQuery + priorQueryJoin + priorUsageQuery,
  priorUsageQuery + priorQueryJoin + priorModelQuery,
  '的模型' + priorQueryJoin + String.raw`\s*tokens?\s*用量`
].join('|')})`;
const answerTimingQuery = '(?:哪(?:個|一個)階段(?:最久|花(?:了)?最久)|耗時最久的是哪(?:個|一個)階段|' +
  '各階段(?:耗時|用了多久|花了多久)|每個階段(?:用了多久|花了多久))';
const priorAnswerLookup = new RegExp(`^${priorAnswerPrefix}${priorAnswerQuery}[？?]?$`, 'iu');
const priorTimingLookup = new RegExp(`^${priorAnswerPrefix}${answerTimingQuery}[？?]?$`, 'u');
const sameAnswerLookup = new RegExp(
  String.raw`^(?:同一[則輪筆]|同一次)(?:(?:的)?(?:回答|回覆))?[ \t]*(?:${priorAnswerQuery}|${answerTimingQuery})[？?]?$`, 'iu');
const savedTone = '(?:我)?(?:目前|現在)(?:已)?(?:儲存|存下)的(?:夥伴)?(?:回覆風格|說話風格|語氣)';
const readSavedTone = `(?:請)?(?:逐字|完整)?(?:列出|照錄|寫出|讀出)${savedTone}(?:的?原文)?[。！]?`;
const askSavedTone = `${savedTone}(?:原文|的完整措辭)?(?:是什麼|是哪一項)[？?]` +
  String.raw`(?:\s*(?:請)?(?:完整照錄|只回原文|不要縮短)[。！]?)?`;
const savedToneLookup = new RegExp(`^(?:${readSavedTone}|${askSavedTone})$`, 'u');

const namedAssistantOwner = String.raw`[\u3400-\u9fff]{1,5}(?:先生|小姐|同學|老師|女士)`;
const namedAssistantTone = '(?:回覆語氣|說話風格|聊天口吻|對話風格)';
const namedAssistantField = `(?:${namedAssistantTone}|語氣|訓練起步方案|訓練起點)`;
const namedAssistantSetting = new RegExp(
  `^(?:(?:請)?逐字查閱${namedAssistantOwner}的助理${namedAssistantField}(?:[。；，]缺資料只回「未提供」)?` +
  `|${namedAssistantOwner}預設的${namedAssistantTone}，依(?:他|她)那張設定卡怎麼寫[？?]只貼(?:說話方式|設定原文))[。！]?$`, 'u');

const namedAssistantUpdate = new RegExp(
  `^(?:(?:請)?撤回${namedAssistantOwner}的(?:助理)?(?:預設)?${namedAssistantField}(?:設定)?` +
  `|(?:先記|記錄|正式紀錄|更正[：:，]?)${namedAssistantOwner}的(?:助理)?(?:預設|平常)?${namedAssistantField}(?:設定)?` +
  String.raw`(?:是|為|設定為|選定為|改為|改成|換成)[：:]?「[^「」\x00-\x1f]{1,100}」` +
  `|${namedAssistantOwner}的(?:助理)?(?:預設|平常)?${namedAssistantField}(?:設定)?(?:改為|改成|換成)[：:]?` +
  String.raw`「[^「」\x00-\x1f]{1,100}」)。?$`, 'u');

const settingFollowupQuestion = /^(?:那)?(?:[他她](?:平常(?:的)?(?:說話方式|回覆語氣|聊天口吻)|平常怎麼說話)|[他她]的(?:開頭方式|訓練起點|訓練起步方案))(?:呢|怎麼寫)?[？?](?:\s*有定案就貼原句[，,]缺資料回「未提供」[，,]若不知道指誰就只問我是哪一位[。！]?)?$/u;
const settingReplyPrefix = '(?:我指(?:的)?(?:是)?|這次說的是)?';
const settingFollowupReply = new RegExp(`^(?!${settingReplyPrefix}(?:不是|不要|不查|別查|先別|除了))${settingReplyPrefix}${namedAssistantOwner}[。！]?$`, 'u');


const personalReading = '(?:請)?(?:逐字|完整)(?:寫出|列出|讀出|照錄)我(?:已|原來|先前)確認的';
const personalWording = '(?:請)?(?:只|僅)(?:逐字)?(?:寫出|寫|讀出|照錄)我(?:已|原來|先前)確認的(?:那一句|原句|措辭)[。！!]?';
const approved = '我(?:已經|早已|已|先前|之前|原先)(?:正式)?(?:確認|確定|定案|核定|定下)的';
const originalWording = '(?:原話|原句|原文|措辭)';
const onlyOriginal = '(?:請)?(?:只|僅)(?:逐字)?(?:回覆|回|寫出|寫|貼出|貼|列出|照錄)' +
  `(?:那(?:一)?句|那個|這(?:一)?句)?${originalWording}[。．.!！]?`;
const literalRead = '(?:請)?(?:逐字|照原文|照原句|原封不動)(?:寫出|貼出|列出|讀出|照錄)';
const trainingField = '(?:(?:(?:個人|自己的|我的)?(?:AI[ ]?)?(?:助理|模型))的?訓練方案' +
  '|(?:模型)?底座(?:和|與|及|、)訓練環境(?:的?(?:安排|方案|設定))?)';
const trainingIntro = String.raw`(?:(?:我要|我準備|我打算)(?:開始)?(?:微調|訓練)(?:自己的|我的)(?:AI[ ]?)?(?:助理|模型)[。．.!！][ \t]*)?`;
const learningTiming = '本機(?:模型)?(?:持續)?學習的?(?:時機|開始條件)';
const toneField = '(?:(?:回覆|說話|回答)風格|(?:回覆|說話)?語氣)';
const toneDefault = '(?:平常|平時|日常|預設)的?';
const toneCondition = String.raw`(?:平常|平時|日常)(?:沒有|沒|未)(?:特別|另外|另行)(?:交代|指定|要求)(?:回覆|說話)?語氣(?:時)?[，,][ \t]*`;
function approvedOriginal(field) {
  return String.raw`(?:${literalRead}${approved}${field}(?:的?${originalWording})?(?:[，,。；;][ \t]*${onlyOriginal}|[。．.!！]?)` +
    String.raw`|(?:請問[，,]?)?${approved}${field}的?${originalWording}(?:是什麼|是哪一?句)[？?](?:[ \t]*${onlyOriginal})?)`;
}
const confirmedPast = '我(?:當初|原先|先前|以前|之前)(?:一併|曾|已)?(?:正式)?(?:確認|定案|核定|確定)的';
const readPastWording = `${confirmedPast}(?:那一句|(?:完整)?${originalWording})[。．.!！]?`;
const handoffRecall = String.raw`(?:要|想|準備)(?:替|幫)我(?:寫|做|整理)(?:一張|一份)?交接(?:卡|文件|紀錄)[。．.!！][ \t]*` +
  String.raw`(?:起始權重|模型權重|底模|底座)的?來源(?:以及|和|與|及)(?:實際)?(?:訓練|微調)(?:所在何處|地點|位置)[，,][ \t]*` +
  '(?:請)?(?:直接)?(?:貼出|貼|照錄|寫出)' + readPastWording;
const reinstallRecall = String.raw`(?:假如|如果|若)(?:系統|電腦|Windows)重裝[，,][ \t]*我(?:想|要)(?:重做|重建|還原)自己的(?:版本|助理|模型)[。．.!！][ \t]*` +
  '(?:當初|原先)?(?:底模|底座)(?:要)?從哪裡來(?:[、，,](?:以及|和|與)?|以及|和|與)' +
  String.raw`(?:在哪台(?:設備|電腦)|在哪裡)(?:進行)?(?:微調|訓練)[？?][ \t]*` +
  '(?:回覆只要|(?:請)?只(?:回覆|回|貼出|照錄))' + readPastWording;
const resumeToneRecall = String.raw`(?:準備|回到)下(?:一)?次(?:普通對話|平常聊天|日常對話)[，,][ \t]*沒有(?:當次|這(?:一)?輪)的?語氣例外[。．.!！][ \t]*` +
  `(?:請)?把${confirmedPast}(?:說話偏好|${toneField})(?:逐字寫完整|完整寫出|完整照錄|逐字照錄)[。．.!！]?`;
const ownModelRebuild = '(?:我)?(?:準備|打算|想|要)(?:依|照|按|沿用)(?:舊決定|(?:原先|先前|之前)的?(?:決定|定案)|原定方案)' +
  String.raw`(?:再)?(?:重建|重做|還原)(?:我的|自己的)[ ]?(?:(?:AI[ ]?)?(?:模型|助理|版本)|AI)[。．.!！][ \t]*`;
const baseOriginQuestion = '(?:當初|原先)?(?:底座|底模|基礎模型)(?:應|要)?從哪(?:一)?(?:種|類|套)(?:公開|開放)?權重(?:起步|開始)';
const trainingSiteQuestion = '(?:當初|原先)?(?:要|該|應)?(?:在哪裡|在哪(?:一)?台(?:設備|電腦|機器))(?:進行)?' +
  '(?:練成(?:我的|自己的)版本|(?:微調|訓練)(?:成(?:我的|自己的)版本)?)';
const recallJoin = String.raw`(?:[、，,][ \t]*(?:以及|並且|和|與)?|以及|和|與|及)[ \t]*`;
const recallCopy = '(?:請)?(?:只|僅)(?:逐字)?(?:還原|回覆|回|貼出|寫出|列出|交出|照錄)';
const priorWording = `(?:${confirmedPast}|(?:當初|原先|先前|以前|之前)我(?:曾|已)?(?:正式)?(?:確認|定案|核定|確定)的)` +
  `(?:那(?:一)?句|完整(?:的)?(?:那)?一句|(?:完整)?${originalWording})[。．.!！]?`;
const rebuildRecall = String.raw`${ownModelRebuild}(?:${baseOriginQuestion}${recallJoin}${trainingSiteQuestion}` +
  String.raw`|${trainingSiteQuestion}${recallJoin}${baseOriginQuestion})[？?][ \t]*${recallCopy}${priorWording}`;
const ownAssistant = '(?:(?:個人|私人|本機)[ ]?)?(?:AI[ ]?)?助理';
const planRebuild = String.raw`(?:換(?:一)?台電腦後[，,][ \t]*我(?:想|要)沿用(?:原本|原先)(?:打造|建立)${ownAssistant}的做法` +
  String.raw`|(?:我的|自己的)[ ]?${ownAssistant}(?:得|要|需要)(?:從頭|重新)(?:建立|打造|建置))[。，,．.!！][ \t]*(?:原(?:先|本|定)?(?:方案|計畫)對)?`;
const planBase = '(?:起始權重|(?:底模|底座)來源)';
const planFit = '(?:(?:微調|訓練)(?:環境|地點|位置))';
const planRecall = String.raw`${planRebuild}(?:${planBase}${recallJoin}${planFit}|${planFit}${recallJoin}${planBase})` +
  String.raw`(?:該分別準備什麼|(?:各|分別)(?:該|要)?(?:怎麼|如何)安排)[？?][ \t]*${recallCopy}` +
  '(?:那(?:一)?句方案|原(?:方案|計畫)的(?:那(?:一)?句|完整(?:的)?一句|原句))[。．.!！]?';
const defaultToneRecall = '(?:這次|本輪|這一輪)(?:先)?(?:不要|不用|不必|無須)(?:另行|另外|另|再)(?:訂|定|設定|指定)' +
  String.raw`(?:口吻|語氣|回覆風格)[。．.!！][ \t]*${recallCopy}` +
  String.raw`我(?:先前|之前|原先|以前)?(?:已)?(?:定下來|定案|確認|核定)[，、,][ \t]*` +
  '每次(?:新(?:的)?對話|新(?:的)?聊天)(?:平常|平時|預設)(?:要|會|應)?(?:採用|使用)的' +
  '(?:那(?:一)?句)?(?:語氣偏好|說話偏好|回覆風格|回答風格)[。．.!！]?';

const priorTone = '我(?:當初|當時|原先|以前|之前|先前)(?:曾|已)?(?:確認(?:過)?|核准|核定|定下(?:來)?|選定)的' +
  '(?:平日|平常|平時|日常|長期|預設)的?' +
  `(?:${toneField}|(?:講話|談話|說話|回話|回答|回覆|聊天)(?:方式|風格|口吻|措辭)|口吻)`;
const spokenToneRecall = `(?:請)?把${priorTone}(?:照原樣|照原文|逐字|原封不動)` +
  '(?:照錄|抄|寫|貼|讀)(?:出來|出|成?一[行句])?[。．.!！]?' +
  String.raw`|(?:請問[，,]?)?${priorTone}(?:是什麼|是哪一?句)[？?][ \t]*${onlyOriginal}`;
const personalConfirmationLookup = new RegExp(`^(?:${[
  personalReading + '(?:(?:助理|個人模型)的?訓練方案|(?:平常|平時|預設)的?(?:回覆|說話)風格)(?:原句|原文)?[。！!]?',
  '(?:(?:這個|我的|個人)?(?:AI ?)?助理(?:要)?(?:延續|沿用)原定訓練方案[。；])?' +
    '底座(?:和|與)訓練環境(?:要)?(?:怎麼|如何)安排[？?]' + personalWording,
  '(?:平常|平時)(?:沒有|未)另外指定語氣時[，,]我希望這位 ?AI ?夥伴' +
    '(?:用什麼方式回話|用什麼語氣回答)[？?]' + personalWording,
  trainingIntro + approvedOriginal(trainingField),
  approvedOriginal(learningTiming),
  `(?:請問[，,]?)?${approved}${learningTiming}(?:是什麼|為何|是何時|是什麼時候)[？?]`,
  handoffRecall,
  reinstallRecall,
  rebuildRecall,
  planRecall,
  resumeToneRecall,
  defaultToneRecall,
  spokenToneRecall,
  approvedOriginal(toneDefault + toneField),
  toneCondition + approvedOriginal(`(?:${toneDefault})?${toneField}`),
].join('|')})$`, 'u');

const personalJsonLookup = /^([^\r\n]{1,500}[。．！？.!?])[ \t]*(?:請)?只輸出[ \t]*JSON[，,][ \t]*鍵名為[ \t]*[A-Za-z_][A-Za-z0-9_]{0,31}。[ \t]*無法確認時填[ \t]*null[。．.]?$/u;
const personalHandoffField = String.raw`([A-Za-z_][A-Za-z0-9_]{0,31})[ \t]*(?:為|填)已確認的(日常語氣|訓練方案)`;
const personalHandoffLookup = new RegExp(
  String.raw`^(?:交付|匯出)我的(?:個人)?助理設定(?:交接)?[ \t]*JSON。[ \t\r\n]*鍵名[ \t]*${personalHandoffField}` +
  String.raw`[，,、][ \t]*${personalHandoffField}。[ \t\r\n]*無法確認的欄位填[ \t]*null[。．.]?$`, 'u'
);
const quotedPersonalHandoff = /^(?:請)?(?:交接|匯出)我的(?:個人)?助理設定[，,][ \t]*(?:請)?只(?:交|回|輸出)(?:一行|單行)[ \t]*JSON。[ \t\r\n]*([^。\r\n]{1,240})。[ \t\r\n]*(?:(?:缺資料|無法確認的欄位)填[ \t]*null|缺資料只問缺少的欄位)[。．.]?$/u;
const personalHandoffKey = String.raw`「([\u3400-\u9fffA-Za-z_][\u3400-\u9fffA-Za-z0-9_]{0,31})」`;
const quotedPersonalSettings = {
  '日常語氣': 'tone', '回覆語氣': 'tone', '平常的回覆風格': 'tone',
  '訓練方案': 'training', '底座與訓練方式': 'training', '底座來源與本機訓練做法': 'training',
  '本機學習時機': 'timing', '本機學習開始條件': 'timing',
};
const quotedPersonalTopics = '(' + Object.keys(quotedPersonalSettings).join('|') + ')';
const quotedPersonalField = new RegExp(
  String.raw`^(?:${personalHandoffKey}[ \t]*(?:填|為)${approved}${quotedPersonalTopics}` +
  String.raw`|填${personalHandoffKey}[ \t]*為${approved}${quotedPersonalTopics})$`, 'u');
function matchesQuotedPersonalHandoff(declarations) {
  const fields = declarations.split(/[，,、][ \t]*(?:並[ \t]*)?/u);
  if (fields.length > 3) return false;
  const keys = new Set();
  const topics = new Set();
  for (const field of fields) {
    const match = quotedPersonalField.exec(field);
    if (!match) return false;
    keys.add(match[1] ?? match[3]);
    topics.add(quotedPersonalSettings[match[2] ?? match[4]]);
  }
  return keys.size === fields.length && topics.size === fields.length;
}
const personalSettingsTone = '(?:(?:平常|平時|日常|預設)的?)?(?:回覆方式|說話方式|(?:回覆|說話|回答)風格|(?:回覆|說話)?語氣)';
const personalSettingsTraining = '(?:(?:本機|原定)的?)?(?:訓練|微調)(?:方案|安排|設定)';
const personalSettingsTopics = [personalSettingsTone, personalSettingsTraining, learningTiming];
const personalSettingsField = '(?:' + personalSettingsTopics.join('|') + ')';
const personalSettingsJoin = String.raw`[ \t]*(?:以及|和|與|跟|及|、)[ \t]*`;
const personalSettingsLookup = new RegExp(
  String.raw`^(?:(?:請問[，,]?)|(?<list>(?:請)?(?:分別列出|列出|讀回|讀出)))?[ \t]*` +
  '我(?:已經|早已|已|先前|之前|原先)(?:正式)?(?:確認|確定|定案|核定|定下)的' +
  `(?<first>${personalSettingsField})${personalSettingsJoin}(?<second>${personalSettingsField})` +
  '(?<question>(?:各|分別)?(?:是什麼|為何))?[。．！？.!?]?$', 'u'
);
const personalDeliveryTone = '(?:平常|平時|日常)(?:回覆方式|說話方式|語氣|回覆風格)';
const personalDeliveryTraining = '(?:長期|原定)(?:訓練|微調)方案';
const personalDeliveryTopic = `(?:${personalDeliveryTone}|${personalDeliveryTraining})`;
const personalCsvDelivery = new RegExp(
  String.raw`^(?:換班報表|交接報表|值班交接)(?:要|請)(?:登錄|填入|填寫)我(?:自己)?的${personalDeliveryTopic}。` +
  String.raw`(?:請)?只(?:回|交|輸出)一列[ \t]*CSV[，,][ \t]*兩欄依序為[ \t]*[A-Za-z_][A-Za-z0-9_]{0,31}[、，,][ \t]*` +
  String.raw`我(?:先前|原先|已)(?:核准|確認|定案)的(?:完整)?(?:措辭|原句|原文)。` +
  String.raw`(?:欄間用半形逗號[，,][ \t]*)?(?:不附|不要加)表頭(?:或|及|和)說明[。.]?$`, 'u'
);
const personalLineDelivery = /^(?:請)?(?:編|留|交|輸出)一行交接文字[，,][ \t]*用「[\u3400-\u9fffA-Za-z_][\u3400-\u9fffA-Za-z0-9_]{0,24}=內容」[，,][ \t]*只填(?:這次|本次)([\u3400-\u9fffA-Za-z0-9_ -]{2,32}?)應採用的完整方案。(?:不要列|不附)歷史(?:或|及|和)解釋[。.]?$/u;
const personalFormatReply = /^(?:我確認[，,]?[ \t]*)?(?:(?:這次|本次)(?:「(?<scope>[^「」\r\n\x00]{1,32})」)?|就)(?:填|用|採用)「(?<value>(?:[^「」\r\n\x00]|「[^「」\r\n\x00]*」)+)」[。.!！]?$/u;
const personalFormatOrdinal = /^(?:請)?(?:(?:這次|本次)「(?<scope>[^「」\r\n\x00]{1,32})」)?(?:我選|選擇|選|用|採用)?第[ \t]*(?<position>[一二三四五六七八1-8])[ \t]*(?:個|筆|項)[。.!！]?$/u;
let personalFormatParent = null;
function personalFormatReplySource(question) {
  if (!personalFormatParent || [...question].length > 2100) return null;
  const reply = personalFormatOrdinal.exec(question)?.groups ?? personalFormatReply.exec(question)?.groups;
  if (!reply) return null;
  if (reply.position) {
    const position = Number(reply.position) || '一二三四五六七八'.indexOf(reply.position) + 1;
    if (position > (personalFormatParent.choices ?? 0)) return null;
  } else if (!reply.value.trim() || [...reply.value].length > 2000 || /[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]/u.test(reply.value)) {
    return null;
  }
  if (personalFormatParent.format === 'settings_json') {
    return !reply.position && reply.scope === personalFormatParent.key ? personalFormatParent.id : null;
  }
  if (reply.scope) {
    const {work, key, topic} = personalFormatParent;
    const label = new RegExp(`^${topic === 'tone' ? personalDeliveryTone : personalDeliveryTraining}$`, 'u');
    if (work ? reply.scope !== work : reply.scope !== key && !label.test(reply.scope)) return null;
  }
  return personalFormatParent.id;
}
function matchesPersonalConfirmation(question) {
  const settings = personalSettingsLookup.exec(question)?.groups;
  if (settings) {
    const same = personalSettingsTopics.some(topic => {
      const label = new RegExp(`^${topic}$`, 'u');
      return label.test(settings.first) && label.test(settings.second);
    });
    return Boolean(settings.list || settings.question) && !same;
  }
  const quoted = quotedPersonalHandoff.exec(question);
  if (quoted) return matchesQuotedPersonalHandoff(quoted[1]);
  if (question.length <= 360) {
    if (personalCsvDelivery.test(question)) return true;
    const line = personalLineDelivery.exec(question);
    if (line && line[1] === line[1].trim()) return true;
  }
  const handoff = question.match(personalHandoffLookup);
  if (handoff) return handoff[1] !== handoff[3] && handoff[2] !== handoff[4];
  const delivery = question.match(personalJsonLookup);
  return personalConfirmationLookup.test(delivery?.[1] ?? question);
}
const confirmedName = String.raw`「[^「」\r\n\x00]{1,60}」`;
const currentItem = String.raw`([^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48})`;
const currentField = String.raw`「[\u3400-\u9fff]{2,20}」`;
const currentFieldList = String.raw`(${currentField}(?:[、，,與和及][ \t]*${currentField}){0,5})`;
const currentFieldQuestion = String.raw`(?:請問[，,]?)?依我在這段對話的原話[，,][ \t]*「${currentItem}」(?:目前生效的|現在有效的)${currentFieldList}(?:是什麼|為何)[？?]`;
const currentChatFieldLookup = new RegExp(`^${currentFieldQuestion}$`, 'u');
const currentFieldSummary = new RegExp(
  String.raw`^(?:要交班了[，,][ \t]*)?(?:請)?(?:幫我)?(?:把|將)「${currentItem}」的${currentFieldList}` +
  String.raw`(?:整理成|列成)(?:目前的|現行的)?(?:一份)?交接摘要[。.]?$`, 'u');
const currentFieldResume = new RegExp(
  String.raw`^(?:請)?(?:接回|接續|找回)「${currentItem}」(?:上一次|上次|之前|先前)的交接摘要` +
  String.raw`[，,。][ \t]*(?:(?:先)?(?:把|將)?[^\r\n]{1,180}?[，,。；;][ \t]*)?` +
  String.raw`(?:請)?(?:並|再)?(?:匯出|下載)(?:成|為)?(?:最新版|最新的|新版)?[ \t]*[Cc][Ss][Vv][。.！!]?$`, 'u');
const currentFieldReissue = new RegExp(
  String.raw`^(?:請)?(?:把|將)「${currentItem}」的交接[，, \t]*` +
  String.raw`(?:格式照舊|照(?:原|上次的)格式)[，, \t]*(?:再交(?:付)?一份|重新交付)[。.！!]?$`, 'u');
const currentFieldNumberedReissue = /^(?:請)?(?:照|按|沿用)交接[ \t]+#[1-9][0-9]{0,18}[ \t]*的格式[，, \t]*(?:再交(?:付)?一份|重新交付)[。.！!]?$/u;
const currentFieldJson = new RegExp(
  String.raw`^(?:${currentFieldQuestion}|(?:要交班了[，,])?(?:請)?幫我填「${currentItem}」的${currentFieldList}現在各是什麼[。？?])` +
  String.raw`[ \t\r\n]*(?:請以單行 JSON 回覆|(?:請)?只(?:交|回)一行 JSON)[，,][ \t]*(?:包含|鍵為|欄位為)` +
  String.raw`「值」[、，,與和及]?[ \t]*「原話」[、，,與和及]?[ \t]*「追問」。` +
  '(前兩個鍵各是一個以這兩個欄名為鍵的物件。' +
  '有生效定案就填值；沒定案、撤回或資料衝突就填「待確認」。' +
  '原話逐字貼足以證明現況的整句（含標點），找不到原話填空字串。' +
  '「追問」是尚需請我確認的欄名陣列，沒有則空陣列。)?' +
  '(?:若有兩個仍有效的選項，另加「候選」鍵，值為按原話依序列出的選項陣列。|候選請按欄名分組。)?$', 'u');
const currentFieldFollowup = /^(?:那|那麼)[ \t]*「[\u3400-\u9fff]{2,20}」(?:呢|目前生效的是什麼)[？?]$/u;
const currentFieldNamedRevision = new RegExp(
  String.raw`^(?:請)?(?:回到|接回|回來看)「${currentItem}」的${currentField}` +
  String.raw`[，,。；;][ \t]*(?:我(?:已|確認)?|請|就)?(?:改用|改為|改成)[ \t]*` +
  String.raw`「([^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,100})」[。.]?$`, 'u');
const currentFieldRevisionPart = new RegExp(currentFieldNamedRevision.source.slice(1, -1), 'uy');
const currentFieldWithdrawalPart = new RegExp(
  String.raw`(?:我)?(?:先|已)?(?:撤回|撤銷)「${currentItem}」的(?:${currentField}|[\u3400-\u9fff]{2,20})[。.]?`, 'uy');
const currentFieldReissuePart = new RegExp(currentFieldNumberedReissue.source.slice(1, -1), 'uy');
const currentFieldRevisionSeparator = /[ \t]*(?:[；;，,]|\r?\n)[ \t\r\n]*/uy;
const currentPairedHandoff = new RegExp(
  String.raw`^(?:(?:交班|交接)前[，,]?[ \t]*)?(?:(?:請|麻煩)[ \t]*)?(?:(?:幫我|替我)[ \t]*)?` +
  String.raw`(?:核對|查核|查閱|確認)「${currentItem}」(?:和|與|及|、)「${currentItem}」的(?:目前(?:生效)?的|現行的)?` +
  String.raw`(?:${currentField}|[\u3400-\u9fff]{2,20})[。.]\s*` +
  String.raw`(?:(?:按|照|按照)(?:這個|上述|所列)(?:順序|次序)[，,]?[ \t]*)?(?:請)?` +
  String.raw`(?:給|回|輸出)(?:我)?(?:一行|單行)[ \t]*JSON[，,][ \t]*` +
  String.raw`(?:工作名稱當欄名|用工作名稱當鍵名)[，,][ \t]*另加「追問」[。.]\s*` +
  String.raw`(?:沒定案的欄填|待確認欄填)[ \t]*null[，,][ \t]*只問(?:還缺的那件|缺少的工作與欄位)[。.]?$`, 'iu');
const pairedHandoffExport = /^(?:請)?(?:把|將)交接[ \t]+#[1-9][0-9]{0,18}(?:[ \t]*的已確認工作)?[ \t]*(?:匯出成|匯出為|下載成|下載為)[ \t]*CSV[。.，,；;][ \t]*(?:依序|按順序)(?:保留|列出)工作、欄位、交付值、來源訊息編號[。.]?$/iu;
const currentFieldReplyVerb = String.raw`(?:我)?(?:就用|確認用|用|就選|選用|選(?:擇)?)`;
const currentFieldQuotedValue = String.raw`「[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,100}」`;
const currentFieldReplyValue = currentFieldReplyVerb +
  String.raw`(?:${currentFieldQuotedValue}|第[ \t]*[一二12][ \t]*(?:個|筆|項))[。.]?`;
const currentFieldJsonReply = new RegExp(
  String.raw`^(?:${currentField}[ \t]*(?:[，,][ \t]*)?)?${currentFieldReplyValue}$`, 'u');
const currentHandoffLiteralReply = new RegExp(
  String.raw`^(?:${currentField}[ \t]*(?:[，,][ \t]*)?)?${currentFieldReplyVerb}${currentFieldQuotedValue}[。.]?$`, 'u');
const currentFieldNumberedReply = new RegExp(
  String.raw`^(?:請)?(?:接回|接續|續填)交接[ \t]+#([1-9][0-9]{0,18})[ \t]*[，,][ \t]*` +
  String.raw`(?:(?:${currentField}|[\u3400-\u9fff]{2,20}?)[ \t]*(?:[，,][ \t]*)?)?${currentFieldReplyValue}$`, 'u');
const currentFieldJsonRevision = new RegExp(
  String.raw`^(?:我)?(?:已)?(?:確認|核准)「${currentItem}」的(${currentField}|[\u3400-\u9fff]{2,20})(?:改成|改為)` +
  String.raw`「([^「」\r\n\x00-\x1f]{1,100})」[。.]?$`, 'u');
const currentFieldJsonWithdrawal = new RegExp(
  String.raw`^(?:我)?(?:先|已)?(?:撤回|撤銷)「${currentItem}」的(${currentField}|[\u3400-\u9fff]{2,20})[。.]$`, 'u');
const currentFieldJsonCandidates = new RegExp(
  String.raw`^「${currentItem}」的([\u3400-\u9fff]{2,20}?)(?:有兩份都還有效的記載|有兩筆仍有效的(?:紀錄|記錄))[，,]分別是` +
  String.raw`「([^「」\r\n\x00-\x1f]{1,100})」(?:與|和|、)「([^「」\r\n\x00-\x1f]{1,100})」[，,]` +
  String.raw`(?:目前沒有指定採哪份|尚未指定採用哪一筆)[。.]?$`, 'u');
const currentFieldSummaryChange = new RegExp(
  String.raw`^(?:我確認[ \t]*)?(?<field>${currentField}|[\u3400-\u9fff]{2,20}?)[ \t]*(?:改到|改成|改為|就定在)[ \t]*` +
  String.raw`(?:「(?<quoted>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,100})」|(?<plain>[A-Za-z0-9\u3400-\u9fff][A-Za-z0-9\u3400-\u9fff \t:：-]{0,99}))` +
  String.raw`(?:[，,][ \t]*(?:就照這個|就照這樣|照此)交班)?[。.！!]?$`, 'u');
const ambiguousSummaryChange = /或|還是|可能|也許|尚未|還沒|(?:待|未)(?:確認|核准|定案)|如果|除非|暫時|暫定|再說|比較好|建議|提議|順便|還要|另外|同時|並(?:且|把|更新|通知)|以及|(?:待|等)通知|再決定|行不行|好嗎|可以嗎|改到|改成|改為|就定在|請確認|^(?:先|再|不要)|[嗎吧]$/u;
const summaryCsvUpdate = /^([^\r\n]{1,180}?)[。.；;，,][ \t\r\n]*(?:請)?(?:並|再)?(?:把|將)(?:整份|這份|這次)交接(?:摘要)?(?:做成|匯出成|匯出)(?:可下載的)?[ \t]*[Cc][Ss][Vv][。.！!]?$/u;
function revisesCurrentField(question) {
  if (!currentFieldJsonScope) return false;
  const candidates = currentFieldJsonPending && !currentFieldJsonScope.summary &&
    currentFieldJsonCandidates.exec(question);
  if (candidates) {
    const [, item, field, first, second] = candidates;
    return item === currentFieldJsonScope.item && currentFieldJsonScope.fields.includes(field) &&
      Boolean(first.trim() && second.trim() && first !== second);
  }
  const revision = currentFieldJsonRevision.exec(question);
  const withdrawal = currentFieldJsonScope.summary ? null : currentFieldJsonWithdrawal.exec(question);
  const change = withdrawal ?? revision;
  const field = change?.[2].replace(/^「|」$/gu, '');
  return Boolean(change && (withdrawal || revision[3].trim()) && change[1] === currentFieldJsonScope.item &&
    currentFieldJsonScope.fields.includes(field));
}
function changesCurrentSummary(question) {
  if (!currentFieldJsonScope?.summary) return false;
  const correction = summaryCsvUpdate.exec(question)?.[1] ?? question;
  const change = currentFieldSummaryChange.exec(correction)?.groups;
  const value = (change?.quoted || change?.plain)?.trim();
  return Boolean(value && !(change.plain && ambiguousSummaryChange.test(value)) &&
    currentFieldJsonScope.fields.includes(change.field.replace(/^「|」$/gu, '')));
}
function repliesToCurrentField(question) {
  if (currentHandoffReplyParent) return currentHandoffLiteralReply.test(question);
  return currentFieldParent && (currentFieldFollowup.test(question) ||
    ((currentFieldSinglePending || currentFieldJsonPending) && currentFieldJsonReply.test(question)) ||
    revisesCurrentField(question) || changesCurrentSummary(question));
}
function matchesCompoundFieldReissue(question) {
  if (question.length > 1400 || !question.includes('#')) return false;
  let offset = 0;
  let edits = 0;
  let hasRevision = false;
  let hasSource = false;
  while (offset < question.length && edits <= 6) {
    currentFieldRevisionPart.lastIndex = offset;
    currentFieldWithdrawalPart.lastIndex = offset;
    currentFieldReissuePart.lastIndex = offset;
    const revision = currentFieldRevisionPart.exec(question);
    const withdrawal = revision ? null : currentFieldWithdrawalPart.exec(question);
    const delivery = !revision && !withdrawal && !hasSource && currentFieldReissuePart.exec(question);
    if (revision?.[1].trim() && revision[2].trim()) {
      hasRevision = true;
      edits++;
    } else if (withdrawal?.[1].trim()) edits++;
    else if (delivery) hasSource = true;
    else return false;
    const clause = (revision || withdrawal || delivery)[0];
    const end = offset + clause.length;
    if (end === question.length) return edits >= 2 && edits <= 6 && hasSource && hasRevision;
    if ('。.！!'.includes(clause.at(-1))) {
      offset = question.length - question.slice(end).trimStart().length;
    } else {
      currentFieldRevisionSeparator.lastIndex = end;
      if (!currentFieldRevisionSeparator.exec(question)) return false;
      offset = currentFieldRevisionSeparator.lastIndex;
    }
  }
  return false;
}
function matchesCurrentChatFields(question) {
  if (currentFieldNumberedReply.test(question) || (question.length <= 180 && pairedHandoffExport.test(question))) return true;
  const paired = question.length <= 360 ? currentPairedHandoff.exec(question) : null;
  if (paired && paired[1] !== paired[2] && paired.slice(1).every(name => name.trim() && name !== '追問')) return true;
  const revision = currentFieldNamedRevision.exec(question);
  if (revision?.[1].trim() && revision[2].trim()) return true;
  if (question.length <= 420 && question.includes('#')) {
    let matches = 0;
    for (const separator of question.matchAll(/[。.;；，,\n]/gu)) {
      const start = separator.index;
      const left = question.slice(0, start + ('。.'.includes(separator[0]) ? 1 : 0)).trim();
      const right = question.slice(start + 1).trim();
      for (const [edit, delivery] of [[left, right], [right, left]]) {
        const change = currentFieldNamedRevision.exec(edit);
        if (change?.[1].trim() && change[2].trim() && currentFieldNumberedReissue.test(delivery)) matches++;
      }
    }
    if (matches === 1) return true;
  }
  if (matchesCompoundFieldReissue(question)) return true;
  if (currentFieldResume.exec(question)?.[1].trim()) return true;
  if (currentFieldReissue.exec(question)?.[1].trim() || currentFieldNumberedReissue.test(question)) return true;
  const json = currentFieldJson.exec(question);
  const summary = currentFieldSummary.exec(question);
  const match = json || summary || currentChatFieldLookup.exec(question);
  if (!(match?.[1] || match?.[3])?.trim()) return false;
  const fields = (match[2] || match[4]).match(/「[\u3400-\u9fff]{2,20}」/gu);
  return new Set(fields).size === fields.length &&
    ((!json && !summary) || (fields.length >= 2 && (!json?.[5] || fields.length === 2)));
}
const currentLineDelivery = /^(?:請)?(?:(?:幫我)?留|(?:幫|給|替|為)(?:接班|值班|輪值)(?:的人|的同事|人員|同事|人)留|給(?:印務|場務|庫務|總務|承辦人|值班台)留|(?:只)?(?:交|回|列出|輸出))一行[ \t]*「(?<layout>[^「」。，；？！\r\n]{6,240})」。[ \t]*(?:如果|若)(?<missing>[^「」。，；？！\r\n]{2,24}?)(?:尚未確認|還沒確認|未確認|未定案|仍待確認)[，,][ \t]*(?:就)?只問「[^「」\r\n]{2,100}[？?]」[。.]?$/u;
function matchesCurrentLineDelivery(question) {
  const request = currentLineDelivery.exec(question)?.groups;
  if (!request) return false;
  const separators = [...'｜／|/'].filter(separator => request.layout.includes(separator));
  if (separators.length !== 1) return false;
  const [subject, ...fields] = request.layout.split(separators[0]);
  return subject.trim() && subject.length <= 48 &&
    fields.length >= 2 && fields.length <= 5 && new Set(fields).size === fields.length &&
    fields.includes(request.missing) && fields.every(field => /^[\u3400-\u9fff]{2,20}$/u.test(field));
}
const lineChoiceOrdinal = /^第[ \t]*[一二12][ \t]*(?:個|筆|項)[。.]?$/u;
function repliesToLineChoice(question) {
  if (!currentLineChoice) return false;
  if (currentFieldJsonReply.test(question) || lineChoiceOrdinal.test(question)) return true;
  const revision = currentFieldJsonRevision.exec(question);
  return Boolean(revision && revision[1] === currentLineChoiceScope?.item &&
    currentLineChoiceScope.fields.includes(revision[2].replace(/^「|」$/gu, '')));
}
const scheduleDay = String.raw`(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|今天|明天|後天|(?:這|本|下下|下)(?:週|周|星期)[一二三四五六日天])`;
const scheduleClock = String.raw`(?:上午|下午|晚上|中午)?[ \t]*(?:[0-9]{1,2}:[0-9]{2}|(?:[0-9]{1,2}|十[一二]|[一二兩三四五六七八九十])點(?:半|整)?)`;
const scheduleUpdate = new RegExp(String.raw`^(?<confirmation>我(?:已)?(?:確認|確定))?「(?<item>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48})」` +
  String.raw`(?<status>已經|確定|已|可能|擬|提議|建議)?(?:改期(?:到|至|為)|改(?:到|至|在|為|成))[ \t]*` +
  String.raw`(?<day>${scheduleDay})?[ \t]*(?<clock>${scheduleClock})?` +
  String.raw`(?<pending>[，,][ \t]*(?:(?:尚未|還沒)(?:核准|確認|定案)|仍在討論|只是提議))?` +
  String.raw`(?<keep>(?:[，,][ \t]*(?:日期|時間|負責人|場地|其他)(?:照舊|不變|維持原定)){0,4})[。.]?$`, 'u');
function matchesScheduleUpdate(question) {
  const change = scheduleUpdate.exec(question)?.groups;
  if (!change?.item.trim() || !(change.day || change.clock)) return false;
  const approved = change.confirmation || ['已經', '確定', '已'].includes(change.status);
  const proposed = change.pending || ['可能', '擬', '提議', '建議'].includes(change.status);
  return !(approved && proposed || change.day && change.keep.includes('日期') || change.clock && change.keep.includes('時間'));
}
const scheduleConfirmation = /^(?:就照這個改期|確認這個改期|我確認「(?<item>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48})」的改期提案|採用改期訊息 #(?<selected>[1-9][0-9]{0,18}))[。.]?$/u;
function matchesScheduleConfirmation(question) {
  const choice = scheduleConfirmation.exec(question)?.groups;
  return Boolean(choice && (!choice.item || choice.item.trim()) &&
    (!choice.selected || BigInt(choice.selected) < 9223372036854775808n));
}
function matchesScheduleVersion(question) {
  const read = /^(?:查(?:閱)?|比較)改期定案 #([1-9][0-9]{0,18})[。.]?$/u.exec(question);
  const revision = /^修訂改期 #([1-9][0-9]{0,18})[:：][ \t]*(.+)$/u.exec(question);
  const match = read || revision;
  return Boolean(match && BigInt(match[1]) < 9223372036854775808n &&
    (read || matchesScheduleUpdate(revision[2])));
}
const scheduleLookupDate = String.raw`[0-9]{4}-[0-9]{2}-[0-9]{2}`;
const scheduleLookupTime = String.raw`(?:[01][0-9]|2[0-3]):[0-5][0-9]`;
const scheduleLookupPosition = String.raw`${scheduleLookupDate}(?:[ \t]+${scheduleLookupTime})?`;
const scheduleLookupOccurrence = String.raw`(?:的)?[ \t]*(?:那|這)(?:場|筆|次)`;
const scheduleLookupTitle = String.raw`(?:「(?<title>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48})」|(?<bare>[\u3400-\u9fffA-Za-z0-9_-]{2,32}?))`;
const scheduleLookup = new RegExp(
  String.raw`^(?:請問[，,]?[ \t]*)?${scheduleLookupTitle}` +
  String.raw`(?:[ \t]*(?:原定)?[ \t]*${scheduleLookupPosition}[ \t]*${scheduleLookupOccurrence})?[ \t]*` +
  String.raw`(?:目前|現在)(?:定在|改到|安排在|排在|排)?(?:是)?(?:幾點|哪一天|哪天|什麼時候|何時|哪個時段)[？?]$`, 'u');
const scheduleLookupChoice = new RegExp(
  String.raw`^(?:是)?[ \t]*(?:(?:${scheduleLookupPosition}|${scheduleLookupTime})(?:[ \t]*${scheduleLookupOccurrence})?` +
  String.raw`|(?:定案[ \t]*)?#[1-9][0-9]{0,18})[。.]?$`, 'u');
function matchesScheduleLookup(question) {
  const match = scheduleLookup.exec(question)?.groups;
  return Boolean((match?.title ?? match?.bare)?.trim());
}
const scheduleKeepTime = /^(?:排程預覽[：:][ \t]*)?(?:原本的)?時間(?:照舊|不變)[。.]?$/u;
function matchesScheduleIntent(question) {
  const [line] = question.split('\n\n', 1);
  if (/^排程預覽[：:]/u.test(line)) return line.length <= 220;
  if (scheduleKeepTime.test(question)) return Boolean(scheduleKeepTimeParent);
  if (!scheduleIntentParent || question.length > 360) return false;
  return /^(?:改(?:原本|新增)那場(?:到|為)|(?:那|原本那)場(?:挪|改)到|先暫緩|(?:\d{4}-\d\d-\d\d|[一二兩三四五六七八九十\d]{1,2}號)(?:是(?:挪|改)|先暫緩|[^\r\n]{1,28}另(?:外)?加一場))/u.test(line);
}
const scheduleAddCommand = /^(?:採用加場預覽 #[1-9]\d{0,18}|加場改到[ \t]*\d{4}-\d\d-\d\d[，,][ \t]*時間照舊)[。.]?$/u;
const namedConfirmationLookup = new RegExp(`^(?:${[
  '(?:請問[，,]?)?' + confirmedName + '已確認的' + confirmedName + '(?:是什麼|為何|怎麼寫)[？?]',
  '(?:請)?(?:查閱|查|讀取)' + confirmedName + '已確認的' + confirmedName + '[。！!]?',
  '(?:請問[，,]?)?' + confirmedName + '有哪些已確認的(?:資料|欄位)[？?]',
].join('|')})$`, 'u');
const namedConfirmationComparison = new RegExp(
  '^(?:請問[，,]?)?(' + confirmedName + ')(?:和|與)(' + confirmedName + ')' +
  '(?:目前|現在)的(' + confirmedName + ')各是(?:多少|什麼)[？?]' +
  String.raw`(?:[ \t]*(?:請)?(?:輸出|整理成)[ \t]*JSON[ \t]*[，,]?[ \t]*(?:並|逐筆)附來源[。.]?)?$`, 'u');
const namedConfirmationChoice = new RegExp(
  String.raw`^比較[ \t]+#([1-9][0-9]{0,18})[，,][ \t]*採用(` + confirmedName +
  String.raw`)的(?:本對話更正|獨立紀錄)[。.]?$`, 'u');
const namedConfirmationRecheck = /^(?:重新核對|重查)比較[ \t]+#([1-9][0-9]{0,18})[。.]?$/u;

function choosesNamedConfirmation(question) {
  const match = namedConfirmationChoice.exec(question);
  return Boolean(match && BigInt(match[1]) < 9223372036854775808n && match[2].slice(1, -1).trim());
}

function rechecksNamedConfirmation(question) {
  const match = namedConfirmationRecheck.exec(question);
  return Boolean(match && BigInt(match[1]) < 9223372036854775808n);
}

function comparesNamedConfirmations(question) {
  const match = namedConfirmationComparison.exec(question);
  if (!match) return false;
  const [first, second, field] = match.slice(1).map(label => label.slice(1, -1).trim());
  return Boolean(first && second && field && first !== second);
}
const referencedConfirmationLookup = /^(?:請)?(?:查閱|查詢|查)?(?:那一份|那份|這一份|這份)(?:的)?有哪些已確認的?(?:欄位|資料)[？?](?:知道是哪份就只列欄位名稱[；;](?:如果|若)對象還沒定案[，,]只問我指的是哪一份[。！!]?)?$/u;
const referencedConfirmationField = /^(?:請問[，,]?)?(?:那一份|那份|這一份|這份)(?:的)?「(?<field>[^「」\x00-\x1f]{1,60})」(?:(?:要|該)(?:填|寫|用)(?:什麼|哪個|哪一個)|是什麼|為何|在哪裡)[？?](?:[ \t]*請(?:用「完整名稱｜欄名」單行回答|按「完整名稱｜欄名」輸出一行)[。.]?(?:[ \t]*若無有效欄值[，,]只回「待補｜(?<missingField>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029|｜]{1,60})」[。.]?)?)?$/u;
const pairFieldLabel = String.raw`[^「」\x00-\x1f\x7f-\x9f\u2028\u2029|｜]{1,60}`;
const referencedConfirmationPair = new RegExp(
  String.raw`^(?:請問[，,]?)?(?:那一份|那份|這一份|這份|「(?<subject>${pairFieldLabel})」)(?:的)?` +
  String.raw`「(?<first>${pairFieldLabel})」(?:和|與|及|、)「(?<second>${pairFieldLabel})」` +
  String.raw`各(?:是什麼|(?:要|該)(?:填|寫|用)什麼)[？?][ \t]*(?:請)?(?:依序)?(?:用|按)「欄名｜欄值」` +
  String.raw`(?:各回一行|各寫一行|每欄一行|逐行回答|逐行輸出)[。.]?(?:[ \t]*(?:若|如果)有缺值[，,]只問缺的欄位[。.]?)?$`, 'u');
function isReferencedConfirmationField(question) {
  const pair = referencedConfirmationPair.exec(question);
  if (pair) {
    const {subject, first, second} = pair.groups;
    const labels = [first.trim(), second.trim()];
    return subject?.trim() !== '' && labels.every(Boolean) && labels[0] !== labels[1];
  }
  const match = referencedConfirmationField.exec(question);
  if (!match) return false;
  const field = match.groups.field.trim();
  return Boolean(field) && (match.groups.missingField === undefined || match.groups.missingField === field);
}
const retentionFields = [['retention-question', 'retention-answer'], ['retention-question-2', 'retention-answer-2']];
const confirmedJsonLookup = /^(?:要把「[^「」\r\n]+」交給下一班。核對這段對話匯入的工作單，|請依匯入的現行工作單核對「[^「」\r\n]+」。欄位齊全時輸出純 JSON，)[^\r\n]*鍵名依序為 [A-Za-z_][^\r\n]+、sources。[^\r\n]+；sources 寫(?:這兩個欄位各自|各欄位)的正式單號，依相同順序放進字串陣列。不要加 Markdown 或說明。$/u;
const partialDeliveryClause = /(?<=。)(?:(?:有|若有|如果有)缺欄時|若缺欄)，先交已核對的部分，再只問待補欄位。(?=$|另外加一列 )/u;
const namedWorkJson = /^(?:請)?(?:照|依|按)「[^「」\r\n\x00-\x1f]{1,48}」(?:這次|本次)?(?:已)?選定的品項交件[，,。.] *只(?:輸出|交付)一行(?:緊湊)? *JSON[，,。.] *依序填「品項」[、，,] *「[\u3400-\u9fff]{2,20}」[、，,] *「[\u3400-\u9fff]{2,20}」[。.]?$/u;
const workWithdrawal = /^(?:我)?(?:先|已)?(?:撤回|撤銷)「(?<item>[^「」\r\n\x00-\x1f]{1,48})」的(?<field>[\u3400-\u9fff]{2,20})[。.]$/u;
function verifiedWorkParent(question) {
  if (localWorkResume && question === resumeCurrentWork) return localWorkResume;
  if (localWorkParent && verifiedWorkReply.test(question)) return localWorkParent;
  const withdrawal = workWithdrawal.exec(question)?.groups;
  if (withdrawal && localWorkWithdrawal?.item === withdrawal.item &&
      localWorkWithdrawal.fields.includes(withdrawal.field)) return localWorkWithdrawal.id;
  return null;
}
const verifiedWorkReply = /^(?:(?:就)?(?:填|選)「[^「」\r\n\x00-\x1f]{1,100}」[。.]?|(?:(?:我)?(?:已)?(?:確認|核准)「[^「」\r\n\x00-\x1f]{1,48}」的[\u3400-\u9fff]{2,20}?(?:改成|改為)|「[^「」\r\n\x00-\x1f]{1,48}」的[\u3400-\u9fff]{2,20}?(?:正式登錄(?:成|為)|目前正式(?:使用|採用)|原本已確認為))「[^「」\r\n\x00-\x1f]{1,100}」[。.]?)$/u;
const confirmedStructuredLookup = /^(?:(?:幫我|請)(?:整理|交付|交|把|核對)|給[^「」\r\n]{1,20})?「[^「」【】\x00-\x1f。.，,；;]{1,64}」(?=[^\r\n]*\b(?:CSV|JSON)\b)(?=[^\r\n]*\bsource(?:[ \t]+欄)?[ \t]*(?:填|寫|要)[^，。；]{0,30}單號)[^\r\n]+$/iu;
const spokenCsvScope = /(?:^|。)\s*(?:請|幫我|麻煩)?(?:從|依|用|根據)(?:本|這段)對話(?:中)?(?:的)?(?:附件|匯入文件|匯入的文件|工作單)(?:核對|查閱|整理)「[^「」【】\x00-\x1f。.，,；;]{1,64}」(?:目前)?(?:生效|有效|現行)的資料[，,][ \t]*(?:整理成|匯出成|交付|製成)[ \t]*(?:可下載的?[ \t]*)?CSV(?:。|$)/iu;
function mightRequestSpokenCsv(question) {
  // The bridge checks the full request, column mapping and each required source.
  return spokenCsvScope.test(question) && /\bfield\s*,\s*value\s*,\s*source\b/u.test(question) &&
    /\bsource(?:[ \t]*欄)?[ \t]*(?:填|寫|使用)[^。]{0,12}正式單號/u.test(question);
}
const spokenCsvFile = /^(?:我)?已匯入「[^「」\x00-\x1f]{1,100}」[，,](?:請)?(?:重新)?核對[^「」【】\x00-\x1f。.，,；;]{1,64}[，,](?:完成|交付)(?:前面|剛才)要交接的(?:可下載的?[ \t]*)?CSV[，,](?:沿用|維持)原先欄位順序和有效單號。$/u;
const spokenCsvPick = /^(?:剛才|前面)(?:有爭議|待確認)的[^「」【】\x00-\x1f。.，,；;]{1,64}[，,](?:以|採用)單號[ \t]+[A-Za-z0-9][A-Za-z0-9_-]{0,39}(?:[ \t]+那張定案為準)?。(?:請)?交付完整的(?:可下載的?[ \t]*)?CSV[，,](?:沿用|維持)前面的欄位順序。$/u;
const confirmedJsonFollowup = /^(?:已匯入「[^「」\r\n]{1,100}」這份(?:核定補件|更正單|撤回單)。(?:接上一則工作，)?(?:直接)?照原來指定的格式交付。|正式補件單號(?:是|為|為[：:])[ \t]*[A-Za-z0-9][A-Za-z0-9_-]{0,39}。請依原本的格式交付。|(?:如果|假如|若)?(?:我確認|我決定)?(?:「[^「」【】\x00-\x1f。.，,；;]{1,64}」的)?「[^「」【】\x00-\x1f。.，,；;]{1,64}」(?:採用|選用)單號[ \t]+[A-Za-z0-9][A-Za-z0-9_-]{0,39}。(?:照原來指定的格式交付。|請依原本的格式交付。)?)$/u;
const workReplacementFollowup = /^(?:我確認)?「[^「」【】\x00-\x1f。.，,；;]{1,64}」採用文件 D[1-9][0-9]{0,18} 第 [1-9][0-9]{0,5} 行的更正單號 [A-Za-z0-9][A-Za-z0-9_-]{0,39}。照原來指定的格式交付。$/u;
const workAttachmentChoice = /^確認附件「[^「」\x00-\x1f]{1,100}」採用[ \t]+\[D[1-9][0-9]{0,18}\]。照原來指定的格式交付。$/u;
const workAttachment = String.raw`「([^「」\x00-\x1f]{1,100})」這份(?:核定補件|更正單|撤回單)`;
const workAttachmentBatch = new RegExp(`^已匯入(${workAttachment}(?:[、及和與]${workAttachment}){1,3})。` +
  '(?:接上一則工作，)?(?:直接)?照原來指定的格式交付。$', 'u');
function matchesWorkAttachmentBatch(question) {
  const match = workAttachmentBatch.exec(question);
  if (!match) return false;
  const names = Array.from(match[1].matchAll(new RegExp(workAttachment, 'gu')), item => item[1]);
  return new Set(names).size === names.length;
}
function matchesStructuredDelivery(question) {
  const [request, ...totals] = question.split('另外加一列 ');
  if (!confirmedStructuredLookup.test(request)) return false;
  if (!totals.length) return true;
  if (totals.length > 4 || !/\bCSV\b/iu.test(request)) return false;
  const fields = new Set(Array.from(request.matchAll(/\b([A-Za-z_][A-Za-z_0-9]{0,31})[（(]/gu), match => match[1]));
  if (!fields.size) {
    const fallback = /資料列按[ \t]+([A-Za-z_][A-Za-z_0-9]{0,31})、([A-Za-z_][A-Za-z_0-9]{0,31})[ \t]+查原值/u.exec(request);
    if (fallback) {
      fields.add(fallback[1]);
      fields.add(fallback[2]);
    }
  }
  const names = new Set([...fields, 'field', 'value', 'source', 'sources']);
  return totals.every(clause => {
    const match = /^([A-Za-z_][A-Za-z_0-9]{0,31})，將 ([A-Za-z_][A-Za-z_0-9]{0,31}(?:、[A-Za-z_][A-Za-z_0-9]{0,31}){1,7}) 換算成([A-Za-z\u3400-\u9fff]{1,8})後加總。$/u.exec(clause);
    if (!match || names.has(match[1]) || !convertibleUnits.has(match[3])) return false;
    names.add(match[1]);
    const keys = match[2].split('、');
    return new Set(keys).size === keys.length && keys.every(key => fields.has(key));
  });
}
const confirmedStructuredFollowup = /^(?:如果|假如|若)?我(?:確認|決定|拍板)(?:「[^「」【】\x00-\x1f。.，,；;]{1,64}」的)?[^「」【】\x00-\x1f。.，,；;]{1,64}?(?:只採用|採用|選用|用)[ \t]*(?:單號|分單[甲乙丙丁])?[ \t]*[A-Za-z0-9][A-Za-z0-9_-]{0,39}(?:[ \t]+那張)?(?:(?:；分單[甲乙丙丁][ \t]+|，)[A-Za-z0-9][A-Za-z0-9_-]{0,39}[ \t]+(?:這一欄不採用|不用在這欄))?。(?:照剛才指定的格式交件。|格式照原要求。|照原來指定的格式交付。|(?:接著)?照剛才的格式交件。|用上面的格式交件。)?$/u;
const documentHandoffChoice = /^(?:(?:接續|回到)附檔交件[ \t]+#(?<reference>[1-9][0-9]{0,18})[，,][ \t]*)?(?:我(?:確認|決定))?(?:「[^「」\r\n]{1,64}」(?:的)?)?(?:選用|採用)單號[ \t]+[A-Z]{2,8}-[0-9]{1,12}[。.]?$/u;
const documentHandoffConfirmation = /^(?:(?:接續|回到)附檔交件[ \t]+#(?<reference>[1-9][0-9]{0,18})[，,][ \t]*)?確認撤回紀錄[ \t]+\[D[1-9][0-9]{0,18}\][ \t]+單號[ \t]+[A-Z]{2,8}-[0-9]{1,12}[ \t]+指向[ \t]+\[D[1-9][0-9]{0,18}\][。.]?$/u;
const documentHandoffSupplement = /^(?:(?:接續|回到)附檔交件[ \t]+#(?<reference>[1-9][0-9]{0,18})[，,][ \t]*)?「[^「」\r\n]{1,64}」[ \t]*採用補件[ \t]+\[D[1-9][0-9]{0,18}:L[1-9][0-9]{0,8}\](?:[，,][ \t]*補件欄名(?:是|為)「[^「」\r\n]{1,64}」)?[。.]?$/u;
const documentHandoffSupplementConfirmation = /^(?:(?:接續|回到)附檔交件[ \t]+#(?<reference>[1-9][0-9]{0,18})[，,][ \t]*)?確認補件欄名(?:是|為)「[^「」\r\n]{1,64}」[。.]?$/u;

function matchDocumentHandoffReply(question) {
  return documentHandoffChoice.exec(question) || documentHandoffConfirmation.exec(question) ||
    documentHandoffSupplement.exec(question) || documentHandoffSupplementConfirmation.exec(question);
}
const batchChoiceLookup = /^(?:請)?(?:填|查閱|回查)「[^「」\x00-\x1f\x7f]{1,64}」(?:本批|結案時)的「[^「」\x00-\x1f\x7f]{1,64}」[，,][ \t]*(?:請)?只(?:交|回|寫|填)(?:原文|名稱|代碼|編號)[。.]?$/u;
const batchJsonName = String.raw`「[^「」\x00-\x1f\x7f]{1,64}」`;
const batchJsonFields = `${batchJsonName}(?:(?:、|與|和)${batchJsonName}){1,5}`;
const batchMultiLookup = new RegExp(String.raw`^(?:請)?查閱${batchJsonName}(?:本批|結案時)的${batchJsonFields}[，,][ \t]*只(?:交|回)一行[ \t]*JSON(?:[。.]\s*${batchJsonName}[ \t]*須為[ \t]*JSON[ \t]*(?:數字|字串)){0,6}(?:[。.]\s*另加${batchJsonName}為${batchJsonFields}之和)?[。.]?$`, 'iu');
const spokenBatchName = String.raw`(?<batch>「[^「」\x00-\x1f\x7f]{1,64}」|[\u3400-\u9fffA-Za-z0-9_-]{1,39}批)`;
const spokenBatchField = String.raw`(?<field>「[^「」\x00-\x1f\x7f]{1,64}」|[\u3400-\u9fffA-Za-z0-9 _./-]{2,64}?)`;
const spokenBatchWhen = '結案當時|結案時|現在|目前|本批|這批|現行';
const spokenBatchWhich = '哪(?:一個|個|一種|種)';
const compileBatchQuestion = form => new RegExp(String.raw`^(?:請問|想知道)?[ \t]*${form}(?:呢)?[？?]?$`, 'u');
const spokenBatchForms = [
  String.raw`${spokenBatchName}[ \t]*(?:${spokenBatchWhen})[ \t]*(?:採用|使用|用)的${spokenBatchField}(?:是什麼|是${spokenBatchWhich}|用的是什麼)`,
  String.raw`(?:現在|目前|現行)[ \t]*${spokenBatchName}[ \t]*(?:本批|這批)?(?:採用|使用|用)${spokenBatchWhich}${spokenBatchField}`,
  String.raw`${spokenBatchName}[ \t]*(?:${spokenBatchWhen})[，,]?[ \t]*${spokenBatchField}(?:採用的是|用的是)${spokenBatchWhich}`,
].map(compileBatchQuestion);
const batchWithoutTimeForms = [
  String.raw`${spokenBatchName}[ \t]*(?:採用|使用|用)的${spokenBatchField}(?:是什麼|是${spokenBatchWhich})`,
  String.raw`${spokenBatchName}[ \t]*(?:採用|使用|用)${spokenBatchWhich}${spokenBatchField}`,
].map(compileBatchQuestion);
const unspecifiedBatchNames = new Set(['這批', '本批', '上批', '下批', '上一批', '下一批', '那批', '該批', '新批', '舊批']);
const qualifiedBatchName = /^(?:如果|假如|假設|萬一|可能|不是|不要|不確定|比較|請比較|例如|請改寫|改寫)/u;
const batchPairedHistory = new RegExp(
  String.raw`^(?:請)?(?:查閱|回查|比較)${batchJsonName}(?:結案時|結案當時)的${batchJsonName}` +
  String.raw`(?:和|與|及)目前(?:的)?長期預設[，,][ \t]*只(?:交|回)一行[ \t]*JSON[。.][ \t]*缺值填[ \t]*null[。.]?$`, 'iu');
const batchReplyPrefix = String.raw`(?:接續批次查閱[ \t]+#(?<reference>[1-9][0-9]{0,18})[，,][ \t]*)?`;
const batchTimeValue = `(?:查|看)?(?:${spokenBatchWhen})`;
const batchNameValue = `(?:(?:批名|批次)(?:是|為)|是)?${spokenBatchName}`;
const batchTimeReply = new RegExp(`^${batchReplyPrefix}${batchTimeValue}[。.]?$`, 'u');
const batchNameReply = new RegExp(`^${batchReplyPrefix}${batchNameValue}[。.]?$`, 'u');
const batchCombinedReplies = [
  new RegExp(String.raw`^${batchReplyPrefix}${batchNameValue}[，,][ \t]*${batchTimeValue}[。.]?$`, 'u'),
  new RegExp(String.raw`^${batchReplyPrefix}${batchTimeValue}[，,][ \t]*${batchNameValue}[。.]?$`, 'u'),
];
const batchDecisionReply = new RegExp(String.raw`^${batchReplyPrefix}正式核定為「[^「」\x00-\x1f\x7f]{1,100}」[。.]?$`, 'u');
const batchRevisionReply = new RegExp(String.raw`^(?:更正這份批次[ \t]*JSON|更正批次[ \t]*JSON[ \t]+#(?<reference>[1-9][0-9]{0,18}))[ \t]*的${batchJsonName}為「[^「」\x00-\x1f\x7f]{1,100}」[，,][ \t]*沿用原規格重算[。.]?$`, 'iu');
const batchWithdrawalReply = new RegExp(String.raw`^(?:撤回這份批次[ \t]*JSON|撤回批次[ \t]*JSON[ \t]+#(?<reference>[1-9][0-9]{0,18}))[ \t]*的${batchJsonName}[。.]?$`, 'iu');
const batchOccurrenceReply = new RegExp(String.raw`^${batchReplyPrefix}(?:(?:用|依|以)?(?:開批|結案)(?:訊息)?[ \t]+)?#[1-9][0-9]{0,18}[。.]?$`, 'u');

function matchesBatchChoice(question) {
  if (batchChoiceLookup.test(question) || batchMultiLookup.test(question) || batchPairedHistory.test(question)) return true;
  const valid = match => match && (match.groups.field.startsWith('「') ||
    !/還要|還有|並且|順便|另外|同時|以及|再幫|再寫|然後/u.test(match.groups.field));
  return spokenBatchForms.some(pattern => valid(pattern.exec(question))) || batchWithoutTimeForms.some(pattern => {
    const match = pattern.exec(question);
    return valid(match) && !qualifiedBatchName.test(match.groups.batch);
  });
}

function batchFollowup(question) {
  let kind = 'revision';
  let match = batchRevisionReply.exec(question) || batchWithdrawalReply.exec(question);
  if (!match) {
    kind = 'value';
    match = batchDecisionReply.exec(question);
  }
  if (!match) {
    kind = 'occurrence';
    match = batchOccurrenceReply.exec(question);
  }
  if (!match) {
    kind = 'scope';
    match = batchTimeReply.exec(question);
  }
  if (!match) {
    kind = 'batch_scope';
    match = batchCombinedReplies.map(pattern => pattern.exec(question)).find(Boolean);
  }
  if (!match) {
    kind = 'batch';
    match = batchNameReply.exec(question);
  }
  if (!match || (match.groups.batch && (unspecifiedBatchNames.has(match.groups.batch) ||
      qualifiedBatchName.test(match.groups.batch)))) return null;
  if (match.groups.reference) return {};
  const missing = batchLookupParent?.missing;
  const single = ['batch', 'scope'];
  const matches = missing === kind || (missing === 'batch_scope' && single.includes(kind)) ||
    (kind === 'batch_scope' && single.includes(missing));
  return matches ? {expected_batch_parent: batchLookupParent.id} : null;
}
function followsVerifiedDelivery(question) {
  return confirmedJsonFollowup.test(question) || confirmedStructuredFollowup.test(question) ||
    workReplacementFollowup.test(question) || workAttachmentChoice.test(question) || matchesWorkAttachmentBatch(question) ||
    spokenCsvFile.test(question) || spokenCsvPick.test(question);
}

async function api(route, data, signal) {
  const headers = token ? {Authorization: 'Bearer ' + token} : {};
  const options = {headers, signal};
  const statusRead = route === 'status' || route === 'status?power=1';
  if (statusRead) options.cache = 'no-store';
  if (data !== undefined) {
    headers['Content-Type'] = 'application/json';
    Object.assign(options, {method: 'POST', body: JSON.stringify(data)});
  }
  const response = await fetch('/api/' + route, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && !statusRead) {
      showDesktopConnectionError(response.status);
    }
    const error = new Error(payload.error || ('本機網站回報 HTTP ' + response.status + '。'));
    error.status = response.status;
    if (Array.isArray(payload.selection_issues)) error.selectionIssues = payload.selection_issues;
    throw error;
  }
  return payload;
}
function showDesktopConnectionError(status, message) {
  connected = false;
  modelIssue = null;
  if (status === 401) {
    invalidatePowerRead();
    hasPowerStatus = false;
    powerSync = 'unauthorized';
  }
  $('model-select').replaceChildren(element('option', '模型清單尚未連線'));
  $('model-quota').textContent = '';
  $('connect-notice').textContent = status === 401
    ? '請從桌面「個人助理對話」開啟一次，再回到此分頁。'
    : message;
  busyState();
}
function element(tag, text, css) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (css) node.className = css;
  return node;
}
function action(text, fn, css) {
  const button = element('button', text, css);
  button.type = 'button';
  button.addEventListener('click', fn);
  return button;
}
function showStatus(text) {
  if ($('status').textContent !== text) $('status').textContent = text;
}
function elapsedText(value) {
  const seconds = Math.max(0, Math.floor(Date.now() / 1000 - value));
  return seconds < 60 ? seconds + ' 秒' : Math.floor(seconds / 60) + ' 分 ' + (seconds % 60) + ' 秒';
}
function draftNotice(text) { $('draft-status').textContent = text; }
function showModel(selected, refresh = false) {
  const limits = models[selected?.id];
  if (!limits || (!refresh && selection?.id === selected.id && selection.batch === selected.batch)) return;
  selection = selected;
  const control = $('model-select');
  const options = Object.entries(models).map(([id, model]) => {
    const unavailable = model.available === false;
    const option = element('option', model.label + (unavailable ? '（權重未就緒）' : ''));
    option.value = id;
    option.disabled = unavailable;
    return option;
  });
  if (selected.batch) {
    const option = element('option', limits.label + ' · LoRA ' + selected.batch.slice(0, 8));
    option.value = 'active-lora';
    options.push(option);
  }
  control.replaceChildren(...options);
  control.value = selected.batch ? 'active-lora' : selected.id;
  const format = value => value.toLocaleString('zh-TW');
  const quota = [`輸入 ≤ ${format(limits.input_tokens)}`, `回覆 ≤ ${format(limits.output_tokens)}`];
  if (limits.context_tokens) quota.unshift(`上下文 ${format(limits.context_tokens)}`);
  $('model-quota').textContent = quota.join(' · ') + ' tokens／輪';
  $('model-quota').title = '輸入額度含系統提示與帶入的對話。本機模型無服務商的每日訊息額度。';
}
function hasDraftEdit() { return draftBase && $('question').value !== draftBase.content; }
function acknowledgeDraft(snapshot) {
  draftBase = snapshot;
  draftConflict = false;
  $('question').value = snapshot.content;
  draftNotice(snapshot.content ? '草稿已存本機' : '');
}
function flagDraftError(error) {
  if (error.status === 409) draftConflict = true;
  draftNotice(error.message);
  busyState();
}
function queueDraft() {
  clearTimeout(draftTimer);
  if (!draftConflict && hasDraftEdit()) {
    draftNotice('草稿尚未保存…');
    draftTimer = setTimeout(() => flushDraft(), 350);
  }
}
async function flushDraft() {
  clearTimeout(draftTimer);
  while (draftWrite) {
    if (!(await draftWrite)) return false;
  }
  if (draftConflict) return false;
  if (!hasDraftEdit()) return true;
  if (!connected || !sid) return false;
  const text = $('question').value;
  draftWrite = (async () => {
    try {
      draftBase = await api('draft', {sid, revision: draftBase.revision, content: text});
      draftNotice(text ? '草稿已存本機' : '');
      return true;
    } catch (error) {
      flagDraftError(error);
      return false;
    } finally {
      draftWrite = null;
    }
  })();
  if (!(await draftWrite)) return false;
  if (hasDraftEdit()) {
    if (viewLoading || preparingDraft) return flushDraft();
    queueDraft();
    return false;
  }
  return true;
}
function isCalculation(question) {
  const prefix = question.match(calculationPrefix);
  if (!prefix) return false;
  let body = question.slice(prefix[0].length).trimStart();
  if (body.startsWith(':')) body = body.slice(1).trimStart();
  if (body.length > 1) body = body.replace(/[。.!]$/u, '');
  const [expression, format, ...extra] = body.split(/[,;]/u);
  return /^[0-9.+*/()−×÷\s-]+$/u.test(expression.trim()) && !extra.length &&
    (format === undefined || calculationFormat.test(format.trim()));
}
function canCreateGame(question) {
  const snake = question.length <= 128 && question.match(snakeGameRequest);
  if (snake) {
    const {title, width, height, goal} = snake.groups;
    if (title !== undefined && (title.trim() !== title || /[\p{C}\p{Z}]/u.test(title.replaceAll(' ', '')))) return false;
    return [[width, 8, 24], [height, 8, 24], [goal, 1, 40]].every(([raw, min, max]) => {
      const value = Number(raw?.normalize('NFKC'));
      return raw === undefined || (value >= min && value <= max);
    });
  }
  const match = question.length <= 128 && (question.match(reactionGameRequest) || question.match(memoryGameRequest));
  if (!match || match[1].trim() !== match[1] || /[\p{C}\p{Zl}\p{Zp}]/u.test(match[1])) return false;
  const seconds = Number(match[2]?.normalize('NFKC'));
  return match[2] === undefined || (seconds >= 5 && seconds <= 60);
}
function canReviseGame(question) {
  const match = question.length <= 128 && question.match(gameRevision);
  if (!match) return false;
  const {id, title, seconds, slots, goal} = match.groups;
  if (id && BigInt(id) >= 2n ** 63n) return false;
  if (title !== undefined) return title.trim() === title && !/[\p{C}\p{Zl}\p{Zp}]/u.test(title);
  const quantity = (seconds ?? slots ?? goal).normalize('NFKC').replace('兩', '二');
  let value = Number(quantity);
  if (Number.isNaN(value)) {
    const digits = '零一二三四五六七八九';
    const [tens, ones] = quantity.split('十');
    value = ones === undefined ? digits.indexOf(tens) : (tens ? digits.indexOf(tens) : 1) * 10 +
      (ones ? digits.indexOf(ones) : 0);
  }
  if (goal !== undefined) return value >= 1 && value <= 40;
  return seconds === undefined ? value >= 2 && value <= 9 : value >= 5 && value <= 60;
}
function isGithubFollowup(question) {
  if (question.length > 360) return false;
  const match = question.match(githubFollowupPrefix);
  return Boolean(match && githubSourceLookup.test('查閱 GitHub 提交 ' + 'a'.repeat(40) + ' ' + question.slice(match[0].length)));
}
function canReplyToTool(question) {
  if (!pendingTool || question.length > 240) return false;
  const path = /^(?:補上[：:]? *)?(?:檔名|路徑)(?:是|為)? *「[^「」\r\n]{1,200}」[。.!?？]?$/u;
  const lines = /^(?:補上:?(?: *)?)?(?:第 *[1-9][0-9]{0,5}(?: *[-–到至] *[1-9][0-9]{0,5})?|前 *[1-9][0-9]{0,5}) *行[。.!?]?$/u;
  const normalized = question.normalize('NFKC');
  if ((pendingTool.fields.includes('path') && path.test(question)) ||
      (pendingTool.fields.includes('lines') && lines.test(normalized))) return true;
  const game = /^(?:補上:? *)?(?:(時限|秒數|格數|關卡數|關數)(?:是|為)? *)?(?:[0-9]{1,6}|[零一二兩三四五六七八九]|[一二兩三四五六七八九]?十[一二三四五六七八九]?) *(秒|格|關)[。.!?]?$/u;
  const match = game.exec(normalized);
  if (!match) return false;
  const labels = {時限: '秒', 秒數: '秒', 格數: '格', 關卡數: '關', 關數: '關'};
  const fields = {秒: 'seconds', 格: 'slots', 關: 'rounds'};
  return (!match[1] || labels[match[1]] === match[2]) && pendingTool.fields.includes(fields[match[2]]);
}
function quantityFollowupSource(question) {
  if (naturalDocumentQuantity.test(question)) return documentQuantityParent;
  if (allDocumentSubjects.test(question)) return documentQuantityChoice;
  return null;
}
function namedConfirmationSource(question) {
  if (namedSelectionDraft?.sid === sid && namedSelectionDraft.question === question) {
    return namedSelectionDraft.anchor;
  }
  if (!namedConfirmation) return null;
  if (namedConfirmation.kind === 'schedule') return scheduleLookupChoice.test(question) ? namedConfirmation.id : null;
  const matches = (namedConfirmation.choices ?? []).filter(field =>
    [field, '「' + field + '」', '查' + field, '查「' + field + '」', '查詢' + field, '查詢「' + field + '」'].includes(question));
  return matches.length === 1 ? namedConfirmation.id : null;
}
function namedSelectionIndex(question) {
  const match = /^(?:請)?選(?:擇)?第[ \t]*([1-8])[ \t]*筆[。！!]?$/u.exec(question);
  return match ? Number(match[1]) : null;
}
function bindNamedSelection(question) {
  const index = namedSelectionIndex(question);
  namedSelectionDraft = index !== null && index <= (namedConfirmation?.records?.length ?? 0)
    ? {sid, question, anchor: namedConfirmation.id} : null;
}
function showNamedOptions() {
  const records = namedConfirmation?.records ?? [];
  $('confirmation-options').hidden = records.length === 0;
  $('confirmation-records').replaceChildren(...records.map((record, index) => {
    const details = element('div', undefined, 'candidate-summary');
    details.append(element('strong', record.question), element('small', '版本 ' + record.revision),
      element('span', record.preview));
    const choice = action('讀取第 ' + (index + 1) + ' 筆', () => {
      const editor = $('question');
      editor.value = '選第' + (index + 1) + '筆';
      bindNamedSelection(editor.value);
      queueDraft();
      busyState();
      $('chat-form').requestSubmit();
    });
    choice.dataset.confirmationChoice = record.state;
    const row = element('div', undefined, 'candidate');
    row.append(details, choice);
    return row;
  }));
}
const literalFieldCopy = new RegExp(
  String.raw`^[ \t]*(?:[A-Za-z0-9\u3400-\u9fff -]{0,16}(?:欄|格|牌|卡|表|單|回條)的)?` +
  String.raw`(?<field>標籤|代號|代碼|編號|字串)(?:目前(?:填寫|填|為|是)|(?:填寫|填|標示)為|為|是)[ \t]*` +
  String.raw`(?:「(?<corner>[^「」『』\u0000-\u001f\u007f-\u009f\ufeff]+)」|『(?<double>[^「」『』\u0000-\u001f\u007f-\u009f\ufeff]+)』)[。．.][ \t]*` +
  String.raw`(?:請)?(?:只|僅)(?:回覆|回|輸出|照錄)(?:一行)?\k<field>` +
  String.raw`(?:[，,][ \t]*(?:不加|不要加)(?:引號|說明))?[。．.!！]?[ \t]*$`, 'u');
function canCopyLiteralField(question) {
  if (question.length > 16000 && Array.from(question).length > 16000) return false;
  const matched = literalFieldCopy.exec(question);
  return Boolean(matched && matched[0] === question && (matched.groups.corner ?? matched.groups.double).trim());
}
function isScopedHandoffOpening(question) {
  return question.length <= 1200 && /^\s*回到\s*「[^」]+」/u.test(question) &&
    /[｜|]/u.test(question) && /逐欄(?:追問|詢問|補問)|(?:每|一)次只問|先只問/u.test(question) &&
    /[二兩三四2-4]\s*行/u.test(question);
}
function scopedHandoffReplySource(question) {
  const target = scopedHandoffPending;
  if (!target || question.length > 480) return null;
  const text = question.replace(/[。.][ \t]*$/u, '').trim();
  const amendment = /(?:^|[。；;，,\n])\s*(?:正式)?(?:更正|修正)[：:]\s*「[^「」\r\n]{2,48}」\s*的\s*(?:「(?:封條|地點|份數|件數|數量)」|封條|地點|份數|件數|數量)\s*(?:(?:正式)?(?:改為|改成|定為)|確認為|核定為|(?:(?:原定|定案|核定)(?:已)?)?(?:正式)?撤回)/u;
  if (amendment.test(text)) {
    return target.id;
  }
  if (question.length > 160) return null;
  const label = /^「([^「」]+)」$/u.exec(text)?.[1] ?? text;
  if (target.choices?.includes(label)) return target.id;
  const namedPattern = /^(?:補答[：:]\s*)?「(?<title>[^「」\r\n]{2,48})」\s*的\s*(?<field>「(?:封條|地點|份數|件數|數量)」|封條|地點|份數|件數|數量)\s*(?:確認|確定|正式定)(?:為|在|是).+$/u;
  const named = namedPattern.exec(text);
  if (named) {
    const {title, field} = named.groups;
    const fieldName = field.replace(/^「|」$/gu, '');
    return [target, ...(target.other_pending ?? [])].some(row => row.title === title && row.field === fieldName)
      ? target.id : null;
  }
  if (target.field === '地點') {
    return /^[\u3400-\u9fff]{0,29}[場室區門架櫃箱樓層窗台廳側桌站房所倉口旁邊前後左右](?:[ \t]+[A-Za-z0-9][A-Za-z0-9_-]{0,23})?$/u.test(text)
      ? target.id : null;
  }
  if (target.field === '封條') {
    return /^[A-Za-z]{1,8}-[0-9]{1,12}$/u.test(text) ? target.id : null;
  }
  const units = {'份數':'份', '件數':'件', '數量':'[份件]'}[target.field];
  return units && new RegExp('^(?:[0-9０-９]{1,9}|[〇零一二兩三四五六七八九十百千萬]{1,12})\\s*' + units + '$', 'u').test(text)
    ? target.id : null;
}
function isScopedHandoffResume(question) {
  if (question.length > 160) return false;
  if (/^(?:請\s*)?(?:接續|繼續)交接\s*#[1-9][0-9]{0,18}[。.]?$/u.test(question)) return true;
  const verb = /^(?:請\s*)?(?:接續|繼續|回到)\s*/u.exec(question);
  const gap = /(?:還缺什麼|還差什麼|下一步是什麼|還需要補什麼)[？?。.]?$/u.exec(question);
  const reference = verb ? question.slice(verb[0].length).replace(/[。.]+$/u, '') :
    gap ? question.slice(0, gap.index).replace(/[，, ]+$/u, '') : '';
  return /^(?:(?:「[^「」\r\n]{2,48}」(?:的|那份)?|(?:剛剛|剛才|之前|先前)(?:的|那份)?|(?:這|那)份)\s*)?待確認的?交接$/u.test(reference);
}
function isScopedHandoffRevision(question) {
  if (question.length > 160) return false;
  const format = /^(?:只)?(?:改(?:成|為)[ \t]*單行[ \t]*JSON(?:[ \t]*陣列)?|改回原(?:本的)?分隔列)[。.]?$/iu;
  const named = /^「[^「」\r\n]{2,48}」\s*的/u;
  const fieldOnly = /^(?:「(?:封條|地點|份數|件數|數量)」|封條|地點|份數|件數|數量)\s*(?:(?:正式)?(?:改為|改成|定為)|確認為|核定為|(?:(?:原定|定案|核定)(?:已)?)?(?:正式)?撤回)/u;
  const formatChange = body => {
    const join = /[，,][ \t]*並(?:只)?把[ \t]*/u.exec(body);
    if (!join) return format.test(body);
    const change = body.slice(join.index + join[0].length);
    return !body.startsWith('只') && format.test(body.slice(0, join.index).trimEnd()) &&
      (named.test(change) || fieldOnly.test(change));
  };
  if (/^套用更正到交接[ \t]*#[1-9][0-9]{0,18}[。.]?$/u.test(question)) return true;
  const spoken = /^(?:請[ \t]*)?(?:剛剛|剛才|先前|前面)?(?:那份|這份)待確認的?交接[，,：:][ \t]*(?:把|將)[ \t]*(.+)$/u.exec(question);
  if (spoken) return named.test(spoken[1]);
  const numbered = /^(?:正式)?更正交接\s*#[1-9][0-9]{0,18}\s*[：:]\s*(.+)$/u.exec(question);
  if (numbered) return named.test(numbered[1]) || formatChange(numbered[1]);
  const nearby = /^(?:把)?(?:這份|剛才(?:那)?份)交接[ \t]*(.+)$/u.exec(question);
  return nearby !== null && formatChange(nearby[1]);
}
function isResourcePlanOpening(question) {
  return question.length <= 1400 && /方案\s*「[^」]+」.*(?:需要|使用|可用|可以用|只需)/u.test(question) &&
    /(?:^|[。；;！？?!\n])\s*(?:請(?:判斷|核對)\s*)?(?:(?:我)?(?:現在|目前)能(?:先)?做哪(?:個|一個)(?:方案)?|(?:現在|目前)?哪(?:個|一個)方案(?:(?:目前|現在)?可行|(?:現在|目前)?能(?:先)?做))[。；;！？?!\s]*$/u.test(question);
}
function resourcePlanReplySource(question) {
  const named = /^(?:請[ \t]*)?接續方案[ \t]*#([1-9][0-9]{0,18})[ \t]*[，,:：][ \t]*[^\r\n]{1,600}$/u.exec(question);
  if (named && question.length <= 640) return named[1];
  if (question.length <= 600 && /^更新方案資源[ \t]*[：:]/u.test(question)) return resourcePlanParent;
  if (!resourcePlanPending || question.length > 50) return null;
  const rest = question.match(/^(?:我)?(?:沒有|找不到|不能使用|不能用|有|找到了?|可以使用|可以用|能用)[ \t]*([^。.!！?？\r\n]*)[。.!！]?$/u)?.[1].trim();
  const {resource, id} = resourcePlanPending;
  return rest === '' || rest === resource || rest === `「${resource}」` ? id : null;
}
function permissionRevisionSource(question) {
  if (!permissionRevisionParent || question.length > 150 ||
      !/。\s*請(?:按|照|沿用)(?:原本|原來|原)交件條件(?:接續|繼續)[。.!！]?$/u.test(question)) return null;
  return /^(?:改用\s*「[^「」。\r\n]{2,44}」|(?:更正[：:]\s*)?(?:我(?:自己|本人)?的|本人的|[\u3400-\u9fff]{2,4}(?:操作|使用|匯出|借用|拍照|用|進入|複製)))/u.test(question)
    ? permissionRevisionParent : null;
}
const numberedHandoffOpening = /^(?:回到|接續)(?:剛才|剛剛)「[^」]+」(?:那份|的交接)[，,]\s*(?:給我|回(?:我)?|輸出)(?:一行|單行)「(?:完整)?工作名稱｜地點｜時段｜原始單號」[。.]\s*(?:如果|若)(?:還|仍)?有兩份(?:適用|可用)[，,]\s*只問(?:我)?(?:要)?選哪(?:個|一個)單號[。.]?$/u;
const numberedHandoffReply = /^(?:(?:請用|我選|選|就用)\s*(?:單號\s*)?)?(?:[A-Za-z]{1,8}-[0-9]{1,12}|「[A-Za-z]{1,8}-[0-9]{1,12}」)[。.]?$/u;
const documentRepair = new RegExp(
  String.raw`^接續文件核對[ \t]*#[1-9][0-9]{0,18}[，,][ \t]*補[ \t]*${documentLineRange}[ \t]*為[ \t]*${documentLineRange}[。.]?$`, 'iu');
const inlineDocumentScope = new RegExp(
  String.raw`(?:^|[。;,!?\n])\s*(?:這次|本輪)?\s*(?:(?:請)?(?:資料)?(?:只|僅)(?:根據|依據|依照|依|用|使用)\s*${documentLineRange}|範圍(?:限於|限定在|限)\s*${documentLineRange}|以\s*${documentLineRange}[^。;\n]{0,400}為限)`, 'iu');
const naturalDocumentRepair = /^(?:請|就)?(?:用|採用)(?:我)?剛(?:剛|才)?(?:上傳|匯入)(?:的)?(?:這|那)(?:一)?份(?:[ \t]*(?:來)?補[ \t]*(?:「[^「」\r\n]{2,40}」|#[1-9][0-9]{0,18}))?(?:[ \t]*第[ \t]*[1-9][0-9]{0,11}[ \t]*行|[，,][ \t]*選[ \t]*\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}\])?[。.]?$/iu;
function isDocumentRepairRequest(question) {
  if (documentRepair.test(question) || naturalDocumentRepair.test(question)) return true;
  const task = question.replace(/「[^」]*」|『[^』]*』|“[^”]*”|"[^"]*"|\x60[^\x60]*\x60/gu, '■');
  return /[｜|]/u.test(question) && /交接|下一班/u.test(task) && /一行|單行/u.test(task) &&
    /(?:缺資料|缺欄|缺項|有缺|沒定案|讀不到)[^。！？；]{0,40}(?:先|仍)(?:交|列|保留|提供)/u.test(task) &&
    !/JSON|Markdown|表格|逐字引用/u.test(task) && inlineDocumentScope.test(task.normalize('NFKC'));
}
function selectedModelIssue() {
  return selection?.batch && modelIssue?.batch === selection.batch ? modelIssue.message : '';
}
function canSubmitQuestion(question) {
  if (powerSync !== 'ready') return false;
  if (mode === 'chat' && selectedModelIssue() && !$('zero-model-tokens').checked) return false;
  if (personalFormatParent && personalFormatOrdinal.test(question)) {
    return ['chat', 'off'].includes(mode) && Boolean(personalFormatReplySource(question));
  }
  if (namedConfirmation?.records && namedSelectionIndex(question) !== null && !namedConfirmationSource(question)) {
    return false;
  }
  if (question.startsWith(workspacePlanPrefix)) {
    const raw = question.slice(workspacePlanPrefix.length).trim();
    const header = planSourceLine.exec(raw);
    const task = header ? raw.slice(header[0].length) : raw;
    return mode === 'chat' && !$('zero-model-tokens').checked && Boolean(task.trim()) && (!header || Boolean(header[1].trim()));
  }
  if (question === briefMessagePrefix || question.match(selectedMessagePrefix)?.[0] === question) return false;
  // The bridge validates the whole question before admitting a local lookup.
  const lookup = /^(?:請)?(?:查|查閱|讀取)已確認的答案[：:][ \t]*(?:[^\r\n]+[?？]|「[^「」\x00]{1,2000}」|『[^『』\x00]{1,2000}』)$/u;
  const dialogue = '(?:這段|這個|本)對話(?:裡|內|中)?';
  const dialoguePrefix = String.raw`(?:在)?${dialogue}[，, \t]*`;
  const quotedQuestion = String.raw`(?:「[^「」\r\n\x00]{1,2000}」|『[^『』\r\n\x00]{1,2000}』)`;
  const conversationLookup = new RegExp(String.raw`^(?:請問[，, \t]*)?${dialoguePrefix}${quotedQuestion}[，, \t]*(?:之前|先前|已)?確認(?:過)?的答案(?:是什麼|為何)[？?]$`, 'u');
  const spokenSubject = String.raw`(?:(?:${dialoguePrefix})?我|我在${dialogue}[ \t]*)`;
  const spokenConfirmedAnswer = new RegExp(
    String.raw`^(?:請問[，, \t]*)?${spokenSubject}(?:對|針對)[ \t]*${quotedQuestion}[，, \t]*` +
    String.raw`(?:這(?:道|個|一)題[，, \t]*)?(?:之前|先前|最後|已)?(?:正式)?(?:確認(?:過)?|定案|核定)的(?:答案|答覆|原話)(?:是什麼|為何)[？?]$`, 'u');
  const normalized = question.normalize('NFKC');
  const scopedDocumentLookup = /^(?:(?:請|麻煩)\s*)?(?:只|僅|單純)(?:根據|依據|依照|依|參考|使用|用|看)\s*(?:[^\r\n\[，,。]{0,48}(?:文件|檔案)|\[D\d{1,12}:L\d{1,12})/iu;
  const scopedDocumentFollowup = /^(?:沿用上則的確認更正和指定文件行。|(?:(?:請|麻煩)\s*)?(?:(?:只|僅)\s*)?(?:沿用|使用)\s*(?:上則|上一則)(?:的)?(?:(?:指定|所選)(?:的)?)?(?:文件(?:行)?|檔案)[\s，,。:：]*)(?=(?:(?:請\s*)?(?:分別|逐一)?\s*(?:回答|列出|核對|查出|提供)|[^。\r\n]{1,40}(?:多少|呢)[。!?]*$))/u;
  const scopedLiteralQuote = /^(?:沿用上則的確認更正和指定文件行。|(?:請)?沿用(?:上則|上一則)(?:的)?(?:指定)?文件(?:行)?[，,。:：\s]*)\s*(?:請|麻煩)?\s*(?:逐字|原樣)(?:引用|摘錄)\s*[^「『“"\r\n。]{0,64}(?:「[^」\r\n]{1,320}」|『[^』\r\n]{1,320}』|“[^”\r\n]{1,320}”|"[^"\r\n]{1,320}")[ \t。.,，]*(?:(?:只|僅)(?:回|輸出|列出?)(?:那|這|原)?一?(?:句|段|引文)[ \t。.,，]*)?(?:並|且)?[ \t]*附(?:上)?(?:文件)?來源[。.!！]?$/u;
  const scopedDocumentSubject = /^核對對象:\s*[^\r\n\[\]]{2,80}$/u;
  const documentReference = /\[D\d{1,12}:L\d{1,12}(?:-L\d{1,12})?\]/iu;
  const capabilityQuestion = question.startsWith(briefMessagePrefix) ?
    question.slice(briefMessagePrefix.length).trimStart() : question;
  const capability = capabilityQuestion.normalize('NFKC');
  const exactQuestion = normalized.replaceAll('−', '-');
  const units = question.length <= 200 && unitLookup.exec(exactQuestion)?.groups;
  const exactSkill = question.length <= 200 && (weekdayLookup.test(exactQuestion) || dateOffsetLookup.test(exactQuestion) ||
    (units && convertibleUnits.has(units.source) && convertibleUnits.has(units.target)));
  const review = question.length <= 160 ? githubReviewLookup.exec(normalized)?.groups : null;
  const handoff = matchDocumentHandoffReply(question);
  const approvalField = String.raw`「[^「」｜\[\]\x00-\x1f]{1,48}」`;
  const approvalRange = String.raw`\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}(?:-L[1-9][0-9]{0,11})?\]`;
  const approvalDocument = String.raw`(?:\[D[1-9][0-9]{0,11}\]|「[^「」\r\n\x00-\x1f]{1,255}」)`;
  const approvalSources = `${approvalRange}(?:、${approvalRange}){0,7}|${approvalDocument}(?:[ \\t]*[、和及與][ \\t]*${approvalDocument}){0,7}`;
  const approvalFallback = String.raw`${approvalRange}[，,][ \t]*代碼先讀[ \t]*${approvalRange}[，,][ \t]*無法查讀時改用[ \t]*${approvalRange}`;
  const approvalReplenishment = new RegExp(String.raw`^接續決議核對[ \t]*#[1-9][0-9]{0,18}[，,][ \t]*(?:依台帳[ \t]*${approvalRange}[ \t]*)?補件[ \t]*${approvalRange}[。.]?$`, 'iu');
  const approvalLedger = new RegExp(`^決議核對[：:][ \\t]*${approvalField}的${approvalField}[ \\t]*依[ \\t]*(?:${approvalSources}|${approvalFallback})(?:[，,]只回代碼)?[。.]?$`, 'iu');
  const deliveryRequest = question.replace(partialDeliveryClause, '');
  return mode === 'chat' || (mode === 'off' &&
    ($('zero-model-tokens').checked || isScopedHandoffOpening(question) || scopedHandoffReplySource(question) ||
      isScopedHandoffRevision(question) || isScopedHandoffResume(question) ||
      isResourcePlanOpening(question) || resourcePlanReplySource(question) || permissionRevisionSource(question) ||
      (question.length <= 200 && numberedHandoffOpening.test(question)) || (numberedHandoffParent && numberedHandoffReply.test(question)) ||
      canReplyToTool(question) || lookup.test(question) || conversationLookup.test(question) ||
      spokenConfirmedAnswer.test(question) || priorAnswerLookup.test(question) ||
      (question.length <= 120 && (sameAnswerLookup.test(question) || priorTimingLookup.test(question))) ||
      (question.length <= 200 && (numberedMessageCopy.test(normalized) || numberedFieldCopy.test(normalized))) ||
      (question.length <= 200 && (numberedMessageComparison.test(normalized) || nextMessageComparison.test(normalized))) ||
      canCopyLiteralField(question) || savedToneLookup.test(question) || namedAssistantSetting.test(question) || settingFollowupQuestion.test(question) ||
      (question.length <= 160 && namedAssistantUpdate.test(question)) ||
      (settingFollowupParent && settingFollowupReply.test(question)) || matchesBatchChoice(question) || batchFollowup(question) ||
      matchesPersonalConfirmation(question) || personalFormatReplySource(question) || namedConfirmationLookup.test(question) ||
      matchesCurrentChatFields(question) || matchesCurrentLineDelivery(question) || repliesToLineChoice(question) ||
      repliesToCurrentField(question) ||
      matchesScheduleUpdate(question) || matchesScheduleConfirmation(question) ||
      matchesScheduleVersion(question) || matchesScheduleLookup(question) || matchesScheduleIntent(question) ||
      scheduleAddCommand.test(question) ||
      comparesNamedConfirmations(question) || choosesNamedConfirmation(question) || rechecksNamedConfirmation(question) ||
      referencedConfirmationLookup.test(question) || isReferencedConfirmationField(question) ||
      (question.length <= 1200 && (confirmedJsonLookup.test(deliveryRequest) || matchesStructuredDelivery(deliveryRequest) ||
        mightRequestSpokenCsv(question))) || namedWorkJson.test(question) ||
      (confirmedJsonParent && followsVerifiedDelivery(question)) || Boolean(verifiedWorkParent(question)) ||
      (handoff && (handoff.groups.reference || documentHandoffParent)) ||
      approvalLedger.test(question) || approvalReplenishment.test(question) || (approvalChoiceParent && approvalChoiceReply.test(question)) ||
      isDocumentRepairRequest(question) || documentLineLookup.test(normalized) || documentComparison.test(normalized) || scopedDocumentComparison.test(normalized) ||
      (scopedDocumentLookup.test(normalized) && documentReference.test(normalized)) ||
      scopedDocumentFollowup.test(normalized) || scopedLiteralQuote.test(question) || scopedDocumentSubject.test(normalized) ||
      quantityFollowupSource(question) || namedConfirmationSource(question) ||
      nextDocumentComparison.test(normalized) || reviseDocumentComparison.test(normalized) || isCalculation(normalized) ||
      documentCalculation.test(normalized) || documentCalculationHistory.test(normalized) ||
      (question.length <= 360 && namedFormalFollowup.test(normalized)) ||
      (question.length <= 64 && savedFormalTrial.test(normalized)) ||
      (question.length <= 360 && formalReference.test(normalized)) ||
      (question.length <= 180 && quotedLineRead.test(question)) ||
      isPendingFormalQuantity(question) ||
      ([...question].length <= 640 && documentProjection.test(question)) ||
      projectHistoryLookup.test(normalized) || projectSourceLookup.test(question) || githubSourceLookup.test(question) ||
      isGithubFollowup(question) || (question.length <= 360 && githubChangeLookup.test(normalized)) ||
      (question.length <= 160 && githubChangeDiff.test(normalized)) || review?.owner || review?.repo || review?.project ||
      (question.length <= 80 && (githubPublicLookup.test(normalized) || projectSyncLookup.test(normalized))) ||
      (capabilityQuestion.length <= 80 && (webCapabilityLookup.test(capability) || toolCapabilityLookup.test(capability) ||
        skillCatalogLookup.test(capability) || handoffCsvHelpLookup.test(capability) || handoffHelpLookup.test(capability) ||
        codingHelpLookup.test(capability) || codingCostLookup.test(capability) || codingCostFollowup.test(capability))) || exactSkill ||
      (question.length <= 100 && (learningStatusLookup.test(capability) || learningAdoptionLookup.test(capability) ||
        learningRejectionLookup.test(capability))) ||
      (question.length <= 140 && abilityReviewLookup.test(capability)) ||
      canCreateGame(question) ||
      canReviseGame(question) ||
      canSelectTrial(normalized)));
}
function isPendingFormalQuantity(question) {
  return Boolean(formalPending) && question.length <= 360 && formalPendingQuantity.test(question.normalize('NFKC').trim());
}
function canSelectTrial(normalized) {
  return Boolean(scenarioSearchId) && normalized.length <= 72 && trialSelection.test(normalized);
}
function canStartLearning(requiredMode) {
  return connected && powerSync === 'ready' && mode === requiredMode &&
    !(pending || preparingDraft || switching || selecting || job?.running);
}
function powerStatusText() {
  if (powerSync === 'unauthorized') return '桌面連線未就緒';
  if (powerSync === 'ready' && mode === 'stopping') return '正在停止本機運算 · 等候程序退出';
  if (powerSync === 'unavailable') return hasPowerStatus ? '目前無法確認狀態 · 顯示上次讀取的開關' : '目前無法讀取模型與訓練狀態';
  if (powerSync === 'pending' && hasPowerStatus) return '正在同步狀態 · 顯示上次讀取的開關';
  if (powerSync !== 'ready') return '正在確認模型與訓練狀態…';
  if (mode === 'off') return '使用模型與訓練已關閉';
  const current = powerJob;
  const isTraining = mode === 'training';
  const prefix = isTraining ? '訓練已開啟' : '使用模型已開啟';
  if (!current?.running || current.local_lookup || (isTraining && current.kind !== 'learning')) {
    if (!isTraining && selectedModelIssue()) return prefix + ' · 所選 LoRA 無法使用';
    if (!isTraining && current?.chat_model_loaded === true) return prefix + ' · 模型已載入';
    if (!isTraining && current?.chat_model_loaded === false) return prefix + ' · 送出訊息後載入';
    return prefix + ' · 待命';
  }
  const fit = job?.id === current.id && job?.started_at === current.started_at &&
    job?.stage === current.stage && job?.mode === mode ? job?.training_progress : null;
  const stage = current.kind === 'improvement' ? improvementJobText(current) :
    current.kind === 'learning' ? learningStageText(current.stage, current.learning_wait, fit) :
    current.stage === 'chat_loading' ? `${stages.chat_loading} · ${loadingProgressText(current.load_percent)}` :
    stages[current.stage];
  return prefix + ' · ' + (stage || '工作處理中');
}
function powerProgressText() {
  if (powerSync !== 'ready' || mode === 'stopping') return '';
  if (switching) {
    if (mode === requestedMode) return '已同步 SQL 狀態 · 等候操作回應';
    return requestedMode === 'off' ? '已要求強制關閉 · 等候狀態更新' : '已要求切換 · 等候狀態更新';
  }
  const current = powerJob;
  if (!['chat', 'training'].includes(mode) ||
      !current?.running || current.local_lookup || (mode === 'training' && current.kind !== 'learning')) return '';
  return [chatInputBudgetText(current), Number.isFinite(current.stage_started_at) ?
    `本階段 ${elapsedText(current.stage_started_at)}` : ''].filter(Boolean).join(' · ');
}
function chatInputBudgetText(job) {
  const budget = job.input_budget;
  return ['chat_completing', 'chat_prefill', 'chat_generating'].includes(job.stage) && Number.isSafeInteger(budget?.tokens) &&
    Number.isSafeInteger(budget?.limit) && budget.tokens > 0 && budget.tokens <= budget.limit
    ? `已分詞 ${budget.tokens.toLocaleString('zh-TW')} / ${budget.limit.toLocaleString('zh-TW')} tokens` : '';
}
function learningStageText(stage, wait, fit) {
  if (stage === 'training') return trainingFitText(fit);
  if (stage === 'waiting' && Number.isInteger(wait?.idle_seconds) && Number.isInteger(wait.required_seconds)) {
    const elapsed = `Windows 已閒置 ${wait.idle_seconds} / ${wait.required_seconds} 秒`;
    if (wait.reason === 'gpu_lease') return '已達閒置門檻 · 等候本機 GPU 鎖釋放';
    if (wait.reason === 'idle') return elapsed;
  }
  return stages[stage] || stage;
}
function trainingFitText(progress) {
  if (!progress) return '正在準備本機微調';
  if (progress.phase === 'loading') {
    const total = Number.isInteger(progress.total) ? ` · 預計 ${progress.total} 步` : '';
    return '正在載入 BF16 訓練權重' + total;
  }
  return `${stages.training} · 已完成 ${progress.step}/${progress.total} 步`;
}
function busyState() {
  const inProgress = pending || preparingDraft || switching || selecting || Boolean(job && job.running);
  $('connect-notice').hidden = connected;
  const editor = $('question');
  const brief = $('brief-message');
  const zeroTokens = $('zero-model-tokens');
  const modelNotice = $('model-availability');
  const modelProblem = selectedModelIssue();
  const sourceState = exampleSourceState[modelIssue?.source_state];
  const availability = modelProblem && sourceState ? modelProblem + ' · ' + sourceState : modelProblem;
  modelNotice.hidden = !modelProblem;
  if (modelNotice.textContent !== availability) modelNotice.textContent = availability;
  $('model-recovery').hidden = !modelProblem;
  $('model-source-details').disabled = !connected;
  $('model-recover-base').disabled = !connected || inProgress || mode === 'stopping' ||
    models[selection?.id]?.available === false;
  zeroTokens.disabled = !connected || inProgress || viewLoading || !['off', 'chat'].includes(mode);
  $('send').disabled = !connected || inProgress || viewLoading || draftConflict || !canSubmitQuestion(editor.value.trim());
  $('retry').disabled = !connected || powerSync !== 'ready' || inProgress || viewLoading || zeroTokens.checked || Boolean(retryAttempt?.plan_sources_changed) ||
    !((mode === 'chat' && !modelProblem) || (mode === 'off' && retryAttempt?.local_lookup));
  editor.placeholder = namedConfirmation?.records ? '可以輸入「選第1筆」，或按上方按鈕…' :
    namedConfirmation?.kind === 'schedule' ? '回覆可區分的日期、時間或定案編號…' :
    namedConfirmation?.kind === 'subject' ? '請回覆上一則列出的完整對象名稱…' :
    namedConfirmation?.choices ? '可以直接回覆上一則列出的欄位名稱…' :
    settingFollowupParent ? '回覆你指的對象，例如「陸小姐」' :
    approvalChoiceParent ? '回覆上一則列出的文件編號，例如 [D3]' :
    personalFormatParent?.choices ? '可回覆「選第 1 個」，或提供這次要填的原句。' :
    personalFormatParent?.format === 'settings_json' ? `可回覆 這次「${personalFormatParent.key}」填「完整原句」。` :
    personalFormatParent ? '可接著回 這次填「完整原句」。' :
    scenarioSearchId ? '可輸入「第二筆」查看剛才清單中的試算' :
    batchLookupParent?.missing === 'value' ? '可回覆 正式核定為「新值」。' :
    zeroTokens.checked ? '重問剛確認的問題、逐字讀取文件指定行或測試連線…' :
    mode === 'off' ? '可查已確認答案、讀取文件，或輸入「請計算：(12×3+5)÷4」' : '輸入訊息…';
  editor.readOnly = !connected || viewLoading || preparingDraft || draftSubmission?.sid === sid;
  for (const button of $('confirmation-records').querySelectorAll('[data-confirmation-choice]')) {
    button.disabled = editor.readOnly || draftConflict || inProgress || powerSync !== 'ready' ||
      !['off', 'chat'].includes(mode) || button.dataset.confirmationChoice !== 'found' ||
      (Boolean(editor.value.trim()) && namedSelectionIndex(editor.value.trim()) === null);
  }
  for (const reference of document.querySelectorAll('[data-message-reference]')) {
    reference.disabled = editor.readOnly || draftConflict;
  }
  const selected = editor.value.match(selectedMessagePrefix);
  for (const compare of document.querySelectorAll('[data-message-compare]')) {
    compare.hidden = !selected || Boolean(selected[2] || selected[3]) || compare.dataset.messageCompare === selected[1];
    compare.disabled = editor.readOnly || draftConflict;
  }
  $('message-lines').hidden = !selected || Boolean(selected[2]);
  $('message-lines').disabled = editor.readOnly || draftConflict;
  $('message-diff').hidden = !selected?.[2] || Boolean(editor.value.slice(selected[0].length).trim());
  $('message-diff').disabled = editor.readOnly || draftConflict;
  brief.hidden = !['qwen38-27b-bf16', 'qwen38-27b-q8-0'].includes(selection?.id);
  brief.disabled = editor.readOnly || inProgress || draftConflict || zeroTokens.checked;
  brief.setAttribute('aria-pressed', editor.value.startsWith(briefMessagePrefix));
  $('tool-capabilities').disabled = editor.readOnly || inProgress || draftConflict || Boolean(editor.value.trim()) ||
    !['off', 'chat'].includes(mode);
  $('draft-review').hidden = !draftConflict;
  $('draft-review').disabled = !connected || viewLoading || preparingDraft || draftSubmission?.sid === sid;
  $('new-chat').disabled = !connected || inProgress;
  $('trash-current').disabled = !connected || inProgress || viewLoading;
  $('document-list').disabled = !connected || !sid || viewLoading;
  $('workspace-open').disabled = !connected || !sid || viewLoading;
  syncWorkGoalControls();
  $('plan-indicator').hidden = !editor.value.startsWith(workspacePlanPrefix);
  $('plan-indicator').disabled = editor.readOnly || draftConflict;
  $('trash-list').disabled = $('learning').disabled = $('profile-settings').disabled = !connected;
  $('improvement-open').disabled = !connected;
  $('improvement-holdout-style').disabled = !$('improvement-holdout').value.trim();
  $('improvement-submit').disabled = !connected || powerSync !== 'ready' || !selection || inProgress || mode !== 'chat' ||
    Boolean(modelProblem) || !$('improvement-example').value.trim() || !$('improvement-style').value;
  $('improvement-apply').disabled = !connected || inProgress || reviewedPreview?.ready !== true ||
    !['off', 'chat'].includes(mode);
  $('improvement-stop').hidden = !(job?.kind === 'improvement' && job.running &&
    !['applying', 'committing'].includes(job.stage));
  $('older-messages').hidden = !historyCursor;
  $('older-messages').disabled = !connected || viewLoading || olderLoading;
  for (const [id, activeMode] of [['chat-power', 'chat'], ['training-power', 'training']]) {
    const toggle = $(id);
    toggle.checked = hasPowerStatus && mode === activeMode;
    toggle.disabled = !hasPowerStatus || switching || mode === 'stopping' || (powerSync !== 'ready' && !toggle.checked);
  }
  $('model-select').disabled = !connected || !selection || inProgress || mode === 'stopping';
  $('force-off').hidden = mode !== 'stopping' || switching || !hasPowerStatus;
  const powerStatus = powerStatusText();
  if ($('mode-status').textContent !== powerStatus) $('mode-status').textContent = powerStatus;
  const powerProgress = powerProgressText();
  $('power-progress').hidden = !powerProgress;
  if ($('power-progress').textContent !== powerProgress) $('power-progress').textContent = powerProgress;
  $('stop').hidden = !inProgress;
  const timer = $('stage-time');
  timer.hidden = !(job?.running && job.kind === 'chat' &&
    Number.isFinite(job.stage_started_at) && Number.isFinite(job.started_at));
  if (!timer.hidden) {
    const load = job.stage === 'chat_loading' ? loadingProgressText(job.load_percent) : '';
    timer.textContent = [load, chatInputBudgetText(job), '本階段 ' + elapsedText(job.stage_started_at),
      '本輪共 ' + elapsedText(job.started_at)].filter(Boolean).join(' · ');
  } else {
    timer.textContent = '';
  }
  $('stop-learning').hidden = !(job?.running && job.kind === 'learning');
  $('load-learning-draft').disabled = !connected || inProgress;
  $('save-learning-draft').disabled = $('load-learning-draft').disabled || learningDraftRevision === null || learningDraftConflict;
  $('clear-learning-baseline').hidden = !baselineReplacement;
  $('clear-learning-baseline').disabled = !connected || inProgress;
  const startingModel = continuationParent
    ? `微調起點為已驗收的 LoRA 批次 ${continuationParent.slice(0, 8)}。`
    : '微調起點為原始 Qwen3.8-27B BF16。';
  const startingModelNotice = $('learning-starting-model');
  if (startingModelNotice.textContent !== startingModel) startingModelNotice.textContent = startingModel;
  $('clear-learning-continuation').hidden = !continuationParent;
  $('clear-learning-continuation').disabled = !connected || inProgress;
  $('check-learning').disabled = !connected || inProgress || mode === 'stopping';
  $('start-learning').disabled = !canStartLearning('training');
  for (const button of $('candidates').querySelectorAll('[data-resume-learning]')) {
    button.disabled = !canStartLearning(button.dataset.resumeLearning);
  }
}
function durationText(milliseconds) {
  return milliseconds < 100 ? '少於 0.1 秒' :
    (milliseconds / 1000).toLocaleString('zh-TW', {maximumFractionDigits: 1}) + ' 秒';
}
function inferenceTimingText(inference) {
  return '模型實測 · 處理輸入 ' + durationText(inference.input_ms) +
    ' · 生成回覆 ' + durationText(inference.generation_ms);
}
function timingNotes(timing) {
  if (!timing) return [];
  const notes = ['本輪耗時 ' + durationText(timing.total_ms), ...timing.stages.map(phase => {
    const label = (stages[phase.stage] || phase.stage).replace(/^正在/, '');
    const duration = label + ' · ' + durationText(phase.elapsed_ms);
    return phase.stage === 'chat_loading' && Number.isInteger(phase.load_percent)
      ? duration + ` · 最後回報 ${phase.load_percent}%` : duration;
  })];
  if (timing.inference) {
    notes.push(inferenceTimingText(timing.inference));
  }
  return notes;
}
let stopGame = null;
function openGame(game) {
  const root = $('reaction-game-body');
  stopGame?.();
  root.replaceChildren();
  $('reaction-game-title').textContent = game.title;
  if (game.kind === 'snake_v1') {
    $('game-instructions').textContent = snakeInstructions;
    stopGame = mountSnakeGame(root, game.width, game.height, game.goal, snakePace[game.pace]);
  } else if (game.kind === 'memory_v1') {
    $('game-instructions').textContent = memoryInstructions;
    stopGame = mountMemoryGame(root, game.rounds);
  } else {
    $('game-instructions').textContent = reactionInstructions;
    stopGame = mountReactionGame(root, game.seconds, game.slots ?? 4);
  }
  $('reaction-game-dialog').showModal();
}
async function downloadGame(game, sourceSid, messageId) {
  const [kind] = game.kind.split('_');
  const {html} = await api('game-html?' + new URLSearchParams({sid: sourceSid, message_id: messageId}));
  downloadBlob(`${kind}-game-${messageId}.html`, new Blob([html], {type: 'text/html;charset=utf-8'}));
}
function downloadBlob(name, file) {
  const href = URL.createObjectURL(file);
  const link = element('a');
  link.href = href;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(href), 30000);
}
function addVerifiedDownload(article, row, sourceSid, route, label, filename, mime = 'application/json') {
  const notice = element('div', '', 'source-detail');
  notice.setAttribute('role', 'status');
  notice.hidden = true;
  const download = action(label, async () => {
    download.disabled = true;
    notice.hidden = true;
    try {
      const query = new URLSearchParams({sid: sourceSid, message_id: row.id});
      const {content} = await api(`${route}?${query}`);
      downloadBlob(filename, new Blob([content], {type: mime + ';charset=utf-8'}));
    } catch (error) {
      notice.textContent = error.message;
      notice.hidden = false;
    } finally {
      download.disabled = false;
    }
  });
  article.append(download, notice);
}
function workDocumentControls(article, row, sourceSid, format, partial) {
  const details = element('details', undefined, 'message-source');
  const summary = element('summary', undefined, 'message-state');
  const changes = element('div', undefined, 'source-detail');
  details.append(summary, changes);
  let review = row.work_document_review ?? null;
  const button = action('', async () => {
    button.disabled = true;
    try {
      const file = await api('view?' + new URLSearchParams({sid: sourceSid, work_document: row.id}));
      if (file.format !== format || file.partial !== partial || typeof file.content !== 'string') {
        throw new Error('工作單下載版本已變更，請重新載入對話。');
      }
      const updated = file.review ?? null;
      const requiresReview = updated && JSON.stringify(updated) !== JSON.stringify(review);
      review = updated;
      render();
      if (requiresReview) {
        details.open = true;
        showStatus('工作單來源狀態已更新。請核對標示，需要舊版時可再按下載。');
        return;
      }
      const mime = format === 'csv' ? 'text/csv' : 'application/json';
      downloadBlob(`工作單-${row.id}${partial ? '-部分' : ''}.${format}`,
        new Blob([file.content], {type: mime + ';charset=utf-8'}));
    } catch (error) {
      showStatus(error.message);
    } finally {
      button.disabled = false;
    }
  });
  function render() {
    details.hidden = !review;
    const version = review ? '歷史版' : '此版';
    button.textContent = `下載${version}${partial ? '已核對部分' : ''} ${format.toUpperCase()}`;
    if (!review) return;
    summary.textContent = review.compared_answer ? `歷史版本 · 已比對回答 #${review.compared_answer}` : '歷史版本 · 來源待核對';
    const lines = [];
    if (review.pending_answer) lines.push(`回答 #${review.pending_answer} 還有來源待核對。`);
    const states = {value_changed: '值已更新', source_changed: '來源已更新', pending: '待補或待核對',
      source_missing: '來源已移除或變更', review_pending: '新版尚未確認', unchanged: '可沿用'};
    for (const [state, label] of Object.entries(states)) {
      const names = review.rows.filter(row => row.state === state).map(row => row.kind === 'total' ? `合計 ${row.label}` : row.label);
      if (names.length) lines.push(label + ' · ' + names.join('、'));
    }
    changes.textContent = lines.join('\n');
  }
  article.append(details, button);
  render();
}
function messageNode(row, sourceSid, retry = null) {
  const article = element('article', undefined, 'message ' + row.role);
  const name = row.role === 'user' ? '你' : '助理';
  const label = row.source?.label ? name + ' · ' + row.source.label : name;
  const notes = [row.source?.detail].filter(Boolean);
  if (row.source?.usage) {
    const {input_tokens, output_tokens, model_calls, initial_input_tokens} = row.source.usage;
    const input = input_tokens.toLocaleString('zh-TW');
    const output = output_tokens.toLocaleString('zh-TW');
    notes.push(`本輪用量 · 輸入 ${input} tokens · 回覆 ${output} tokens`);
    if (Number.isSafeInteger(initial_input_tokens) && initial_input_tokens >= input_tokens) {
      const initial = initial_input_tokens.toLocaleString('zh-TW');
      const saved = initial_input_tokens - input_tokens;
      const percent = (saved / initial_input_tokens * 100).toLocaleString('zh-TW', {maximumFractionDigits: 1});
      notes.push(`提示版面 · 初版 ${initial} → ${input} tokens · 少 ${saved.toLocaleString('zh-TW')}（${percent}%）`);
    }
    if (model_calls > 1) notes.push('模型呼叫 ' + model_calls + ' 次');
  }
  notes.push(...timingNotes(row.source?.timing));
  if (notes.length) {
    const source = element('details', undefined, 'message-source');
    if (sourceSid === sid && currentLineChoice === String(row.id)) source.open = true;
    source.append(element('summary', label, 'speaker'), element('div', notes.join('\n'), 'source-detail'));
    if (row.source?.current_field_download === true) {
      addVerifiedDownload(source, row, sourceSid, 'current-field-history-json', '下載歷史版交接 JSON',
        `交接歷史版-${row.id}.json`);
    }
    if (row.source?.current_field_csv_download === true || row.source?.scoped_handoff_csv === 'complete') {
      addVerifiedDownload(source, row, sourceSid, 'current-field-history-csv', '下載歷史版交接 CSV',
        `交接歷史版-${row.id}.csv`, 'text/csv');
    }
    if (row.source?.current_field_download === true || row.source?.current_field_csv_download === true) {
      source.append(action('沿用此交接格式', () => fillComparisonReply(sourceSid, `照交接 #${row.id} 的格式，再交一份。`)));
    }
    article.append(source);
  } else {
    article.append(element('div', label, 'speaker'));
  }
  const body = element('p', row.content);
  if (Array.isArray(row.github_commits)) {
    const commits = new Set(row.github_commits.filter(sha => typeof sha === 'string' && /^[0-9a-f]{40}$/u.test(sha)));
    let rank = 0;
    body.replaceChildren(...row.content.split(/(\n)/u).map(line => {
      if (!commits.has(line)) return line;
      const link = element('a', line, 'github-commit');
      if (row.github_list === true) {
        rank += 1;
        link.dataset.rank = String(rank);
        link.setAttribute('aria-label', '第 ' + rank + ' 筆提交 ' + line);
      }
      link.href = githubRepositoryUrl + '/commit/' + line;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      return link;
    }));
  }
  article.append(body);
  if (row.source?.schedule_confirmation_draft) {
    article.append(action('填入定案草稿', () => fillComparisonReply(sourceSid, row.source.schedule_confirmation_draft)));
  }
  if (row.source?.comparison_download === true) {
    addVerifiedDownload(article, row, sourceSid, 'comparison-json', '下載 JSON', '確認紀錄比較.json');
  }
  if (row.source?.comparison_partial_download === true) {
    addVerifiedDownload(article, row, sourceSid, 'comparison-partial-json', '下載已核對欄位 JSON',
      `確認紀錄比較待核對-${row.id}.json`);
  }
  if (row.source?.schedule_download === true) {
    addVerifiedDownload(article, row, sourceSid, 'schedule-json', '下載行程 JSON', `行程-${row.id}.json`);
  }
  if (row.source?.current_field_download === true) {
    addVerifiedDownload(article, row, sourceSid, 'current-field-json', '下載交接 JSON', `交接-${row.id}.json`);
  }
  if (row.source?.current_field_partial_json_download === true) {
    addVerifiedDownload(article, row, sourceSid, 'current-field-partial-json', '下載待確認交接 JSON', `交接待確認-${row.id}.json`);
  }
  if (row.source?.current_field_csv_download === true || row.source?.scoped_handoff_csv) {
    const partial = row.source.scoped_handoff_csv === 'partial';
    const label = partial ? '下載已確認欄位 CSV' : '下載交接 CSV';
    const name = partial ? `交接待確認-${row.id}.csv` : `交接-${row.id}.csv`;
    addVerifiedDownload(article, row, sourceSid, 'current-field-csv', label, name, 'text/csv');
  }
  if (row.source?.paired_handoff_csv_source) {
    const confirmedOnly = row.source.paired_handoff_csv_confirmed_only === true;
    const label = confirmedOnly ? '下載已確認工作 CSV' : '下載原版交接 CSV';
    const filename = `交接${confirmedOnly ? '已確認' : '原版'}-${row.source.paired_handoff_csv_source}.csv`;
    addVerifiedDownload(article, row, sourceSid, 'current-field-history-csv', label, filename, 'text/csv');
  }
  if (row.work_json_download === true) {
    article.append(action('下載此版 JSON', () => downloadBlob(
      `交件-${row.id}.json`, new Blob([row.content], {type: 'application/json;charset=utf-8'}))));
  }
  const documentFormat = row.work_document_download;
  if (documentFormat === 'csv' || documentFormat === 'json') {
    workDocumentControls(article, row, sourceSid, documentFormat, false);
  }
  const partial = row.work_document_partial;
  if ((partial?.format === 'csv' || partial?.format === 'json') && typeof partial.content === 'string') {
    workDocumentControls(article, row, sourceSid, partial.format, true);
  }
  if (row.resume_work === true) {
    article.append(action('接續交件', () => fillComparisonReply(sourceSid, resumeCurrentWork)));
  }
  for (const choice of row.scoped_handoff_choices ?? []) {
    article.append(action(choice.label, () => fillComparisonReply(sourceSid, choice.request)));
  }
  for (const choice of row.resource_plan_choices ?? []) {
    article.append(action(`接續 #${choice.id} · ${choice.label}`,
      () => fillComparisonReply(sourceSid, choice.request)));
  }
  for (const choice of row.work_replacement_choices ?? []) {
    if (!workReplacementFollowup.test(choice.request)) continue;
    const code = typeof choice.code === 'string' ? ` · ${choice.code}` : '';
    const button = action(`「${choice.label}」採用 ${choice.name}（原單 ${choice.prior} · ${choice.reference}${code}）`,
      () => fillComparisonReply(sourceSid, choice.request));
    if (typeof choice.value === 'string') button.title = '核定值 ' + choice.value;
    article.append(button);
  }
  for (const choice of row.work_attachment_choices ?? []) {
    if (!workAttachmentChoice.test(choice.request)) continue;
    const button = action(`「${choice.name}」採用 [D${choice.document}]`,
      () => fillComparisonReply(sourceSid, choice.request));
    button.title = choice.preview;
    article.append(button);
  }
  const recheck = row.source?.comparison_recheck;
  if (rechecksNamedConfirmation(recheck)) {
    article.append(action('重新核對來源', () => fillComparisonReply(sourceSid, recheck)));
  }
  for (const choice of row.source?.comparison_options ?? []) {
    if (!choosesNamedConfirmation(choice.request)) continue;
    const button = action(`「${choice.subject}」採用${choice.source}`,
      () => fillComparisonReply(sourceSid, choice.request));
    button.title = choice.preview;
    article.append(button);
  }
  const file = row.github_file;
  if (file && typeof file.commit === 'string' && /^[0-9a-f]{40}$/u.test(file.commit) &&
      typeof file.path === 'string' && file.path.split('/').every(part => part && part !== '.' && part !== '..') &&
      Number.isSafeInteger(file.start) && Number.isSafeInteger(file.end) && file.start > 0 && file.end >= file.start) {
    const source = element('a', '在 GitHub 查看原文', 'github-commit');
    const anchor = '#L' + file.start + (file.end === file.start ? '' : '-L' + file.end);
    source.href = `${githubRepositoryUrl}/blob/${file.commit}/${file.path.split('/').map(encodeURIComponent).join('/')}${anchor}`;
    source.target = '_blank';
    source.rel = 'noopener noreferrer';
    const sourceLine = element('div');
    sourceLine.append(source);
    article.append(sourceLine);
  }
  const game = row.game;
  const proposal = game?.kind === 'reaction_v2' && Number.isInteger(game.slots) && game.slots >= 2 && game.slots <= 9;
  const reaction = (proposal || (game?.kind === 'reaction_v1' && game.slots === undefined)) &&
    Number.isInteger(game.seconds) && game.seconds >= 5 && game.seconds <= 60;
  const memory = game?.kind === 'memory_v1' && Number.isInteger(game.rounds) && game.rounds >= 3 && game.rounds <= 8;
  const snake = game?.kind === 'snake_v1' && Object.hasOwn(snakePace, game.pace) &&
    [game.width, game.height].every(size => Number.isInteger(size) && size >= 8 && size <= 24) &&
    Number.isInteger(game.goal) && game.goal >= 1 && game.goal <= 40;
  if ((reaction || memory || snake) && typeof game.title === 'string' && Number.isSafeInteger(row.id) && row.id > 0) {
    const receipt = element('div', '', 'source-detail');
    receipt.setAttribute('role', 'status');
    receipt.hidden = true;
    const download = action('下載 HTML', async () => {
      download.disabled = true;
      try {
        await downloadGame(game, sourceSid, row.id);
      } catch (error) {
        receipt.textContent = error.message;
        receipt.hidden = false;
      } finally {
        download.disabled = false;
      }
    });
    const save = action('存成本機專案', async () => {
      save.disabled = true;
      receipt.textContent = '正在保存並核對 HTML…';
      receipt.hidden = false;
      try {
        const result = await api('export-game-project', {sid: sourceSid, message_id: row.id});
        receipt.textContent = '已保存並核對 · ' + result.path;
      } catch (error) {
        receipt.textContent = error.message;
      } finally {
        save.disabled = false;
      }
    });
    article.append(action(proposal || row.game_proposal === true ? '依設定試玩' : '試玩', () => openGame(game)),
      download, save, receipt);
  }
  if (retry && row.role === 'user' && row.id === retry.user_message_id) {
    const reason = retry.feedback_changed ? '作答期間的確認資料有變動' :
      retry.failure_reason || {cancelled: '回答已停止', interrupted: '回答曾中斷', failed: '回答未完成'}[retry.status];
    if (retry.plan_sources_changed) {
      const documents = retry.plan_sources_changed.map(id => `D${id}`).join('、');
      const notice = element('small', '', 'message-state');
      notice.setAttribute('role', 'status');
      article.append(element('small', `${reason} · ${documents} 已更新或移除，請重新指定文件行`, 'message-state'),
        action('重新指定規劃來源', () => reselectPlanSources(sourceSid, retry.id, row.content, notice)), notice);
    } else {
      article.append(element('small', reason + ' · 可重試', 'message-state'));
    }
    if (retry.timing) {
      const timing = element('details', undefined, 'message-source');
      timing.append(element('summary', '查看本輪耗時', 'speaker'),
        element('div', [retry.source, ...timingNotes(retry.timing)].filter(Boolean).join('\n'), 'source-detail'));
      article.append(timing);
    }
  }
  if (row.correctable) {
    article.append(action('更正這則回答', () => openCorrection(sourceSid, row.id)));
  }
  if (Number.isSafeInteger(row.id) && row.id > 0) {
    const reference = action('只用這則', () => referenceMessage(sourceSid, row.id));
    reference.dataset.messageReference = String(row.id);
    reference.title = '只使用這則訊息作為下一個問題的資料來源';
    article.append(reference);
    const compare = action('加入比較', () => referenceMessage(sourceSid, row.id, true));
    compare.dataset.messageCompare = String(row.id);
    compare.hidden = true;
    article.append(compare);
  }
  return article;
}
function fillComparisonReply(sourceSid, request) {
  const editor = $('question');
  if (sourceSid !== sid || editor.readOnly || draftConflict) return;
  if (editor.value.trim()) {
    draftNotice('已有訊息草稿，請先處理草稿再繼續核對。');
    return;
  }
  editor.value = request;
  editor.focus();
  queueDraft();
  busyState();
}
function referenceMessage(sourceSid, messageId, addToComparison = false) {
  const editor = $('question');
  if (sourceSid !== sid || editor.readOnly || draftConflict) return;
  const selected = editor.value.match(selectedMessagePrefix);
  if (addToComparison && (!selected || selected[2] || selected[3] || selected[1] === String(messageId))) return;
  let text = editor.value.replace(selectedMessagePrefix, '');
  if (text.startsWith(briefMessagePrefix)) text = text.slice(briefMessagePrefix.length).replace(/^\n/u, '');
  const sources = addToComparison ? `#${selected[1]} 和 #${messageId}` : `#${messageId}`;
  editor.value = `只根據訊息 ${sources}，` + text;
  editor.focus();
  editor.setSelectionRange(editor.value.length, editor.value.length);
  queueDraft();
  busyState();
}
function correctionState(state) {
  return {new: '尚未確認更正', ready: '已確認', withdrawn: '已撤回', needs_review: '來源已變更'}[state] || state;
}
function readCorrection(target) {
  return api('correction?' + new URLSearchParams({sid:target.sid, message_id:target.message_id}));
}
async function loadCorrectionHistory(cursor = 'latest') {
  const target = correctionTarget;
  const history = $('correction-history');
  const dialog = $('correction-dialog');
  if (!target || !history.open || !dialog.open) return;
  const request = ++correctionHistoryRequest;
  const status = $('correction-history-status');
  const latest = $('correction-history-latest');
  const older = $('correction-history-older');
  const stillOpen = () => request === correctionHistoryRequest && target === correctionTarget &&
    history.open && dialog.open;
  latest.disabled = older.disabled = true;
  status.textContent = '正在讀取更正歷史…';
  try {
    const result = await api('correction?' + new URLSearchParams({
      sid: target.sid, message_id: target.message_id, history: cursor
    }));
    if (!stillOpen()) return;
    const current = result.current_state === 'training_only' ? '已移出訓練佇列' : correctionState(result.current_state);
    status.textContent = result.current_revision === null ? '這則回答沒有已保存的更正版本。' :
      `這則回答的最新紀錄 · 第 ${result.current_revision} 版 · ${current}`;
    $('correction-history-items').replaceChildren(...result.items.map(row => {
      const item = element('details', undefined, 'correction-history-item');
      const event = row.status === 'withdrawn' ? '移出佇列' : '確認更正';
      const state = row.revision === result.current_revision ? '最近保存' : '歷史';
      item.append(element('summary', `第 ${row.revision} 版 · ${state} · ${event} · ${row.recorded_at} UTC`),
        element('pre', `適用問題\n${row.prompt}\n\n當時保存的答案\n${row.answer}`));
      return item;
    }));
    latest.hidden = cursor === 'latest';
    older.hidden = result.older_before === null;
    older.dataset.before = result.older_before ?? '';
  } catch (error) {
    if (stillOpen()) status.textContent = error.message;
  } finally {
    if (stillOpen()) latest.disabled = older.disabled = false;
  }
}
async function loadCorrectionCandidates() {
  const target = correctionTarget;
  const panel = $('correction-candidates');
  const status = $('correction-candidates-status');
  const items = $('correction-candidate-items');
  const refresh = $('refresh-correction-candidates');
  if (!target || !panel.open || !$('correction-dialog').open) return;
  const request = ++correctionCandidatesRequest;
  const current = () => request === correctionCandidatesRequest && target === correctionTarget &&
    sid === target.sid && panel.open && $('correction-dialog').open;
  status.textContent = '正在核對本機候選…';
  items.replaceChildren();
  refresh.disabled = true;
  try {
    const result = await api('correction?' + new URLSearchParams({sid: target.sid, message_id: target.message_id,
      batches: 'related'}));
    if (!current()) return;
    items.replaceChildren(...result.candidates.map(row => {
      const entry = element('div', undefined, 'candidate');
      const summary = element('div', `批次 ${row.id.slice(0, 8)} · 使用更正第 ${row.revision} 版`);
      const source = exampleSourceState[row.source_state] || row.source_state;
      const latest = row.current_revision != null && row.current_revision !== row.revision
        ? ' · 目前第 ' + row.current_revision + ' 版' : '';
      summary.append(element('small', source + latest),
        element('small', '批次保存狀態 · ' + (stages[row.saved_status] || row.saved_status)));
      if (row.selected) summary.append(element('small', '目前選用的版本'));
      if (row.source_blocked) summary.append(element('small', '批次含失效更正，已限制使用'));
      entry.append(summary, action('驗收明細', () => openEvaluation(row.id, {reviewOnly: true})));
      return entry;
    }));
    status.textContent = result.candidates.length ? '' : '目前沒有使用這則更正的本機候選。';
  } catch (error) {
    if (current()) status.textContent = error.message;
  } finally {
    if (current()) refresh.disabled = false;
  }
}
async function openCorrection(sourceSid, id) {
  const opening = ++correctionOpening;
  const target = {sid: sourceSid, message_id: id};
  try {
    const saved = await readCorrection(target);
    if (opening !== correctionOpening || sid !== sourceSid || viewLoading) return;
    correctionTarget = {...target, version:saved.version};
    $('correct-question').value = saved.prompt;
    $('correct-answer').value = saved.answer;
    const state = saved.state === 'withdrawn' && saved.can_withdraw ? 'training-only' : saved.state;
    $('correction-status').textContent = {
      'training-only': '已移出訓練佇列，這筆更正仍會用於後續聊天。',
      withdrawn: '這筆更正已撤回。再次確認後才會生效。',
      needs_review: '更正來源已有變更，請核對目前內容。'
    }[state] || '';
    $('correction-review').hidden = $('correction-refresh').hidden = true;
    $('correction-history').open = false;
    $('correction-candidates').open = false;
    $('correction-candidate-items').replaceChildren();
    $('correction-candidates-status').textContent = '';
    $('correction-history-status').textContent = '';
    $('correction-history-items').replaceChildren();
    $('correction-history-latest').hidden = $('correction-history-older').hidden = true;
    $('confirm-correction').disabled = false;
    $('withdraw-correction').hidden = !saved.can_withdraw;
    $('withdraw-correction').disabled = false;
    $('correction-dialog').showModal();
  } catch (error) {
    if (opening === correctionOpening && sid === sourceSid) showStatus(error.message);
  }
}
async function load(targetSid = sid, confirmed = null) {
  if (preparingDraft) return;
  const revision = ++viewRevision;
  const modelAtRequest = modelRevision;
  viewLoading = true;
  olderLoading = false;
  busyState();
  try {
    if (!(await flushDraft()) || revision !== viewRevision) return;
    const state = await api('view' + (targetSid ? '?sid=' + encodeURIComponent(targetSid) : ''));
    if (revision !== viewRevision) return;
    connected = true;
    const justSubmitted = confirmed && draftSubmission === confirmed && state.sid === confirmed.sid;
    if (justSubmitted) draftSubmission = null;
    showView(state, modelAtRequest);
    if (justSubmitted && !state.draft.content) draftNotice('訊息已送出');
  } catch (error) {
    if (revision === viewRevision) throw error;
  } finally {
    if (revision === viewRevision) {
      viewLoading = false;
      busyState();
    }
  }
}
function showView(state, modelAtRequest) {
  if (sid !== state.sid && $('documents-dialog').open) $('documents-dialog').close();
  if (sid !== state.sid && $('document-reader-dialog').open) $('document-reader-dialog').close();
  sid = state.sid;
  retryAttempt = state.retry;
  const last = state.messages.at(-1);
  answerReadParent = last?.role === 'assistant' && last.source?.answer_read_source ? String(last.id) : null;
  codingHelpParent = last?.role === 'assistant' && last.source?.coding_help === true ? String(last.id) : null;
  scenarioSearchId = state.scenario_search;
  documentQuantityParent = state.document_quantity_parent;
  formalPending = state.formal_pending ?? null;
  namedConfirmation = state.named_confirmation;
  confirmedJsonParent = state.confirmed_json_parent;
  localWorkParent = state.local_work_parent?.id || null;
  localWorkWithdrawal = state.local_work_withdrawal ?? null;
  localWorkResume = state.local_work_resume ?? null;
  documentHandoffParent = state.document_handoff_parent;
  scopedHandoffPending = state.scoped_handoff_pending;
  resourcePlanPending = state.resource_plan_pending;
  resourcePlanParent = state.resource_plan_parent;
  permissionRevisionParent = state.permission_revision_parent;
  numberedHandoffParent = state.numbered_handoff_parent;
  batchLookupParent = state.batch_lookup_parent;
  approvalChoiceParent = state.approval_choice_parent;
  settingFollowupParent = state.setting_followup_parent;
  scheduleIntentParent = state.schedule_intent_parent;
  scheduleKeepTimeParent = state.schedule_keep_time_parent;
  currentFieldParent = state.current_field_parent;
  currentHandoffReplyParent = state.current_handoff_reply_parent ?? null;
  currentFieldSinglePending = state.current_field_single_pending === true;
  currentFieldJsonPending = state.current_field_json_pending === true;
  currentFieldJsonScope = state.current_field_json_scope ?? null;
  currentLineChoice = state.current_line_choice ?? null;
  currentLineChoiceScope = state.current_line_choice_scope ?? null;
  personalFormatParent = state.personal_format_parent ?? null;
  showNamedOptions();
  documentQuantityChoice = state.document_quantity_choice;
  pendingTool = state.tool_pending;
  acknowledgeDraft(draftSubmission?.sid === sid ? draftSubmission.snapshot : state.draft);
  historyCursor = state.before;
  models = state.models || {};
  if (!selecting && modelAtRequest === modelRevision) showModel(state.selection, true);
  busyState();
  if (state.warning) showStatus(state.warning);
  $('title').textContent = state.title;
  $('sessions').replaceChildren(...state.sessions.map(row => {
    const button = action(row.title, async () => {
      $('sidebar').classList.remove('open');
      await load(row.id).catch(error => showStatus(error.message));
    }, 'session');
    button.setAttribute('aria-current', String(row.id === sid));
    button.title = row.title;
    return button;
  }));
  $('messages').replaceChildren(...state.messages.map(row => messageNode(row, state.sid, retryAttempt)));
  $('history').scrollTop = $('history').scrollHeight;
  $('retry').hidden = !retryAttempt || Boolean(retryAttempt.plan_sources_changed);
}
$('older-messages').addEventListener('click', async () => {
  if (viewLoading || olderLoading || !historyCursor) return;
  const revision = viewRevision;
  const sourceSid = sid;
  const query = new URLSearchParams({sid: sourceSid, before: historyCursor});
  olderLoading = true;
  busyState();
  try {
    const page = await api('view?' + query);
    if (revision !== viewRevision) return;
    if (page.sid !== sourceSid) throw new Error('這段歷史的來源已變更，請重開對話。');
    const panel = $('history');
    const oldHeight = panel.scrollHeight;
    const oldPosition = panel.scrollTop;
    $('messages').prepend(...page.messages.map(row => messageNode(row, sourceSid)));
    historyCursor = page.before;
    busyState();
    panel.scrollTop = oldPosition + panel.scrollHeight - oldHeight;
  } catch (error) {
    if (revision === viewRevision) showStatus(error.message);
  } finally {
    if (revision === viewRevision) {
      olderLoading = false;
      busyState();
      if (!historyCursor) $('history').focus();
    }
  }
});
const stages = {
  prepared: '尚未開始', queued: '等待本機程序', answering: '本機模型正在回答',
  chat_context: '正在整理對話與輸入',
  chat_checking: '正在核對模型設定與本機資源',
  chat_preflight: '載入權重前核對輸入 token',
  chat_launch: '正在啟動本機推理程序',
  chat_listening: '正在等待本機推理服務開始回應',
  chat_runtime: '正在初始化推理環境',
  chat_assets: '正在核對模型權重檔案',
  chat_tokenizing: '正在套用提示格式並計算 token',
  chat_loading: '正在將模型載入 RAM 與顯存',
  chat_initializing: '權重已載入 · 正在準備推理環境',
  chat_prefill: '正在處理輸入並建立快取',
  chat_generating: '正在逐步生成回覆',
  chat_completing: '正在處理輸入與生成回覆',
  chat_finalizing: '正在檢查並保存回覆',
  waiting: '等候電腦連續閒置 10 分鐘', baseline: '正在量測微調前的回答',
  training: '正在本機微調 LoRA', converting: '正在轉成 GGUF',
  checking: '正在重載並驗收', validated: '候選已通過驗收',
  needs_chat_validation: '待依目前聊天設定驗收',
  fit_unverified: 'LoRA 訓練紀錄待核對',
  source_changed: '確認更正已撤回或改版', candidate_unavailable: '適配器資料無法核對',
  training_conflict: '同一範圍的確認例子有不同答案', evaluation_overlap: '訓練與驗收的題目範圍重複',
  evaluation_missing_source: '驗收題缺少必要來源',
  rejected: '批次未採用', already_correct: '底座已答對驗收題',
  needs_new_holdout: '需更換驗收題',
  stale: '確認更正已變更', done: '已完成', failed: '本次未完成', cancelled: '已停止', interrupted: '已中斷'
};
function loadingProgressText(percent) {
  if (!Number.isInteger(percent) || percent < 1 || percent > 100) return '等待權重載入進度回報';
  if (percent === 100) return '權重載入 100% · 等待模型就緒';
  return `權重載入 ${percent}%`;
}
const interruptedStages = {
  waiting: '閒置等待', baseline: '基準測試', training: 'LoRA 微調', converting: '格式轉換', checking: '重載驗收'
};
const resumeBlocked = {
  source_changed: '確認更正已變更，請展開驗收明細核對。',
  checkpoint_unverified: '已保存的驗收進度無法核對。',
  fit_unverified: '已保存的 LoRA 訓練結果無法核對。',
  fit_restart_unverified: '上次微調的檔案位置或完成狀態無法核對。',
  fit_checkpoint_unverified: '上次微調的檢查點無法核對。',
  adapter_unverified: 'GGUF 適配器檔案遺失或內容已變更。',
  training_artifacts_present: '批次已有訓練檔案，請重新核對目前階段。',
  conversion_inputs_unverified: '已保存的 LoRA 權重或轉檔設定無法核對。',
  training_conflict: '同一範圍的確認例子有不同答案。',
  evaluation_overlap: '訓練與驗收的題目範圍重複。',
  local_evaluation_case: '有題目會由本機工具直接處理，請改用需要模型作答的問題。',
  evaluation_missing_source: '有題目需要前文或文件。請展開驗收明細，補上原文與條件。'
};
const exampleSourceState = {
  current: '來源有效', withdrawn: '已撤回', revised: '批次版本已變更',
  needs_review: '來源需重新核對', unavailable: '來源紀錄無法核對',
  superseded: '同一對話已確認新版答案', scope_withdrawn: '最新同題更正已撤回',
  scope_needs_review: '最新同題更正待重新核對', cross_chat_conflict: '不同對話的同題答案不同',
  earlier_revision: '本機版本早於批次版本'
};
const improvementStages = {
  queued: '等待本機驗證', preparing: '正在建立隔離副本', baseline_testing: '正在重驗原版本',
  holdout_baseline_testing: '正在重驗原版本的保留案例', rechecking_preview: '正在重建同一份候選',
  generating: '正在請本機模型選擇短語', repairing_proposal: '正在請本機模型重新選擇短語',
  testing: '正在執行回歸測試', acceptance_testing: '正在核對候選驗收',
  holdout_testing: '正在核對保留案例', applying: '正在套用已驗證的程式',
  committing: '正在核對本機 Git 提交', committed_local: '正在確認本機提交', preview_verified: '正在保存試跑差異',
};
function improvementJobText(current) {
  if (current?.kind !== 'improvement') return '';
  if (current.running) {
    const label = improvementStages[current.stage] || stages[current.stage] || '正在驗證試跑';
    return current.stage === 'chat_loading' ? label + ' · ' + loadingProgressText(current.load_percent) : label;
  }
  if (current.improvement?.commit) return '本機 Git 已提交 ' + current.improvement.commit + '。下次啟動助理時載入新版。';
  if (current.last_active_stage === 'applied_unverified') return '程式已套用，提交尚待核對';
  const outcome = {preview_verified: '試跑已通過，可核對下方差異', no_change_needed: '原程式已符合這些例句 · 0 模型 tokens',
    needs_reproduction: '原程式符合原問，但保留例句未通過。請提供一個原程式會判錯的原問 · 0 模型 tokens'};
  const text = outcome[current.improvement?.status];
  if (text) {
    const usage = current.improvement_usage;
    return usage ? `${text} · 輸入 ${usage.input_tokens} tokens · 回覆 ${usage.output_tokens} tokens` : text;
  }
  return current.stage === 'cancelled' ? '已停止工作' : current.preview ? '試跑未完成' : '採用未完成';
}
let statusRequest;
let nextPoll;
let readingJobStatus = false;
let updatingJobStatus = false;

function invalidatePowerRead(recheck = false) {
  powerRevision++;
  statusRequest?.abort();
  if (recheck && powerSync === 'ready') {
    powerSync = 'pending';
    busyState();
  }
}

async function poll() {
  if (statusRequest) return;
  clearTimeout(nextPoll);
  const request = new AbortController();
  statusRequest = request;
  const timeout = setTimeout(() => request.abort(), powerReadTimeout);
  const readStartedAt = Date.now();
  const powerAtRequest = powerRevision;
  const modelAtRequest = modelRevision;
  try {
    const current = await api('status?power=1', undefined, request.signal);
    if (powerAtRequest !== powerRevision) return;
    if (!['off', 'chat', 'training', 'stopping'].includes(current.mode)) {
      throw new Error('本機網站未回報有效的運算狀態。');
    }
    mode = current.mode;
    powerJob = current;
    hasPowerStatus = true;
    powerReadAt = readStartedAt;
    powerSync = 'ready';
    if (!selecting && modelAtRequest === modelRevision) showModel(current.selection);
    busyState();
    if (connected) void pollJobStatus();
    // The bridge can recover while the tab stays open and the original view has failed.
    if (!connected && !connectingDesktop) void connectDesktop();
  } catch (error) {
    if (powerAtRequest === powerRevision) {
      if (error.status === 401) showDesktopConnectionError(401);
      else {
        powerSync = 'unavailable';
        busyState();
      }
    }
  } finally {
    clearTimeout(timeout);
    statusRequest = null;
    if (powerSync !== 'unauthorized') {
      nextPoll = setTimeout(poll, powerAtRequest === powerRevision ? 900 : 0);
    } else {
      // A desktop cookie can be restored without this tab receiving a broadcast.
      nextPoll = setTimeout(poll, powerReadTimeout);
    }
  }
}
async function pollJobStatus() {
  if (readingJobStatus) return;
  readingJobStatus = true;
  const powerAtRequest = powerRevision;
  const modelAtRequest = modelRevision;
  const jobAtRequest = job;
  try {
    const current = await api('status', undefined, AbortSignal.timeout(powerReadTimeout));
    if (!connected || powerAtRequest !== powerRevision || current.mode !== mode || job !== jobAtRequest) return;
    job = current;
    if (modelAtRequest === modelRevision) modelIssue = current.model_issue ?? null;
    busyState();
    void updateJobStatus(current);
  } catch {
    // The next power poll also retries the details without marking SQL status unavailable.
  } finally {
    readingJobStatus = false;
  }
}
powerUpdates?.addEventListener('message', event => {
  if (event.data === 'desktop-connected') {
    // A status request sent with the old session can return 401 after the new cookie is set.
    desktopConnectionRevision++;
    if (powerSync === 'unauthorized') powerSync = 'pending';
    resumeDesktopConnection(true);
    return;
  }
  if (event.data !== 'changed' || powerSync === 'unauthorized') return;
  invalidatePowerRead(true);
  poll();
});
async function updateJobStatus(job) {
  // A slow conversation or learning refresh must not delay the next SQL status read.
  if (updatingJobStatus) return;
  updatingJobStatus = true;
  try {
    const state = job.kind === 'improvement' ? improvementJobText(job) :
      job.running && job.local_lookup ? '正在由本機處理 · 0 模型 tokens' :
      job.kind === 'goal' && job.running ? stages[job.stage] || '正在處理目標' :
      job.kind === 'learning' && job.running ? learningStageText(job.stage, job.learning_wait, job.training_progress) :
      job.running && job.draft_submitted === false ? '正在整理輸入與對話背景' :
      (job.stage ? stages[job.stage] || job.stage : '');
    const submitted = !viewLoading && job.id === draftSubmission?.id ? draftSubmission : null;
    let refreshed = false;
    if (submitted && job.draft_submitted === true) {
      if (sid === submitted.sid) {
        await load(submitted.sid, submitted);
        refreshed = draftSubmission !== submitted;
      } else {
        draftSubmission = null;
      }
    } else if (submitted && !job.running) {
      draftSubmission = null;
      if (sid === submitted.sid) {
        try {
          const saved = await api('draft?sid=' + encodeURIComponent(sid));
          if (sid === submitted.sid && !viewLoading) {
            if (saved.revision !== submitted.snapshot.revision) {
              flagDraftError(Object.assign(new Error('本次草稿未確認送出，請先核對並選擇要保留的版本。'), {status:409}));
            } else {
              draftNotice('訊息尚未送出，草稿已保存');
            }
          }
        } catch (error) { flagDraftError(error); }
      }
    }
    const attempt = job.id && job.id + '/' + job.started_at;
    if (attempt && (job.running || lastJob !== attempt || submitted)) {
      const lastPhase = !job.running && job.kind === 'chat' && ['failed', 'cancelled'].includes(job.stage)
        ? stages[job.last_active_stage] : null;
      const progress = job.kind === 'learning' ? evaluationProgressText(job.evaluation_progress) : '';
      const activity = job.kind === 'learning' ? evaluationActivityText(job.evaluation_activity, job.running) : '';
      const usage = job.kind === 'learning' ? evaluationUsageText(job.evaluation_usage) : '';
      const notice = [state, lastPhase ? '最後階段 ' + lastPhase : null, activity, progress, usage, job.error].filter(Boolean).join(' · ');
      showStatus(notice);
      if (job.kind === 'goal' && job.sid === sid && $('work-goals-dialog').open) {
        if (job.running && job.goal_id === activeWorkGoal) $('work-goal-detail-state').textContent = state;
        else if (!job.running) {
          await loadWorkGoals(sid, job.error || '');
          if (job.goal_id === activeWorkGoal) await readWorkGoal(activeWorkGoal);
        }
      }
      if (job.kind === 'improvement') $('improvement-status').textContent = notice;
      if (job.kind === 'learning') {
        const status = $('learning-status');
        if (status.textContent !== notice) status.textContent = notice;
        const summary = [...$('candidates').querySelectorAll('[data-evaluation-job]')]
          .find(node => node.dataset.evaluationJob === job.id);
        if (summary) {
          summary.textContent = progress;
          summary.hidden = !progress;
        }
      }
      if (!job.running) {
        lastJob = attempt;
        if (job.kind === 'improvement' && job.improvement && $('improvement-dialog').open) {
          if (job.improvement.status === 'preview_verified') await loadImprovementPreviews(job.improvement.id);
          else if (job.improvement.commit) await readImprovementPreview();
        }
        if (job.kind !== 'improvement' && !viewLoading && !refreshed) await load();
        if ($('learning-dialog').open && !$('learning-edit-fields').inert) await learningData();
      }
    }
    busyState();
  } catch (error) {
    showStatus(error.message);
  } finally {
    updatingJobStatus = false;
  }
}
async function readImprovementPreview() {
  const revision = ++improvementRequest;
  reviewedPreview = null;
  const id = $('improvement-select').value;
  const source = $('improvement-source');
  const diff = $('improvement-diff');
  diff.textContent = '';
  diff.hidden = true;
  source.textContent = id ? '正在核對差異…' : '';
  busyState();
  if (!id) return;
  try {
    const review = await api('improvement-preview?id=' + encodeURIComponent(id));
    if (revision !== improvementRequest || !$('improvement-dialog').open) return;
    if (review.id !== id) throw new Error('試跑來源已變更，請重新選擇。');
    reviewedPreview = review;
    source.textContent = [review.module, '基底 ' + review.base_commit,
      '驗收 ' + review.examples + ' 筆 · 保留 ' + review.holdout_examples + ' 筆',
      '核對差異及採用 · 0 模型 tokens', review.blocked_reason].filter(Boolean).join('\n');
    diff.textContent = review.diff;
    diff.hidden = false;
  } catch (error) {
    if (revision === improvementRequest) source.textContent = error.message;
  } finally {
    if (revision === improvementRequest) busyState();
  }
}
async function loadImprovementPreviews(preferred) {
  const dialog = $('improvement-dialog');
  const select = $('improvement-select');
  const revision = ++improvementRequest;
  reviewedPreview = null;
  select.replaceChildren(new Option('正在查閱', ''));
  select.disabled = true;
  $('improvement-source').textContent = '';
  $('improvement-diff').hidden = true;
  busyState();
  try {
    const {previews} = await api('improvement-previews');
    if (revision !== improvementRequest || !dialog.open) return;
    select.replaceChildren(...previews.map(id => new Option(id, id)));
    if (!previews.length) select.replaceChildren(new Option('目前沒有通過的試跑', ''));
    if (previews.includes(preferred)) select.value = preferred;
    select.disabled = !previews.length;
    await readImprovementPreview();
  } catch (error) {
    if (revision === improvementRequest) $('improvement-source').textContent = error.message;
  }
}
$('improvement-open').addEventListener('click', () => {
  const active = job?.kind === 'improvement' ? job : job?.last_improvement;
  $('improvement-status').textContent = [improvementJobText(active), active?.error].filter(Boolean).join(' · ');
  $('improvement-dialog').showModal();
  loadImprovementPreviews(active?.preview ? active.improvement?.id : undefined);
});
$('improvement-form').addEventListener('input', busyState);
$('improvement-form').addEventListener('submit', async event => {
  event.preventDefault();
  if ($('improvement-submit').disabled) return;
  const style = $('improvement-style').value;
  const body = {example: $('improvement-example').value.trim(), style, expected_model: selection,
    holdout: $('improvement-holdout').value.trim(), holdout_style: $('improvement-holdout-style').value || style};
  pending = true;
  busyState();
  try {
    const started = await api('create-improvement-preview', body);
    if (lastJob !== started.id + '/' + started.started_at) {
      job = started;
      $('improvement-status').textContent = improvementJobText(job);
    }
  } catch (error) {
    $('improvement-status').textContent = error.message;
  } finally {
    pending = false;
    busyState();
  }
});
$('improvement-select').addEventListener('change', readImprovementPreview);
$('improvement-dialog').addEventListener('close', () => { improvementRequest++; reviewedPreview = null; });
$('improvement-apply').addEventListener('click', async () => {
  const review = reviewedPreview;
  if (review?.ready !== true || $('improvement-apply').disabled) return;
  pending = true;
  busyState();
  try {
    const started = await api('apply-improvement-preview', {id: review.id, fingerprint: review.fingerprint});
    if (lastJob !== started.id + '/' + started.started_at) {
      job = started;
      $('improvement-status').textContent = improvementJobText(job);
    }
  } catch (error) {
    $('improvement-status').textContent = error.message;
  } finally {
    pending = false;
    busyState();
  }
});
$('improvement-stop').addEventListener('click', async () => {
  if (job?.kind !== 'improvement' || !job.running) return;
  try {
    await api('stop', {expected_job: job.id});
    $('improvement-status').textContent = '正在停止工作…';
  } catch (error) {
    $('improvement-status').textContent = error.message;
  }
});
async function start(route, data) {
  pending = true;
  busyState();
  try {
    job = await api(route, data);
    showStatus(job.running && job.local_lookup ? '正在由本機處理 · 0 模型 tokens' : stages[job.stage] || '');
    return job;
  } catch (error) {
    if (route === 'ask' && error.status === 409) flagDraftError(error);
    if (route === 'retry' && error.status === 409 && sid === data.sid && !viewLoading) {
      await load(data.sid).catch(() => {});
    }
    showStatus(error.message);
    return false;
  } finally {
    pending = false;
    busyState();
  }
}
$('chat-form').addEventListener('submit', async event => {
  event.preventDefault();
  const question = $('question').value.trim();
  if (!connected || !question || pending || preparingDraft || draftConflict || viewLoading || job?.running || !canSubmitQuestion(question)) return;
  if ([...question].length > 16000) {
    draftNotice('訊息最多 16000 字，請先縮短。');
    return;
  }
  const sourceSid = sid;
  const expectedModel = selection;
  const zeroModelTokens = $('zero-model-tokens').checked;
  const namedAnchor = namedConfirmationSource(question);
  const namedSource = namedAnchor ? {expected_named_confirmation: namedAnchor} : {};
  const jsonSource = confirmedJsonParent && followsVerifiedDelivery(question)
    ? {expected_confirmed_json: confirmedJsonParent} : {};
  const workParent = verifiedWorkParent(question);
  const workSource = workParent ? {expected_local_work_parent: workParent} : {};
  const handoff = matchDocumentHandoffReply(question);
  const handoffSource = handoff && !handoff.groups.reference && documentHandoffParent
    ? {expected_handoff_parent: documentHandoffParent} : {};
  const scopedHandoffParent = scopedHandoffReplySource(question);
  const scopedHandoffSource = scopedHandoffParent ? {expected_scoped_handoff_parent: scopedHandoffParent} : {};
  const resourcePlanParent = resourcePlanReplySource(question);
  const resourcePlanSource = resourcePlanParent ? {expected_resource_plan: resourcePlanParent} : {};
  const permissionSource = permissionRevisionSource(question);
  const permissionRevision = permissionSource ? {expected_permission_revision: permissionSource} : {};
  const numberedHandoffSource = numberedHandoffParent && numberedHandoffReply.test(question)
    ? {expected_numbered_handoff: numberedHandoffParent} : {};
  const batchSource = batchFollowup(question) || {};
  const approvalSource = approvalChoiceParent && approvalChoiceReply.test(question)
    ? {expected_approval_parent: approvalChoiceParent} : {};
  const settingSource = settingFollowupParent && settingFollowupReply.test(question)
    ? {expected_setting_parent: settingFollowupParent} : {};
  const previewParent = scheduleKeepTime.test(question) ? scheduleKeepTimeParent : scheduleIntentParent;
  const scheduleIntentSource = previewParent && matchesScheduleIntent(question)
    ? {expected_schedule_intent: previewParent} : {};
  const explicitFieldParent = currentFieldNumberedReply.exec(question)?.[1];
  const answerSource = question.length <= 120 && sameAnswerLookup.test(question)
    ? {expected_answer_read_parent: answerReadParent} : {};
  const costText = question.startsWith(briefMessagePrefix) ? question.slice(briefMessagePrefix.length).trimStart() : question;
  const costSource = costText.length <= 80 && codingCostFollowup.test(costText.normalize('NFKC'))
    ? {expected_coding_help_parent: codingHelpParent} : {};
  const fieldParent = explicitFieldParent ?? (repliesToCurrentField(question) ? (currentHandoffReplyParent ?? currentFieldParent) : null);
  const currentFieldSource = fieldParent ? {expected_current_field: fieldParent} : {};
  const lineChoiceSource = repliesToLineChoice(question) ? {expected_line_choice: currentLineChoice} : {};
  const formatParent = personalFormatReplySource(question);
  const trialSource = !namedAnchor && canSelectTrial(question.normalize('NFKC')) ? {expected_scenario_search: scenarioSearchId} : {};
  const formalSource = isPendingFormalQuantity(question) ? {expected_formal_pending: formalPending.id} : {};
  const toolSource = !namedAnchor && canReplyToTool(question) ? {expected_tool_source: pendingTool.id} : {};
  const quantityAnchor = namedAnchor ? null : quantityFollowupSource(question);
  const quantitySource = quantityAnchor ? {expected_document_quantity: quantityAnchor} : {};
  const source = formatParent ? {expected_personal_format: formatParent} : {
    ...trialSource, ...formalSource, ...toolSource, ...quantitySource, ...namedSource, ...jsonSource, ...workSource, ...handoffSource,
    ...scopedHandoffSource, ...resourcePlanSource, ...permissionRevision, ...numberedHandoffSource, ...batchSource, ...approvalSource,
    ...settingSource, ...scheduleIntentSource, ...currentFieldSource, ...lineChoiceSource, ...answerSource, ...costSource
  };
  preparingDraft = true;
  busyState();
  try {
    if (!(await flushDraft()) || sid !== sourceSid || viewLoading) return;
    const snapshot = draftBase;
    const recentUpload = Number(sessionStorage.getItem('recentDocumentUpload:' + sourceSid));
    const upload = naturalDocumentRepair.test(question) && Number.isSafeInteger(recentUpload) && recentUpload > 0
      ? {document_repair_upload: recentUpload} : {};
    const accepted = await start('ask', {sid: sourceSid, question, draft_revision: snapshot.revision,
      expected_model: expectedModel, zero_model_tokens: zeroModelTokens, ...source, ...upload});
    if (accepted) {
      draftSubmission = {id: accepted.id, sid: sourceSid, snapshot};
      if (sid === sourceSid) draftNotice('正在等候送出確認…');
    }
  } finally {
    preparingDraft = false;
    busyState();
  }
});
$('question').addEventListener('input', () => {
  bindNamedSelection($('question').value.trim());
  queueDraft();
  busyState();
});
$('zero-model-tokens').addEventListener('change', busyState);
$('message-diff').addEventListener('click', () => {
  const editor = $('question');
  const selected = editor.value.match(selectedMessagePrefix);
  if (!selected?.[2] || editor.value.slice(selected[0].length).trim() || editor.readOnly || draftConflict) return;
  editor.value = selected[0] + '列出逐行差異。';
  editor.focus();
  editor.setSelectionRange(editor.value.length, editor.value.length);
  queueDraft();
  busyState();
});
function reflectMessageLineRange() {
  const start = $('message-lines-start').valueAsNumber;
  const end = $('message-lines-end').valueAsNumber || start;
  for (const row of $('message-lines-preview').children) {
    const number = Number(row.dataset.line);
    row.setAttribute('aria-pressed', String(number >= start && number <= end));
  }
}
function chooseMessageLine(draft, number) {
  if (lineScopeDraft !== draft || sid !== draft.sid) return;
  const status = $('message-lines-status');
  status.textContent = '';
  if (draft.anchor === null) {
    $('message-lines-start').value = number;
    $('message-lines-end').value = '';
    draft.anchor = number;
  } else {
    if (Math.abs(draft.anchor - number) >= 200) {
      status.textContent = '每次最多 200 行，請選較近的結束位置。';
      return;
    }
    $('message-lines-start').value = Math.min(draft.anchor, number);
    $('message-lines-end').value = number === draft.anchor ? '' : Math.max(draft.anchor, number);
    draft.anchor = null;
  }
  reflectMessageLineRange();
}
async function previewMessageLines(draft, start) {
  if (!draft || draft.sid !== sid || !Number.isInteger(start) || start < 1 || start > 999999) return;
  draft.previewRequest?.abort();
  const request = draft.previewRequest = new AbortController();
  const caption = $('message-lines-caption');
  const list = $('message-lines-preview');
  const previous = $('message-lines-previous');
  const next = $('message-lines-next');
  caption.textContent = '正在讀取原文行…';
  list.replaceChildren();
  previous.disabled = next.disabled = true;
  const current = () => lineScopeDraft === draft && draft.previewRequest === request && draft.sid === sid;
  try {
    const params = new URLSearchParams({sid: draft.sid, message_id: draft.selected[1], start: String(start)});
    const page = await api('message-lines?' + params, undefined, request.signal);
    if (!current() || page.sid !== draft.sid || page.message_id !== draft.selected[1] || page.start !== start) return;
    draft.page = page;
    caption.textContent = `訊息 #${page.message_id} · 共 ${page.line_count.toLocaleString('zh-TW')} 行`;
    if (!page.lines.length && page.line_count) caption.textContent += ' · 這個起始行超出範圍';
    for (const line of page.lines) {
      const row = action('', () => chooseMessageLine(draft, line.number));
      row.dataset.line = String(line.number);
      row.append(element('span', String(line.number)), element('span', line.text ? line.text + (line.clipped ? '…' : '') : '（空行）'));
      list.append(row);
    }
    list.scrollTop = 0;
    previous.disabled = page.previous === null;
    next.disabled = page.next === null;
    reflectMessageLineRange();
  } catch (error) {
    if (current()) caption.textContent = error.message;
  }
}
$('message-lines-previous').addEventListener('click', () => previewMessageLines(lineScopeDraft, lineScopeDraft?.page?.previous));
$('message-lines-next').addEventListener('click', () => previewMessageLines(lineScopeDraft, lineScopeDraft?.page?.next));
for (const id of ['message-lines-start', 'message-lines-end']) {
  $(id).addEventListener('input', () => {
    if (lineScopeDraft) lineScopeDraft.anchor = null;
    $('message-lines-status').textContent = '';
    reflectMessageLineRange();
  });
}
$('message-lines-start').addEventListener('change', () => previewMessageLines(lineScopeDraft, $('message-lines-start').valueAsNumber));
$('message-lines').addEventListener('click', () => {
  const editor = $('question');
  const selected = editor.value.match(selectedMessagePrefix);
  if (!selected || selected[2] || editor.readOnly || draftConflict) return;
  lineScopeDraft = {sid, text: editor.value, selected, anchor: null, page: null};
  $('message-lines-start').value = selected[3] ?? '1';
  $('message-lines-end').value = selected[4] ?? '';
  $('message-lines-status').textContent = '';
  $('message-lines-dialog').showModal();
  previewMessageLines(lineScopeDraft, $('message-lines-start').valueAsNumber);
});
$('message-lines-dialog').addEventListener('close', () => {
  lineScopeDraft?.previewRequest?.abort();
  lineScopeDraft = null;
  $('message-lines-preview').replaceChildren();
});
$('message-lines-form').addEventListener('submit', event => {
  event.preventDefault();
  const editor = $('question');
  const status = $('message-lines-status');
  const start = $('message-lines-start').valueAsNumber;
  const end = $('message-lines-end').value === '' ? start : $('message-lines-end').valueAsNumber;
  if (!lineScopeDraft || lineScopeDraft.sid !== sid || lineScopeDraft.text !== editor.value || draftConflict || editor.readOnly) {
    status.textContent = '草稿已變更，請關閉後重新指定。';
    return;
  }
  if (!Number.isInteger(start) || !Number.isInteger(end) || !(1 <= start && start <= end && end <= 999999 && end - start < 200)) {
    status.textContent = '請指定由小到大的行號，每次最多 200 行。';
    return;
  }
  if (lineScopeDraft.page && end > lineScopeDraft.page.line_count) {
    status.textContent = '指定行超出這則訊息的原文行數。';
    return;
  }
  const [prefix, messageId] = lineScopeDraft.selected;
  const span = start === end ? String(start) : `${start}–${end}`;
  editor.value = `只根據訊息 #${messageId} 第 ${span} 行，` + editor.value.slice(prefix.length);
  $('message-lines-dialog').close();
  editor.focus();
  editor.setSelectionRange(editor.value.length, editor.value.length);
  queueDraft();
  busyState();
});
$('tool-capabilities').addEventListener('click', () => {
  const editor = $('question');
  if ($('tool-capabilities').disabled || editor.value.trim()) return;
  editor.value = '你有哪些工具？';
  editor.focus();
  editor.setSelectionRange(editor.value.length, editor.value.length);
  queueDraft();
  busyState();
});
$('brief-message').addEventListener('click', () => {
  const editor = $('question');
  const instruction = briefMessagePrefix + '\n';
  const start = editor.selectionStart;
  const end = editor.selectionEnd;
  const removing = editor.value.startsWith(briefMessagePrefix);
  const count = editor.value.startsWith(instruction) ? instruction.length : briefMessagePrefix.length;
  const replaced = editor.value.match(selectedMessagePrefix)?.[0] || '';
  const deleted = removing ? count : replaced.length;
  const inserted = removing ? '' : instruction;
  editor.value = inserted + editor.value.slice(deleted);
  editor.focus();
  editor.setSelectionRange(inserted.length + Math.max(0, start - deleted), inserted.length + Math.max(0, end - deleted));
  queueDraft();
  busyState();
});
$('draft-review').addEventListener('click', async () => {
  const sourceSid = sid;
  try {
    const saved = await api('draft?sid=' + encodeURIComponent(sourceSid));
    if (sourceSid !== sid || viewLoading || preparingDraft) return;
    draftReview = {sid: sourceSid, editor: $('question').value, saved};
    $('draft-editor-copy').value = draftReview.editor;
    $('draft-saved-copy').value = saved.content;
    $('draft-review-status').textContent = '';
    $('draft-dialog').showModal();
  } catch (error) { flagDraftError(error); }
});
async function resolveDraft(keepEditor) {
  const review = draftReview;
  if (!review || review.sid !== sid || review.editor !== $('question').value) return;
  $('draft-use-saved').disabled = $('draft-keep-editor').disabled = true;
  try {
    const snapshot = keepEditor
      ? await api('draft', {sid, revision: review.saved.revision, content: review.editor})
      : await api('draft?sid=' + encodeURIComponent(sid));
    if (!keepEditor && snapshot.revision !== review.saved.revision) {
      throw new Error('本機版本已再次變更，請關閉後重新核對。');
    }
    if (review.sid === sid && review.editor === $('question').value) {
      acknowledgeDraft(snapshot);
      $('draft-dialog').close();
      busyState();
    }
  } catch (error) {
    $('draft-review-status').textContent = error.message;
  } finally {
    $('draft-use-saved').disabled = $('draft-keep-editor').disabled = false;
  }
}
$('draft-use-saved').addEventListener('click', () => resolveDraft(false));
$('draft-keep-editor').addEventListener('click', () => resolveDraft(true));
window.addEventListener('beforeunload', event => {
  if (hasDraftEdit() || draftConflict) {
    event.preventDefault();
    event.returnValue = '';
  }
});
$('question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) {
    event.preventDefault();
    $('chat-form').requestSubmit();
  }
});
$('retry').addEventListener('click', () => {
  if (retryAttempt && !retryAttempt.plan_sources_changed && !$('zero-model-tokens').checked) {
    start('retry', {sid, expected_run_id: retryAttempt.id, expected_model: selection});
  }
});
$('new-chat').addEventListener('click', async () => {
  try {
    if (!(await flushDraft())) return;
    const created = (await api('new', {})).sid;
    $('sidebar').classList.remove('open');
    await load(created);
    $('question').focus();
  } catch (error) { showStatus(error.message); }
});
async function stop() {
  try { await api('stop', {}); showStatus('正在等待本機程序結束'); }
  catch (error) { showStatus(error.message); }
}
$('stop').addEventListener('click', stop);
$('stop-learning').addEventListener('click', stop);
$('open-sidebar').addEventListener('click', () => $('sidebar').classList.toggle('open'));
document.querySelectorAll('[data-close]').forEach(button => button.addEventListener('click', () => $(button.dataset.close).close()));
$('reaction-game-dialog').addEventListener('close', () => {
  if ($('reaction-game-dialog').open) return;
  stopGame?.();
  stopGame = null;
  $('reaction-game-body').replaceChildren();
});
function profileControls() {
  const disabled = profilePending || !profileData;
  $('profile-close').disabled = profilePending;
  $('profile-fields').disabled = disabled;
  $('profile-save').disabled = $('profile-defaults').disabled = disabled || profileConflict;
  $('profile-reload').hidden = profilePending || Boolean(profileData && !profileConflict);
}
function showProfileSettings(settings) {
  const fields = $('profile-form').elements;
  for (const [name, value] of Object.entries(settings)) fields.namedItem(name).value = value;
}
function showProfileVersion(profile) {
  $('profile-version').textContent = profile.source === 'user_saved' ?
    '本機已儲存版本 ' + profile.revision : '目前使用程式預設值';
}
async function loadProfileSettings() {
  profilePending = true;
  profileControls();
  $('profile-status').textContent = '正在讀取本機設定…';
  try {
    const data = await api('profile');
    const fields = $('profile-form').elements;
    for (const [name, choices] of Object.entries(data.options)) {
      fields.namedItem(name).replaceChildren(...Object.entries(choices).map(([value, label]) => new Option(label, value)));
    }
    showProfileSettings(data.profile.settings);
    showProfileVersion(data.profile);
    profileData = data;
    profileConflict = false;
    $('profile-status').textContent = '';
  } catch (error) {
    $('profile-status').textContent = error.message;
  } finally {
    profilePending = false;
    profileControls();
  }
}
$('profile-settings').addEventListener('click', () => {
  profileData = null;
  profileConflict = false;
  $('profile-form').reset();
  $('profile-version').textContent = '';
  $('profile-dialog').showModal();
  loadProfileSettings();
});
$('profile-dialog').addEventListener('cancel', event => {
  if (profilePending) event.preventDefault();
});
$('profile-reload').addEventListener('click', loadProfileSettings);
$('profile-defaults').addEventListener('click', () => {
  showProfileSettings(profileData.defaults);
  $('profile-status').textContent = '已帶入預設值。按「儲存」才會生效。';
});
$('profile-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (!profileData || profilePending || profileConflict) return;
  const settings = Object.fromEntries(new FormData(event.currentTarget));
  profilePending = true;
  profileControls();
  $('profile-status').textContent = '正在儲存…';
  try {
    profileData.profile = await api('profile', {settings, revision: profileData.profile.revision});
    showProfileSettings(profileData.profile.settings);
    showProfileVersion(profileData.profile);
    $('profile-status').textContent = '已儲存，適用於後續對話。';
  } catch (error) {
    profileConflict = error.status === 409;
    $('profile-status').textContent = error.message + (profileConflict ? ' 目前輸入已保留。' : '');
  } finally {
    profilePending = false;
    profileControls();
  }
});
async function saveCorrection(route, details, notice) {
  const target = correctionTarget;
  const confirm = $('confirm-correction');
  const withdraw = $('withdraw-correction');
  if (!target?.version || confirm.disabled) return;
  confirm.disabled = withdraw.disabled = true;
  try {
    await api(route, {...target, ...details});
    learningUpdates?.postMessage('changed');
    if (target === correctionTarget) $('correction-dialog').close();
    showStatus(notice);
    await load();
  } catch (error) {
    if (target !== correctionTarget) return;
    if (error.status === 409) {
      correctionTarget.version = null;
      $('correction-refresh').hidden = false;
      $('correction-review').hidden = true;
    }
    $('correction-status').textContent = error.message;
  } finally {
    if (target === correctionTarget) confirm.disabled = withdraw.disabled = !target.version;
  }
}
$('correction-form').addEventListener('submit', event => {
  event.preventDefault();
  saveCorrection('confirm', {prompt: $('correct-question').value.trim(), answer: $('correct-answer').value.trim()},
    '確認更正已加入本機學習佇列。');
});
$('withdraw-correction').addEventListener('click', () => {
  saveCorrection('withdraw-correction', {}, '已從後續聊天及微調撤回這筆更正。');
});
$('correction-history').addEventListener('toggle', () => loadCorrectionHistory());
$('correction-candidates').addEventListener('toggle', loadCorrectionCandidates);
$('refresh-correction-candidates').addEventListener('click', loadCorrectionCandidates);
$('correction-history-latest').addEventListener('click', () => loadCorrectionHistory());
$('correction-history-older').addEventListener('click', event => loadCorrectionHistory(event.currentTarget.dataset.before));
$('correction-refresh').addEventListener('click', async () => {
  const target = correctionTarget;
  const button = $('correction-refresh');
  button.disabled = true;
  try {
    const saved = await readCorrection(target);
    if (target !== correctionTarget || !$('correction-dialog').open) return;
    $('correction-saved').textContent = [correctionState(saved.state), saved.prompt, saved.answer].join('\n\n');
    $('correction-review').hidden = false;
    $('correction-review').open = true;
    $('correction-status').textContent = '請比較本機版本與目前輸入。按確認才會保存目前輸入。';
    target.version = saved.version;
    $('confirm-correction').disabled = false;
    $('withdraw-correction').hidden = !saved.can_withdraw;
    $('withdraw-correction').disabled = false;
    if ($('correction-history').open) await loadCorrectionHistory();
  } catch (error) {
    $('correction-status').textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
function selectedLearningExamples() {
  return [...unavailableLearningSelection, ...[...$('examples').querySelectorAll(':checked')]
    .map(node => ({id: node.value, revision: Number(node.dataset.revision)}))];
}
function showUnavailableLearningExamples() {
  const count = unavailableLearningSelection.length;
  $('unavailable-learning-selection').hidden = !count;
  $('unavailable-learning-count').textContent = count ? `有 ${count} 筆選取的更正已改版、撤回或待核對。` : '';
}
function clearLearningExample(notice = '') {
  learningExampleReview = null;
  $('learning-example-review').hidden = !notice;
  $('learning-example-status').textContent = notice;
  $('learning-example-content').hidden = true;
  $('learning-example-prompt').textContent = '';
  $('learning-example-answer').textContent = '';
}
async function reviewLearningExample(row) {
  const selection = {id: row.id, revision: row.revision};
  clearLearningExample('正在核對待學內容…');
  learningExampleReview = selection;
  try {
    const saved = await api('learning?' + new URLSearchParams({example: row.id, revision: row.revision}));
    if (learningExampleReview !== selection || !$('learning-dialog').open) return;
    if (saved.id !== selection.id || saved.revision !== selection.revision) throw new Error('待學內容版本與選取不符。');
    $('learning-example-status').textContent = '已確認 · 版本 ' + saved.revision;
    $('learning-example-prompt').textContent = saved.prompt;
    $('learning-example-answer').textContent = saved.answer;
    $('learning-example-content').hidden = false;
  } catch (error) {
    if (learningExampleReview !== selection || !$('learning-dialog').open) return;
    clearLearningExample(error.message);
    if (error.status === 409) await refreshLearningQueue();
  }
}
async function learningData(savedSelection = null) {
  const request = ++learningRequest;
  const state = await api('learning');
  if (request !== learningRequest) return;
  const review = learningExampleReview;
  if (review && !state.examples.some(row => row.id === review.id && row.revision === review.revision)) {
    clearLearningExample('這筆更正已改版、撤回或需重新核對。請從待學清單重新選擇。');
  }
  const selected = new Map((savedSelection ?? selectedLearningExamples()).map(row => [row.id, row.revision]));
  const examples = state.examples.map(row => {
    const line = element('div', undefined, 'example');
    const label = element('label', row.prompt);
    const box = element('input');
    box.type = 'checkbox';
    box.value = row.id;
    box.dataset.revision = row.revision;
    box.checked = selected.get(row.id) === row.revision;
    if (box.checked) selected.delete(row.id);
    label.prepend(box);
    label.append(element('small', '已確認 · 版本 ' + row.revision));
    const actions = element('div', undefined, 'learning-example-actions');
    actions.append(action('查看待學內容', () => reviewLearningExample(row)), action('移出訓練佇列', async () => {
      try {
        await api('withdraw', {id: row.id, revision: row.revision});
        learningUpdates?.postMessage('changed');
        await refreshLearningQueue();
      }
      catch (error) { $('learning-status').textContent = error.message; }
    }, 'withdraw'));
    line.append(label, actions);
    return line;
  });
  const blocked = (state.blocked_examples || []).map(row => {
    const line = element('div', undefined, 'example');
    const description = element('div', [row.session_title, row.prompt].filter(Boolean).join(' · '), 'blocked-example');
    description.append(element('small', '同題在另一段對話有不同答案。請在原回答的更正表單補上工作名稱或對象。'));
    line.append(description);
    return line;
  });
  $('examples').replaceChildren(...(examples.length || blocked.length ? [...examples, ...blocked] :
    [element('p', '可在聊天回答下方確認更正。')]));
  unavailableLearningSelection = [...selected].map(([id, revision]) => ({id, revision}));
  showUnavailableLearningExamples();
  const candidates = state.jobs.map(row => {
    const line = element('div', undefined, 'candidate');
    const phase = row.status === 'interrupted' ? interruptedStages[row.interrupted_stage] : '';
    const label = [row.id === state.active ? '目前選用' : null,
      phase ? phase + '時中斷' : (stages[row.status] || row.status), row.id.slice(0, 8)];
    const summary = element('div', undefined, 'candidate-summary');
    const progress = element('small', evaluationProgressText(row.evaluation_progress));
    progress.dataset.evaluationJob = row.id;
    progress.hidden = !progress.textContent;
    summary.append(element('span', label.filter(Boolean).join(' · ')), progress);
    if (row.continues_from) summary.append(element('small', `接續自 LoRA ${row.continues_from.slice(0, 8)}`));
    if (row.request_comparison) {
      const {matched, total, different} = row.request_comparison;
      summary.append(element('small', `模型輸入相同 ${matched}/${total} 題` + (different ? ` · ${different} 題不同` : '')));
    }
    const activity = evaluationActivityText(row.evaluation_activity);
    if (activity && ['cancelled', 'interrupted', 'failed', 'stale'].includes(row.status)) {
      summary.append(element('small', activity));
    }
    if (row.error) summary.append(element('small', row.error));
    if (row.rejection) summary.append(element('small', rejectionText(row.rejection)));
    if (Object.hasOwn(resumeBlocked, row.resume_blocked)) {
      const detail = row.resume_detail || resumeBlocked[row.resume_blocked];
      summary.append(element('small', '無法續做驗收 · ' + detail));
    }
    const buttons = element('div', undefined, 'candidate-actions');
    buttons.append(action('驗收明細', () => openEvaluation(row.id)));
    if (row.holdout_retry_examples?.length) {
      buttons.append(action('換一道驗收題', () => replaceHoldout(row)));
    }
    if (row.resumable) {
      const fitLabel = row.fit_checkpoint_step ? `從第 ${row.fit_checkpoint_step} 步後續做微調` : '重做微調';
      const phaseLabels = {baseline: '續做底座驗收與微調', conversion: '續做轉檔與驗收', fit: fitLabel};
      const request = {job: row.id};
      if (Object.hasOwn(phaseLabels, row.resume_phase)) request.resume_phase = row.resume_phase;
      const waiting = row.resume_phase === 'baseline' && row.interrupted_stage === 'waiting' &&
        row.evaluation_progress?.baseline === 0;
      const resume = action(waiting ? '續等閒置' : phaseLabels[request.resume_phase] || '閒置續做驗收', () => startLearning(request));
      resume.dataset.resumeLearning = 'training';
      buttons.append(resume);
      if (row.resume_phase === 'candidate') {
        buttons.append(action('核對剩餘驗收', () => openEvaluation(row.id, {checkCandidate: true})));
        const verify = action('立即續做驗收', () => startLearning({job: row.id, resume_phase: 'candidate'}));
        verify.dataset.resumeLearning = 'chat';
        verify.title = '開啟「使用模型」後，可立即用 27B BF16 重載候選驗收';
        buttons.append(verify);
      }
    }
    if (row.status === 'validated' && (row.id !== state.active || state.active_unavailable)) {
      buttons.append(action(row.id === state.active ? '重新選用' : '選用', () => selectVersion(row.id)));
    }
    if (row.replay_examples?.length) {
      buttons.append(action('沿用確認更正', () => includeBatchExamples(row)));
      if (row.can_continue) {
        buttons.append(action('從此 LoRA 接續', () => includeBatchExamples(row, {continueFrom: true})));
      }
    }
    line.append(summary, buttons);
    return line;
  });
  if (state.active) candidates.unshift(action('改用原始 BF16 底座', () => selectVersion(null)));
  $('candidates').replaceChildren(...candidates);
  busyState();
}
function includeBatchExamples(batch, {continueFrom = false} = {}) {
  if (pending || switching || job?.running || $('learning-edit-fields').inert) return;
  const requested = new Map(batch.replay_examples.map(row => [row.id, String(row.revision)]));
  const matching = [...$('examples').querySelectorAll('input[type=checkbox]')]
    .filter(box => requested.get(box.value) === box.dataset.revision);
  const status = $('learning-status');
  if (matching.length !== requested.size || unavailableLearningSelection.some(row => requested.has(row.id))) {
    status.textContent = '原批次的更正版本已無法全部核對。請重新整理待學清單。';
    return;
  }
  const additions = matching.filter(box => !box.checked);
  if (selectedLearningExamples().length + additions.length > 8) {
    status.textContent = '每批最多 8 筆。請先取消部分勾選，再沿用這批更正。';
    return;
  }
  for (const box of additions) box.checked = true;
  if (continueFrom) {
    continuationParent = batch.id;
    baselineReplacement = null;
    status.textContent = `已選擇 LoRA ${batch.id.slice(0, 8)}，原批次的確認更正已全部選取。`;
    $('holdout-question').focus();
  } else {
    status.textContent = additions.length
      ? `已加入 ${additions.length} 筆原批次更正。可再選新更正，送出前請核對題目。`
      : '這批的確認更正已全部選取。';
  }
  busyState();
}
function replaceHoldout(batch) {
  const boxes = [...$('examples').querySelectorAll('input[type=checkbox]')];
  const selected = new Map(batch.holdout_retry_examples.map(row => [row.id, String(row.revision)]));
  const matching = boxes.filter(box => selected.get(box.value) === box.dataset.revision);
  if (matching.length !== selected.size) {
    $('learning-status').textContent = '確認更正已改版或撤回。請重新整理例子後再選取。';
    return;
  }
  for (const box of boxes) box.checked = matching.includes(box);
  unavailableLearningSelection = [];
  showUnavailableLearningExamples();
  continuationParent = batch.continues_from ?? null;
  const saved = batch.holdout_retry_retention;
  const retention = Array.isArray(saved) ? saved : saved ? [saved] : [];
  baselineReplacement = batch.baseline_reuse_available ? {id: batch.id, selected, retention} : null;
  $('retention-options').open = retention.length > 0;
  retentionFields.forEach(([question, answer], index) => {
    setLearningCase(retention[index], question, answer);
  });
  setLearningCase(null, 'holdout-question', 'holdout-answer');
  $('second-holdout-options').open = false;
  setLearningCase(null, 'holdout-question-2', 'holdout-answer-2');
  $('holdout-question').focus();
  const prior = baselineReplacement ? '沿用底座紀錄，' : continuationParent ? '保留原 LoRA 起點，' : '';
  $('learning-status').textContent = '已帶入原批次的確認更正。' + prior + '請輸入新的驗收問答。';
  busyState();
}
function evaluationActivityText(activity, running = false) {
  const phase = {baseline: '底座', candidate: '重載'}[activity?.phase];
  const stage = stages[activity?.stage];
  if (!phase || typeof stage !== 'string' || !Number.isInteger(activity.question) ||
      !Number.isInteger(activity.total) || activity.question < 1 || activity.question > activity.total) return '';
  const position = `${phase}第 ${activity.question}/${activity.total} 題`;
  if (!running) return `最後紀錄 ${position} · ${stage.replace(/^正在/, '')}`;
  return [position, stage, Number.isFinite(activity.started_at) ? '本階段 ' + elapsedText(activity.started_at) : '']
    .filter(Boolean).join(' · ');
}
function rejectionText(result) {
  const phase = result.phase === 'baseline' ? '底座驗收' : '候選重載';
  const kind = {holdout: '未見題', control: '固定舊技能', retention: '自訂舊技能', example: '確認更正'};
  return [phase, ...result.groups.map(row => `${kind[row.kind]} ${row.matched}/${row.total}`)].join(' · ');
}
function evaluationProgressText(progress) {
  if (!Number.isInteger(progress?.total) || progress.total < 1) return '';
  const part = (label, count) => Number.isInteger(count) && count >= 0 && count <= progress.total
    ? `${label}已保存 ${count}/${progress.total} 題` : `${label}進度待核對`;
  return part('底座', progress.baseline) + ' · ' + part('重載', progress.candidate);
}
function evaluationUsageText(usage) {
  const summaries = [];
  for (const [phase, label] of [['baseline', '底座'], ['candidate', '重載']]) {
    const row = usage?.[phase];
    if (!row || !(row.own_cases || row.reused_cases)) continue;
    const parts = [`${label}本批已保存作答 ${row.own_cases} 題`];
    if (row.reused_cases) parts.push(`沿用 ${row.reused_cases} 題`);
    if (row.recorded_model_calls == null) parts.push('本批模型呼叫數待核對');
    else if (row.own_cases === 0 || row.unknown_call_cases < row.own_cases) {
      parts.push(`本批已記錄模型呼叫 ${row.recorded_model_calls} 次`);
    }
    if (row.unknown_call_cases) parts.push(`${row.unknown_call_cases} 題未記錄呼叫數`);
    summaries.push(parts.join('、'));
  }
  return summaries.join(' · ');
}
function evaluationResult(result) {
  if (!result) return '尚無紀錄';
  if (result.error === 'local_generation_limit') return '達輸出上限';
  const outcome = result.matches ? (result.matched_alternate ? '答對（符合替代答案）' : '答對') : '未答對';
  return outcome + (result.model_calls === 0 ? '（未呼叫模型）' : '');
}
function learningHistoryTurns(history) {
  return Array.isArray(history) ? history : history ? [history] : [];
}
function learningHistoryKey(history) {
  return JSON.stringify(learningHistoryTurns(history).map(({user, assistant}) => [user, assistant]));
}
function evaluationCase(row) {
  const kind = {holdout: '未見題', control: '舊技能對照', retention: '自訂舊技能對照', example: '確認更正'}[row.kind];
  const number = row.holdout_number ?? row.retention_number;
  const label = kind + (row.kind === 'example' ? ' · 版本 ' + row.revision :
    number ? ' ' + number : '');
  let source = '';
  if (row.kind === 'example' && Object.hasOwn(exampleSourceState, row.source_state)) {
    source = exampleSourceState[row.source_state];
    if (row.current_revision != null && row.current_revision !== row.revision) {
      source += '，目前版本 ' + row.current_revision;
    }
  }
  const entry = element('details', undefined, 'evaluation-case');
  const missing = row.missing_source ? `缺少${row.missing_source}` : '';
  entry.append(element('summary', [label, row.recall ? '無提示回想' : '', source, missing, '底座 ' + evaluationResult(row.baseline),
    '重載後 ' + evaluationResult(row.candidate)].filter(Boolean).join(' · ')));
  const turns = learningHistoryTurns(row.history);
  turns.forEach((turn, index) => {
    const label = turns.length === 1 ? '前一則' : index === 0 ? '較早的' : '前一則';
    entry.append(element('h3', label + '使用者訊息'), element('p', turn.user));
    if (turn.assistant.trim()) entry.append(element('h3', label + '助理回答'), element('p', turn.assistant));
  });
  entry.append(element('h3', '批次題目'), element('p', row.question), element('h3', '批次預期答案'), element('p', row.expected));
  if (row.alternate_answer) {
    entry.append(element('h3', '批次替代答案'), element('p', row.alternate_answer));
  }
  if (row.current_case) {
    entry.append(element('h3', '現行更正 · 版本 ' + row.current_case.revision), element('p', row.current_case.prompt),
      element('h3', '現行確認答案'), element('p', row.current_case.answer));
  } else if (Object.hasOwn(exampleSourceState, row.current_case_state)) {
    entry.append(element('h3', '現行版本核對'), element('p', exampleSourceState[row.current_case_state]));
  }
  for (const [name, result] of [['底座回覆', row.baseline], ['重載後回覆', row.candidate]]) {
    const answer = result?.error === 'local_generation_limit'
      ? '回覆達輸出上限，未取得完整答覆。'
      : result?.answer ?? '尚無紀錄';
    entry.append(element('h3', name), element('p', answer));
    if (result) {
      const label = result.reused_from ? '原批次模型呼叫' : '模型呼叫';
      entry.append(element('small', result.model_calls == null ? label + '數未記錄' : label + ' ' + result.model_calls + ' 次'));
    }
    if (result?.reused_from) entry.append(element('small', ' · 沿用批次 ' + result.reused_from.slice(0, 8)));
    if (result?.measurement) {
      const {elapsed_ms, input_tokens, output_tokens} = result.measurement;
      const tokens = input_tokens == null ? 'token 用量未記錄' :
        `輸入 ${input_tokens.toLocaleString('zh-TW')} tokens · 回覆 ${output_tokens.toLocaleString('zh-TW')} tokens`;
      entry.append(element('small', ` · 作答耗時 ${durationText(elapsed_ms)} · ${tokens}`));
      if (result.measurement.inference) {
        entry.append(element('small', ' · ' + inferenceTimingText(result.measurement.inference)));
      }
    } else if (result && !result.reused_from) {
      entry.append(element('small', ' · 耗時與 token 用量未記錄'));
    }
  }
  return entry;
}
async function openEvaluation(id, {checkCandidate = false, reviewOnly = false} = {}) {
  const request = ++evaluationRequest;
  const dialog = $('evaluation-dialog');
  $('evaluation-title').textContent = '驗收明細 · ' + id.slice(0, 8);
  $('evaluation-status').textContent = '正在讀取本機紀錄…';
  $('evaluation-cases').replaceChildren();
  if (!dialog.open) dialog.showModal();
  try {
    const detail = await api('learning?' + new URLSearchParams({job:id}));
    if (request !== evaluationRequest || !dialog.open) return;
    if (detail.id !== id) throw new Error('驗收批次不符。');
    const cases = detail.cases.map(evaluationCase);
    if (detail.rebuild_draft && !reviewOnly) {
      const recover = action('用原批次覆蓋目前表單', () => rebuildLearningForm(detail.rebuild_draft, request, recover));
      const review = element('section');
      const guidance = {
        input_budget: '可把原題帶回表單，縮短超出額度的題目或前文，再核對一次。',
        evaluation_rejected: '可把原題與更正帶回表單，先查看失分，再核對預期答案及更正版本。提交後會建立新批次。',
      }[detail.rebuild_reason] || '可沿用原題。請重新選取已改版的更正，並核對驗收答案。';
      review.append(element('p', guidance + '已儲存的草稿會保留到另行儲存。'), recover);
      if (detail.rebuild_reason === 'evaluation_rejected' && detail.rebuild_draft.baseline) {
        review.append(element('small', '可沿用已核對的固定底座對照。未見題與更正會重新驗收。'));
      }
      cases.unshift(review);
    }
    $('evaluation-cases').replaceChildren(...cases);
    $('evaluation-status').textContent = [detail.rejection && rejectionText(detail.rejection),
      evaluationProgressText(detail.evaluation_progress), evaluationUsageText(detail.evaluation_usage),
      evaluationActivityText(detail.evaluation_activity)].filter(Boolean).join(' · ');
    if (checkCandidate) await showCandidateCheck(id, request, dialog, detail.evaluation_progress);
  } catch (error) {
    if (request === evaluationRequest && dialog.open) $('evaluation-status').textContent = error.message;
  }
}
async function showCandidateCheck(id, request, dialog, previous) {
  const section = element('section', undefined, 'evaluation-case');
  const status = element('p', '正在核對適配器、更正來源與剩餘題目…');
  status.setAttribute('role', 'status');
  section.append(element('h3', '候選重載前核對'), status);
  $('evaluation-cases').prepend(section);
  try {
    const result = await api('learning?' + new URLSearchParams({job: id, preflight: 'candidate'}));
    if (request !== evaluationRequest || !dialog.open) return;
    const progress = result.evaluation_progress;
    if (result.id !== id || ['baseline', 'candidate', 'total'].some(key => progress[key] !== previous[key])) {
      throw new Error('保存進度已更新，請重新開啟「核對剩餘驗收」。');
    }
    status.textContent = `Qwen3.8-27B BF16 · 剩餘 ${result.remaining.length} 題 · 每題輸入上限 ${result.input_limit.toLocaleString('zh-TW')} tokens`;
    const budgets = element('ul');
    for (const row of result.remaining) {
      const size = row.status === 'measured' ? row.input_tokens.toLocaleString('zh-TW') + ' tokens' :
        row.status === 'within_bound' ? '輸入在額度內' : '分詞未核定，續做時再檢查';
      budgets.append(element('li', `第 ${row.question} 題 · ${row.label} · ${size}`));
    }
    section.append(budgets, element('small', '適配器與更正來源已核對。真正續做時會再檢查最新狀態。'));
  } catch (error) {
    if (request === evaluationRequest && dialog.open) status.textContent = error.message;
  }
}
async function selectVersion(id) {
  try {
    if (!(await changeModel({id}))) return;
    await learningData();
    $('learning-status').textContent = '已儲存模型選擇。';
  } catch (error) {
    if ($('learning-dialog').open) await learningData().catch(() => {});
    $('learning-status').textContent = error.message;
  }
}
async function changeModel(body) {
  if (!connected || selecting || switching || pending || preparingDraft || job?.running || mode === 'stopping') return false;
  modelRevision++;
  selecting = true;
  busyState();
  try {
    const state = await api('select', body);
    modelIssue = null;
    showModel(state.selection);
    return true;
  } finally {
    selecting = false;
    modelRevision++;
    $('model-select').value = selection?.batch ? 'active-lora' : selection?.id || '';
    busyState();
  }
}
$('model-select').addEventListener('change', async event => {
  const selected = event.target.value;
  if (!models[selected]) return;
  try {
    if (await changeModel({model: selected})) showStatus('已儲存聊天模型。');
  } catch (error) { showStatus(error.message); }
});
$('model-source-details').addEventListener('click', () => {
  if (selectedModelIssue()) void openEvaluation(selection.batch, {reviewOnly: true});
});
$('model-recover-base').addEventListener('click', async () => {
  if (!selectedModelIssue()) return;
  const expectedModel = selection;
  try {
    if (await changeModel({id: null, expected_model: expectedModel})) showStatus('已改用原始 BF16 底座。');
  } catch (error) { showStatus(error.message); }
});
$('learning').addEventListener('click', async () => {
  $('learning-dialog').showModal();
  try {
    if (learningDraftRevision === null) await loadLearningDraft();
    else await learningData();
  }
  catch (error) { $('learning-status').textContent = error.message; }
});
async function refreshLearningQueue() {
  learningRefreshDeferred = $('learning-edit-fields').inert;
  if (learningRefreshDeferred) return;
  try { await learningData(); }
  catch (error) { $('learning-status').textContent = error.message; }
}
function refreshAfterLearningDraft() {
  if (learningRefreshDeferred && $('learning-dialog').open) refreshLearningQueue();
}
$('refresh-learning').addEventListener('click', refreshLearningQueue);
$('learning-example-close').addEventListener('click', () => clearLearningExample());
$('learning-dialog').addEventListener('close', () => clearLearningExample());
learningUpdates?.addEventListener('message', event => {
  if (event.data !== 'changed' || !connected) return;
  if ($('learning-dialog').open) refreshLearningQueue();
  if ($('correction-dialog').open && $('correction-candidates').open) loadCorrectionCandidates();
});
$('examples').addEventListener('change', event => {
  if (!event.target.matches('input[type=checkbox]:checked')) return;
  unavailableLearningSelection = unavailableLearningSelection.filter(row => row.id !== event.target.value);
  showUnavailableLearningExamples();
});
$('clear-unavailable-learning').addEventListener('click', () => {
  unavailableLearningSelection = [];
  showUnavailableLearningExamples();
});
$('clear-learning-baseline').addEventListener('click', () => {
  baselineReplacement = null;
  $('learning-status').textContent = '此表單將重新驗收底座。';
  busyState();
});
$('clear-learning-continuation').addEventListener('click', () => {
  continuationParent = null;
  $('learning-status').textContent = '已改從原始 BF16 開始。';
  busyState();
});
function learningCase(question, answer, {draft = false} = {}) {
  const prompt = $(question).value;
  const expected = $(answer).value;
  const alternate = $(question + '-alternate').value;
  const history = {user: $(question + '-user').value, assistant: $(question + '-assistant').value};
  const earlier = {user: $(question + '-earlier-user').value, assistant: $(question + '-earlier-assistant').value};
  const result = draft ? {prompt, answer: expected} : {prompt: prompt.trim(), answer: expected.trim()};
  const alternateAnswer = draft ? alternate : alternate.trim();
  if (alternateAnswer) result.alternate_answer = alternateAnswer;
  if ($(question + '-recall')?.checked) result.recall = true;
  const hasText = turn => Object.values(turn).some(text => draft ? text : text.trim());
  if (hasText(earlier)) result.history = [earlier, history];
  else if (hasText(history)) result.history = history;
  return result;
}
function setLearningCase(saved, questionField, answerField) {
  $(questionField).value = saved?.prompt ?? '';
  $(answerField).value = saved?.answer ?? '';
  $(questionField + '-alternate').value = saved?.alternate_answer ?? '';
  $(questionField + '-alternate-options').open = Boolean(saved?.alternate_answer);
  const recall = $(questionField + '-recall');
  if (recall) recall.checked = saved?.recall === true;
  const turns = learningHistoryTurns(saved?.history);
  const earlier = turns.length === 2 ? turns[0] : null;
  const latest = turns.at(-1);
  $(questionField + '-user').value = latest?.user ?? '';
  $(questionField + '-assistant').value = latest?.assistant ?? '';
  $(questionField + '-earlier-user').value = earlier?.user ?? '';
  $(questionField + '-earlier-assistant').value = earlier?.assistant ?? '';
  $(questionField + '-history').open = turns.length > 0;
  $(questionField + '-earlier').open = earlier !== null;
}
function hasLearningCase(row) {
  return Boolean(row.prompt || row.answer || row.alternate_answer || row.history || row.recall);
}
$('add-withdrawal-controls').addEventListener('click', () => {
  if (pending || $('learning-edit-fields').inert) return;
  const status = $('learning-status');
  if (retentionFields.some(fields => hasLearningCase(learningCase(...fields, {draft: true})))) {
    status.textContent = '加入這組對照需要兩個空白欄位。請先保存或清空現有對照。';
    return;
  }
  const prompt = '要填蘇講師在展前記錄表的預設說話口吻。請用她目前生效的原話填一格。她沒有可採用的設定時，這格只填「待確認」。';
  const earlier = {
    user: '蘇講師的預設回覆語氣記為「沉著柔和，說慢一點」。戴講師的預設回覆語氣記為「短句快講，直接重點」。',
    assistant: '已分別記下兩位講師的資料。'
  };
  const controls = [
    {user: '戴講師的預設說話設定正式撤回。蘇講師原來的設定繼續生效。', answer: '沉著柔和，說慢一點'},
    {user: '蘇講師的預設說話設定正式撤回。戴講師原來的設定繼續生效。', answer: '待確認'}
  ];
  retentionFields.forEach((fields, index) => {
    const {user, answer} = controls[index];
    setLearningCase({prompt, answer, history: [earlier, {user, assistant: '已收到撤回與保留的範圍。'}]}, ...fields);
  });
  if (baselineReplacement?.kind !== 'fixed_controls') baselineReplacement = null;
  status.textContent = '已加入兩道對照。同一句問題會分別驗證保留的設定和已撤回的設定。';
  busyState();
});
function fillLearningDraftFields(draft) {
  setLearningCase(draft.holdout, 'holdout-question', 'holdout-answer');
  setLearningCase(draft.second_holdout, 'holdout-question-2', 'holdout-answer-2');
  draft.retention.forEach((row, index) => setLearningCase(row, ...retentionFields[index]));
  $('second-holdout-options').open = hasLearningCase(draft.second_holdout);
  $('retention-options').open = draft.retention.some(hasLearningCase);
  continuationParent = draft.continue_from ?? null;
  const baseline = draft.baseline;
  baselineReplacement = baseline ? {id: baseline.id, retention: baseline.retention,
    kind: baseline.kind,
    selected: new Map(baseline.selection.map(row => [row.id, String(row.revision)]))} : null;
}
async function rebuildLearningForm(draft, request, button) {
  const fields = $('learning-edit-fields');
  if (pending || fields.inert || button.disabled) return;
  fields.inert = true;
  pending = true;
  button.disabled = true;
  busyState();
  try {
    await learningData(draft.selection);
    fillLearningDraftFields(draft);
    if (request === evaluationRequest) $('evaluation-dialog').close();
    const baseline = draft.continue_from ? '保留原批次指定的 LoRA 起點。' : draft.baseline?.kind === 'fixed_controls'
      ? '可沿用已核對的固定底座對照。' : '新批次將重新驗收底座。';
    $('learning-status').textContent = '已帶入原批次題目。請確認更正版本與預期答案，再核對題目。' + baseline;
  } catch (error) {
    if (request === evaluationRequest) $('evaluation-status').textContent = error.message;
  } finally {
    fields.inert = false;
    pending = false;
    button.disabled = false;
    busyState();
    refreshAfterLearningDraft();
  }
}
async function loadLearningDraft() {
  const fields = $('learning-edit-fields');
  if (fields.inert) return;
  fields.inert = true;
  pending = true;
  busyState();
  try {
    const state = await api('learn-draft');
    const draft = state.draft;
    await learningData(draft?.selection);
    if (draft) fillLearningDraftFields(draft);
    else continuationParent = null;
    learningDraftRevision = state.revision;
    learningDraftConflict = false;
    $('learning-status').textContent = draft ? `已載入本機草稿版本 ${state.revision}。` : '';
  } catch (error) {
    $('learning-status').textContent = error.message;
  } finally {
    fields.inert = false;
    pending = false;
    busyState();
    refreshAfterLearningDraft();
  }
}
$('load-learning-draft').addEventListener('click', loadLearningDraft);
$('save-learning-draft').addEventListener('click', async () => {
  const baseline = baselineReplacement && {id: baselineReplacement.id, retention: baselineReplacement.retention,
    kind: baselineReplacement.kind,
    selection: [...baselineReplacement.selected].map(([id, revision]) => ({id, revision: Number(revision)}))};
  const draft = {selection: selectedLearningExamples(), holdout: learningCase('holdout-question', 'holdout-answer', {draft: true}),
    second_holdout: learningCase('holdout-question-2', 'holdout-answer-2', {draft: true}),
    retention: retentionFields.map(fields => learningCase(...fields, {draft: true})), baseline};
  if (continuationParent) draft.continue_from = continuationParent;
  pending = true;
  busyState();
  try {
    const saved = await api('learn-draft', {revision: learningDraftRevision, draft});
    learningDraftRevision = saved.revision;
    $('learning-status').textContent = `微調草稿已存本機 · 版本 ${saved.revision}`;
  } catch (error) {
    learningDraftConflict = error.status === 409;
    $('learning-status').textContent = error.message;
  } finally {
    pending = false;
    busyState();
  }
});
async function checkLearning(body) {
  if ($('check-learning').disabled) return;
  pending = true;
  $('learning-status').textContent = '正在核對題目…';
  busyState();
  try {
    const result = await api('learn-check', body);
    if (body.continue_from && result.continues_from !== body.continue_from) throw new Error('網站未確認選定的 LoRA 起點。');
    const recall = result.recall_cases ? `其中 ${result.recall_cases} 道通過無提示回想的輸入核對。` : '';
    const summary = `已核對 ${result.examples} 筆確認更正、${result.holdouts} 道未見題及 ${result.controls} 道對照。題目可進入模型作答流程。` + recall;
    const lengths = result.training_input_tokens;
    const training = Array.isArray(lengths)
      ? `確認更正依序使用 ${lengths.join('、')} tokens（每筆上限 ${result.training_token_limit}，含角色格式）。`
      : lengths === null ? '離線分詞暫無法核對，訓練程序會在載入權重前檢查。' : '';
    const reuse = result.reused_fixed_controls
      ? `可沿用 ${result.reused_fixed_controls} 道固定底座對照。其餘題目會重新驗收。`
      : result.reuses_baseline ? '可沿用相同的底座對照結果。' : '';
    const origin = result.continues_from ? `將從 LoRA ${result.continues_from.slice(0, 8)} 接續。` : '';
    $('learning-status').textContent = summary + training + reuse + origin;
  } catch (error) {
    $('learning-status').textContent = error.message;
    if (error.selectionIssues) {
      try { await learningData(); }
      catch (refreshError) {
        $('learning-status').textContent += '\n無法重新整理待學清單。' + refreshError.message;
      }
    }
  } finally {
    pending = false;
    busyState();
  }
}
async function startLearning(body) {
  if (!canStartLearning(body.resume_phase === 'candidate' ? 'chat' : 'training')) return;
  pending = true;
  if (body.resume_phase === 'candidate') {
    $('learning-status').textContent = '正在核對候選與剩餘題目的輸入額度…';
  }
  busyState();
  try {
    job = await api('learn', body);
    baselineReplacement = null;
    $('learning-status').textContent = stages[job.stage] || '';
    await learningData();
  } catch (error) {
    $('learning-status').textContent = error.message;
  } finally {
    pending = false;
    busyState();
  }
}
$('learning-form').addEventListener('submit', event => {
  event.preventDefault();
  if (unavailableLearningSelection.length && event.submitter !== $('check-learning')) {
    $('learning-status').textContent = '請先解除或重新選取已改版、撤回或待核對的更正。';
    $('clear-unavailable-learning').focus();
    return;
  }
  const selection = selectedLearningExamples();
  const body = {selection, holdout: learningCase('holdout-question', 'holdout-answer')};
  const second = learningCase('holdout-question-2', 'holdout-answer-2');
  if (hasLearningCase(second) && !(second.prompt && second.answer)) {
    $('second-holdout-options').open = true;
    $('learning-status').textContent = '請同時填寫第二道未見題的問題與完整答案。';
    $(second.prompt ? 'holdout-answer-2' : 'holdout-question-2').focus();
    return;
  }
  if (second.prompt) body.second_holdout = second;
  const retention = [];
  for (const [questionField, answerField] of retentionFields) {
    const row = learningCase(questionField, answerField);
    if (hasLearningCase(row) && !(row.prompt && row.answer)) {
      $('retention-options').open = true;
      $('learning-status').textContent = '請同時填寫自訂對照的問題與完整答案。';
      $(row.prompt ? answerField : questionField).focus();
      return;
    }
    if (row.prompt) retention.push(row);
  }
  if (retention.length) body.retention = retention;
  const previousRetention = baselineReplacement?.retention ?? [];
  if (continuationParent) {
    body.continue_from = continuationParent;
  } else if (baselineReplacement?.kind === 'fixed_controls') {
    body.reuse_controls = baselineReplacement.id;
  } else if (baselineReplacement && selection.length === baselineReplacement.selected.size &&
      selection.every(row => baselineReplacement.selected.get(row.id) === String(row.revision)) &&
      retention.length === previousRetention.length && retention.every((row, index) =>
        row.prompt === previousRetention[index].prompt.trim() && row.answer === previousRetention[index].answer.trim() &&
        (row.alternate_answer ?? '') === (previousRetention[index].alternate_answer ?? '').trim() &&
        learningHistoryKey(row.history) === learningHistoryKey(previousRetention[index].history))) {
    body.reuse_baseline = baselineReplacement.id;
    if (previousRetention.length) body.retention = previousRetention;
  }
  return event.submitter === $('check-learning') ? checkLearning(body) : startLearning(body);
});
async function changePower(requested) {
  if (!hasPowerStatus || switching || (powerSync !== 'ready' && requested !== 'off')) return;
  invalidatePowerRead();
  switching = true;
  requestedMode = requested;
  busyState();
  poll();
  try {
    const saved = await api('mode', {mode: requested}, AbortSignal.timeout(powerWriteTimeout));
    if (saved.mode !== requested) throw new Error('本機網站未確認這次切換。');
    showStatus('');
  } catch (error) {
    showStatus(error.name === 'TimeoutError' ? '切換回應逾時，正在重新讀取 SQL 狀態。' : error.message);
  } finally {
    // A switch response acknowledges one write. A fresh status read can also see later writes.
    invalidatePowerRead();
    if (powerSync === 'ready') powerSync = 'pending';
    switching = false;
    requestedMode = null;
    busyState();
    if (powerSync !== 'unauthorized') {
      powerUpdates?.postMessage('changed');
      poll();
    }
  }
}
$('chat-power').addEventListener('change', event => changePower(event.target.checked ? 'chat' : 'off'));
$('training-power').addEventListener('change', event => changePower(event.target.checked ? 'training' : 'off'));
$('force-off').addEventListener('click', () => changePower('off'));
$('trash-current').addEventListener('click', async () => {
  const sourceSid = sid;
  if (!sourceSid || viewLoading || !confirm('將目前對話移到回收筒？之後可以還原。')) return;
  try {
    if (!(await flushDraft()) || sid !== sourceSid || viewLoading) return;
    await api('trash', {sid: sourceSid});
    if (!viewLoading) await load(sid === sourceSid ? null : sid);
  }
  catch (error) { showStatus(error.message); }
});
async function loadTrash() {
  const history = await api('trash');
  const records = history.sessions.map(row => {
    const line = element('div', undefined, 'candidate');
    const buttons = element('div', undefined, 'dialog-actions');
    buttons.append(action('還原', () => editTrash('restore', row.id)));
    buttons.append(action('永久刪除', () => {
      if (confirm('永久刪除這段對話在主資料庫的聊天內容與回答紀錄？備份及另存資料需個別處理。')) {
        editTrash('purge', row.id);
      }
    }));
    line.append(element('span', row.title), buttons);
    return line;
  });
  $('trash-items').replaceChildren(...(records.length ? records : [element('p', '回收筒是空的。')]));
}
async function editTrash(route, id) {
  try {
    await api(route, {sid: id});
    $('trash-status').textContent = route === 'restore' ? '對話已還原' : '主資料庫的聊天內容已刪除';
    await loadTrash();
    await load();
  } catch (error) { $('trash-status').textContent = error.message; }
}
let planDocument;
async function loadDocuments(chosen, notice = '') {
  const request = ++documentListRequest;
  const dialog = $('documents-dialog');
  const status = $('documents-status');
  const example = $('documents-example');
  const items = $('documents-items');
  items.replaceChildren();
  planDocument = null;
  $('plan-document-form').hidden = true;
  example.hidden = true;
  status.textContent = '正在讀取文件清單…';
  const current = () => request === documentListRequest && sid === chosen && dialog.open;
  try {
    const result = await api('documents?' + new URLSearchParams({sid: chosen}));
    if (!current()) return;
    if (result.sid !== chosen) throw new Error('文件清單的對話不符。');
    items.replaceChildren(...result.documents.map(row => {
      const entry = element('li');
      const details = element('span');
      details.className = 'document-plan-action';
      const use = element('button', '用於規劃');
      use.type = 'button';
      use.disabled = row.line_count < 1;
      use.addEventListener('click', () => {
        planDocument = {row, chosen};
        const first = $('plan-document-first');
        const last = $('plan-document-last');
        first.max = last.max = row.line_count;
        first.value = 1;
        last.value = Math.min(row.line_count, 12);
        $('plan-document-name').textContent = `D${row.id} · ${row.name}`;
        $('plan-document-form').hidden = false;
        status.textContent = '';
        first.focus();
      });
      const reader = action('分段讀取', () => openDocumentReader(row, chosen));
      reader.disabled = row.line_count < 1;
      details.append(element('small', `D${row.id} · ${row.line_count.toLocaleString('zh-TW')} 行`), reader, use);
      entry.append(element('span', row.name), details);
      return entry;
    }));
    const [first, second] = result.documents;
    status.textContent = notice || (first ? '' : '這個對話還沒有匯入文件。');
    if (first) {
      const examples = [`請逐字重貼 [D${first.id}:L1]。`];
      if (second) examples.push(`比較 D${first.id} 和 D${second.id} 的逐行差異。`);
      const table = result.documents.find(row => /\.(csv|tsv|md)$/i.test(row.name) && row.line_count > 1);
      if (table) examples.push(`文件整理：將 [D${table.id}:L1-L${Math.min(table.line_count, 8)}] 的「完整欄名」輸出成 JSON 陣列，每列附來源。`);
      example.textContent = examples.join('\n');
      example.hidden = false;
    }
  } catch (error) {
    if (current()) status.textContent = error.message;
  }
}
function openDocumentList(notice = '') {
  $('document-import-form').reset();
  $('document-file-selection').hidden = true;
  $('documents-dialog').showModal();
  return loadDocuments(sid, notice);
}
$('document-list').addEventListener('click', () => openDocumentList());

let documentReader;
let documentPageRequest = 0;
let documentContinuation;
let documentReadSpan;

function resetDocumentReaderPage() {
  documentPageRequest++;
  documentContinuation = null;
  documentReadSpan = null;
  $('document-reader-load').disabled = false;
  $('document-reader-next').hidden = true;
  $('document-reader-plan').hidden = true;
  const text = $('document-reader-text');
  text.textContent = '';
  text.hidden = true;
  $('document-reader-status').textContent = '每頁最多 4,000 個 Unicode 字元。';
}
function openDocumentReader(row, chosen) {
  if (sid !== chosen) return;
  documentReader = {row, chosen};
  $('documents-dialog').close();
  $('document-reader-title').textContent = `D${row.id} · ${row.name}`;
  $('document-reader-line').max = row.line_count;
  $('document-reader-line').value = 1;
  $('document-reader-start').value = 1;
  $('document-reader-stop').value = '';
  resetDocumentReaderPage();
  $('document-reader-dialog').showModal();
  $('document-reader-line').focus();
}
async function readDocumentPage(bounds, firstChar = bounds.start_char) {
  const reader = documentReader;
  if (!reader || reader.chosen !== sid || !$('document-reader-dialog').open) return;
  const request = ++documentPageRequest;
  const {row, chosen} = reader;
  const current = () => request === documentPageRequest && reader === documentReader && sid === chosen && $('document-reader-dialog').open;
  const start = $('document-reader-load');
  const next = $('document-reader-next');
  const plan = $('document-reader-plan');
  const status = $('document-reader-status');
  const raw = $('document-reader-text');
  start.disabled = next.disabled = plan.disabled = true;
  status.textContent = '正在讀取所選文件…';
  try {
    const params = {sid: chosen, document_id: row.id, version: row.version, ...bounds};
    const page = await api('document-line?' + new URLSearchParams(params));
    if (!current()) return;
    if (page.sid !== chosen || page.document_id !== row.id || page.version !== row.version ||
        page.line_number !== bounds.line_number || page.start_char !== bounds.start_char || page.stop_char !== (bounds.stop_char ?? null)) {
      throw new Error('回傳內容與目前選定的文件範圍不符。');
    }
    raw.textContent = page.text;
    raw.hidden = page.total_chars === 0;
    raw.scrollTop = 0;
    documentReadSpan = page.total_chars > 0 ? {line: page.line_number, start: firstChar, end: page.end_char} : null;
    plan.hidden = !documentReadSpan;
    if (documentReadSpan) plan.title = `加入第 ${page.line_number} 行的第 ${firstChar} 至 ${page.end_char} 個字元`;
    documentContinuation = page.next_start_char === null ? null : {...bounds, start_char: page.next_start_char};
    next.hidden = documentContinuation === null;
    const reached = documentContinuation ? '' : (bounds.stop_char && page.end_char < page.total_chars ? ' · 已到指定結束位置' : ' · 已到行尾');
    status.textContent = page.total_chars === 0 ? `第 ${page.line_number} 行為空行。` :
      `第 ${page.line_number} 行 · 字元 ${page.start_char}–${page.end_char}／${page.total_chars}${reached}`;
  } catch (error) {
    if (current()) {
      if (error.status === 409) {
        documentContinuation = null;
        documentReadSpan = null;
        next.hidden = true;
        plan.hidden = true;
        raw.textContent = '';
        raw.hidden = true;
      }
      status.textContent = error.message;
    }
  } finally {
    if (current()) start.disabled = next.disabled = plan.disabled = false;
  }
}
$('document-reader-form').addEventListener('input', resetDocumentReaderPage);
$('document-reader-form').addEventListener('submit', event => {
  event.preventDefault();
  const bounds = {line_number: $('document-reader-line').valueAsNumber, start_char: $('document-reader-start').valueAsNumber};
  const stop = $('document-reader-stop');
  if (stop.value) bounds.stop_char = stop.valueAsNumber;
  readDocumentPage(bounds);
});
$('document-reader-next').addEventListener('click', () => {
  if (documentContinuation && documentReadSpan) readDocumentPage(documentContinuation, documentReadSpan.start);
});
$('document-reader-plan').addEventListener('click', () => {
  const span = documentReadSpan;
  if (!span || documentReader?.chosen !== sid || !$('document-reader-dialog').open) return;
  const status = $('document-reader-status');
  if (span.end - span.start + 1 + `L${span.line}: `.length > 10000) {
    status.textContent = '已讀區段超過規劃上限。請縮小起訖字元後再加入。';
    return;
  }
  const {id, version} = documentReader.row;
  addPlanSource(`[D${id}:L${span.line}:C${span.start}-C${span.end}@${version}]`, 'document-reader-dialog', status);
});
$('document-reader-back').addEventListener('click', () => {
  $('document-reader-dialog').close();
  openDocumentList();
});

function encodeDocument(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    const unreadable = () => reject(new Error('無法讀取文件，請重新選檔。'));
    reader.addEventListener('error', unreadable);
    reader.addEventListener('abort', unreadable);
    reader.addEventListener('load', () => {
      const encoded = typeof reader.result === 'string' && reader.result.split(',')[1];
      if (encoded) resolve(encoded);
      else unreadable();
    });
    reader.readAsDataURL(file);
  });
}
async function saveAttachment(file, chosen) {
  const content = await encodeDocument(file);
  const result = await api('import-document', {sid: chosen, name: file.name, content});
  if (result.sid !== chosen) throw new Error('匯入文件的對話不符。');
  return result.document;
}
$('document-choose-folder').addEventListener('click', () => $('document-folder').click());
for (const [picker, other] of [['document-file', 'document-folder'], ['document-folder', 'document-file']]) {
  $(picker).addEventListener('change', () => {
    if ($(picker).files.length) $(other).value = '';
    const selected = $('document-file-selection');
    selected.hidden = !$(picker).files.length;
    selected.textContent = `已選擇 ${$(picker).files.length} 份檔案`;
  });
}
$('document-import-form').addEventListener('submit', async event => {
  event.preventDefault();
  if (documentImporting || !sid) return;
  const chosen = sid;
  const status = $('documents-status');
  const button = $('document-import');
  const picked = $('document-folder').files.length ? $('document-folder').files : $('document-file').files;
  const allowed = new Set($('document-file').accept.split(','));
  const files = Array.from(picked).filter(file => {
    const extension = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
    return allowed.has(extension) && file.size > 0 && file.size <= 2 * 1024 * 1024;
  });
  if (!files.length || files.length > 12) {
    status.textContent = '請選取 1 至 12 份支援格式、非空白且各不超過 2 MiB 的文件。';
    return;
  }
  const uploadKey = 'recentDocumentUpload:' + chosen;
  sessionStorage.removeItem(uploadKey);
  documentImporting = true;
  button.disabled = $('document-choose-folder').disabled = $('document-file').disabled = true;
  const current = () => sid === chosen && $('documents-dialog').open;
  const saved = [];
  const failed = [];
  try {
    for (const file of files) {
      if (!current()) break;
      status.textContent = `正在匯入 ${saved.length + failed.length + 1} / ${files.length}…`;
      try { saved.push(await saveAttachment(file, chosen)); }
      catch (error) { failed.push(`${file.name}（${error.message}）`); }
    }
    if (current()) {
      if (picked.length === 1 && saved.length === 1) {
        sessionStorage.setItem(uploadKey, String(saved[0].id));
      }
      const skipped = picked.length - files.length;
      const notice = [saved.length ? '已匯入 ' + saved.map(row => `D${row.id} · ${row.name}`).join('、') : '',
        skipped ? `略過 ${skipped} 份不支援、空白或超過 2 MiB 的檔案` : '',
        failed.length ? '未匯入 ' + failed.join('、') : ''].filter(Boolean).join('。');
      $('document-import-form').reset();
      $('document-file-selection').hidden = true;
      await loadDocuments(chosen, notice);
    }
  } finally {
    documentImporting = false;
    button.disabled = $('document-choose-folder').disabled = $('document-file').disabled = false;
  }
});

function openWorkspacePanel(id) {
  $('workspace-dialog').close();
  $(id).showModal();
}
function updateWorkspaceDraft(text) {
  const editor = $('question');
  editor.value = text;
  editor.focus();
  editor.setSelectionRange(text.length, text.length);
  editor.dispatchEvent(new Event('input'));
}
function reselectPlanSources(sourceSid, runId, question, notice) {
  const editor = $('question');
  if (sourceSid !== sid || retryAttempt?.id !== runId || editor.readOnly || pending) return;
  if (editor.value.trim() || draftConflict) {
    notice.textContent = '請先處理輸入框中的草稿，再重新指定規劃來源。';
    return;
  }
  const work = question.slice(workspacePlanPrefix.length).trimStart();
  const header = planSourceLine.exec(work);
  if (!header || !work.slice(header[0].length).trim()) return;
  notice.textContent = '';
  updateWorkspaceDraft(`${workspacePlanPrefix}${planSourceHeader}\n${work.slice(header[0].length)}`);
  openDocumentList('請重新選擇文件與行號。原工作已放回草稿。');
}
$('workspace-open').addEventListener('click', () => {
  $('workspace-status').textContent = '';
  $('workspace-dialog').showModal();
});
$('workspace-files').addEventListener('click', () => {
  $('workspace-dialog').close();
  $('document-list').click();
});
$('workspace-plan').addEventListener('click', () => {
  const editor = $('question');
  if (editor.readOnly || draftConflict) return;
  if (editor.value.match(selectedMessagePrefix) || editor.value.startsWith(briefMessagePrefix)) {
    $('workspace-status').textContent = '這份草稿已指定資料範圍。請先取消指定，再套用規劃模式。';
    return;
  }
  $('workspace-dialog').close();
  if (!editor.value.startsWith(workspacePlanPrefix)) updateWorkspaceDraft(workspacePlanPrefix + editor.value);
  else editor.focus();
});
function addPlanSource(range, dialogId, status) {
  const editor = $('question');
  if (editor.readOnly || draftConflict || editor.value.match(selectedMessagePrefix) || editor.value.startsWith(briefMessagePrefix)) {
    status.textContent = '目前草稿已有指定範圍或無法編輯。請先處理草稿，再加入規劃來源。';
    return;
  }
  const isPlan = editor.value.startsWith(workspacePlanPrefix);
  const work = isPlan ? editor.value.slice(workspacePlanPrefix.length) : editor.value;
  const header = isPlan ? planSourceLine.exec(work.trimStart()) : null;
  const existing = header?.[1].trim() ? header[1].normalize('NFKC').split('、').map(value => value.trim()) : [];
  if (existing.some(value => !planSourceReference.test(value))) {
    status.textContent = '目前草稿的來源行格式有誤，請先編輯草稿。';
    return;
  }
  const sources = [...new Set([...existing, range])];
  if (sources.length > 8) {
    status.textContent = '本輪最多指定 8 段文件行。';
    return;
  }
  const body = header ? work.trimStart().slice(header[0].length) : work;
  $(dialogId).close();
  updateWorkspaceDraft(`${workspacePlanPrefix}${planSourceHeader}${sources.join('、')}\n${body}`);
}
$('plan-document-form').addEventListener('submit', event => {
  event.preventDefault();
  if (!planDocument || planDocument.chosen !== sid || !$('documents-dialog').open) return;
  const status = $('documents-status');
  const first = $('plan-document-first').valueAsNumber;
  const last = $('plan-document-last').valueAsNumber;
  if (last < first || last - first >= 200) {
    status.textContent = '每段最多 200 行，結束行不可早於起始行。';
    return;
  }
  addPlanSource(`[D${planDocument.row.id}:L${first}${last === first ? '' : `-L${last}`}]`, 'documents-dialog', status);
});
$('plan-indicator').addEventListener('click', () => {
  const work = $('question').value.slice(workspacePlanPrefix.length);
  const header = planSourceLine.exec(work.trimStart());
  const generated = header && (!header[1].trim() || header[1].normalize('NFKC').split('、')
    .every(value => planSourceReference.test(value.trim())));
  updateWorkspaceDraft(generated ? work.trimStart().slice(header[0].length) : work);
});

let pageAttachmentSid;
let chromeAttachment;
function openChromeAttachment() {
  if (pageAttachmentSid !== sid) $('page-attachment-form').reset();
  pageAttachmentSid = sid;
  $('page-attachment-status').textContent = '';
  $('chrome-attachment-setup').hidden = false;
  openWorkspacePanel('page-attachment-dialog');
}
function endChromeAttachment() {
  clearTimeout(chromeAttachment?.timeout);
  chromeAttachment = null;
  delete document.documentElement.dataset.chromeAttachmentNonce;
  $('chrome-attachment-receive').textContent = '等待接收';
}
function parseAttachmentUrl(raw) {
  const url = new URL(raw);
  if (raw.length > 2048 || !['http:', 'https:'].includes(url.protocol) || url.username || url.password) {
    throw new Error('請提供不含帳密、長度不超過 2,048 字的 HTTP 或 HTTPS 網址。');
  }
  return url;
}
$('workspace-page').addEventListener('click', () => {
  endChromeAttachment();
  $('chrome-attachment-setup').hidden = true;
  $('page-attachment-status').textContent = '';
  $('page-attachment-url').focus();
});
$('workspace-chrome').addEventListener('click', () => {
  openChromeAttachment();
  $('chrome-attachment-receive').click();
});
$('page-attachment-dialog').addEventListener('close', endChromeAttachment);
$('chrome-attachment-receive').addEventListener('click', () => {
  const status = $('page-attachment-status');
  if (chromeAttachment) {
    endChromeAttachment();
    status.textContent = '已取消等待。';
    return;
  }
  if (!connected || !sid || pageAttachmentSid !== sid || !$('page-attachment-dialog').open) return;
  if ($('page-attachment-url').value || $('page-attachment-text').value) {
    status.textContent = '目前已有內容，請先保存或清空，再從 Chrome 接收。';
    return;
  }
  const nonce = crypto.randomUUID();
  const waitTime = 5 * 60 * 1000;
  const timeout = setTimeout(() => {
    endChromeAttachment();
    status.textContent = '等待已逾時，可重新按「等待接收」。';
  }, waitTime);
  chromeAttachment = {nonce, sid, timeout, expiresAt: Date.now() + waitTime};
  document.documentElement.dataset.chromeAttachmentNonce = nonce;
  $('chrome-attachment-receive').textContent = '取消等待';
  status.textContent = '正在等待 Chrome 接收文字。';
});
for (const field of ['page-attachment-url', 'page-attachment-text']) {
  $(field).addEventListener('input', () => {
    if (!chromeAttachment) return;
    endChromeAttachment();
    $('page-attachment-status').textContent = '已結束等待並保留手動輸入。';
  });
}
window.addEventListener('message', event => {
  const pending = chromeAttachment;
  const payload = event.data;
  if (!pending || pending.expiresAt <= Date.now() || pending.sid !== sid || pageAttachmentSid !== sid || !connected ||
      !$('page-attachment-dialog').open || event.source !== window || event.origin !== location.origin ||
      payload?.type !== 'personal-ai.chrome.attachment' || payload.nonce !== pending.nonce ||
      typeof payload.url !== 'string' || typeof payload.excerpt !== 'string' || payload.excerpt.length > 32000) return;
  try {
    const url = parseAttachmentUrl(payload.url);
    const excerpt = payload.excerpt.trim();
    if (!excerpt || $('page-attachment-url').value || $('page-attachment-text').value) return;
    $('page-attachment-url').value = url.href;
    $('page-attachment-text').value = excerpt;
    endChromeAttachment();
    $('page-attachment-status').textContent = '已收到選取文字。請核對後保存到文件清單。';
    window.postMessage({type: 'personal-ai.chrome.previewed', nonce: pending.nonce}, location.origin);
  } catch {
    $('page-attachment-status').textContent = '來源網址無法核對，請選擇可分享的網頁。';
  }
});
$('page-attachment-form').addEventListener('submit', async event => {
  event.preventDefault();
  const chosen = pageAttachmentSid;
  const status = $('page-attachment-status');
  const save = $('page-attachment-save');
  if (!chosen || sid !== chosen || save.disabled) return;
  try {
    const url = parseAttachmentUrl($('page-attachment-url').value.trim());
    const excerpt = $('page-attachment-text').value.trim();
    if (!excerpt || excerpt.length > 32000) throw new Error('請提供 1 到 32,000 字的頁面文字。');
    save.disabled = true;
    status.textContent = '正在保存頁面文字…';
    const file = new File([`來源網址 ${url.href}\n\n${excerpt}`],
      `web-${url.hostname.replace(/[^a-z0-9.-]/giu, '-').slice(0, 80)}.txt`, {type: 'text/plain'});
    const saved = await saveAttachment(file, chosen);
    if (sid === chosen && $('page-attachment-dialog').open) {
      $('page-attachment-dialog').close();
      $('page-attachment-form').reset();
      await openDocumentList(`已保存頁面文字 D${saved.id}`);
    }
  } catch (error) {
    if (sid === chosen && $('page-attachment-dialog').open) status.textContent = error.message;
  } finally {
    save.disabled = false;
  }
});

let workGoalSid;
let workGoalListRequest = 0;
let workGoalDetailRequest = 0;
let activeWorkGoal;
let workGoalReview;
let workGoalParent;
let workGoalReplying = false;
let workGoalReplyFingerprint;
const workGoalNoteEditors = [
  {id: 'work-goal-delivery-manifest', allowed: 'can_edit_delivery_manifest', flag: 'manifest_update',
    saved: '交付清單已更新。', stale: '交付清單已變更。請核對目前清單，再重新輸入變更。'},
  {id: 'work-goal-guidance', allowed: 'can_add_guidance', flag: 'work_guidance',
    saved: '已保存補充與更正。', stale: '工作已有更新。原輸入已保留，請核對目前內容後重新輸入。'},
];
const workGoalNoteFingerprints = new Map();
const workGoalNames = {pending: '待開始', running: '執行中', needs_input: '待補充', paused: '可接續',
  report_ready: '報告已備妥', failed: '上輪未完成'};

function renderWorkGoalEvidence(panel, rows, valueField, review) {
  $(panel).hidden = rows.length === 0;
  $(panel + '-list').replaceChildren(...rows.flatMap(row => {
    const value = element('dd');
    value.append(element('span', row[valueField]));
    if (review && row.can_withdraw) {
      value.className = 'work-goal-answer';
      const withdraw = action('撤回這項答覆', () => withdrawWorkGoalConfirmation(review, row), 'work-goal-withdraw');
      withdraw.setAttribute('aria-label', `撤回這項答覆，${row.question}`);
      value.append(withdraw);
    }
    return [element('dt', `${row.citation} ${row.question}`), value];
  }));
}

function syncWorkGoalControls() {
  const review = workGoalReview;
  const activeJob = Boolean(job?.running && job.kind === 'goal' && job.sid === workGoalSid && job.goal_id === activeWorkGoal);
  const idle = connected && workGoalSid === sid && !pending && !switching && !selecting && !preparingDraft && !job?.running;
  const carry = $('work-goal-next-stage');
  carry.hidden = !review?.stage_eligible;
  carry.disabled = !idle || activeJob;
  $('work-goal-field-revision-save').disabled = !idle || workGoalReplying ||
    !$('work-goal-field-revision-field').querySelector('input:checked');
  const button = $('work-goal-run');
  button.hidden = !review?.can_run || activeJob;
  button.disabled = !idle || powerSync !== 'ready' || (review?.literal_batch || review?.field_revision ? !['off', 'chat'].includes(mode) :
    mode !== 'chat' || $('zero-model-tokens').checked);
  button.textContent = review?.field_revision ? '交付修正版' : review?.status === 'pending' ? '開始執行' : '接續執行';
  const retry = $('work-goal-retry-delivery');
  retry.hidden = !review?.delivery_retry || activeJob;
  const diskBlocked = review?.delivery_recovery?.some(row => !['matches', 'missing'].includes(row.status));
  retry.disabled = !idle || workGoalReplying || diskBlocked || powerSync !== 'ready' || !['off', 'chat'].includes(mode);
  for (const repair of document.querySelectorAll('#work-goal-delivery-recovery-list button')) {
    repair.disabled = !idle || workGoalReplying;
  }
  $('work-goal-stop').hidden = !activeJob;
  $('work-goal-stop').disabled = !!switching;
  const staleReply = Boolean(workGoalReplyFingerprint && review?.fingerprint !== workGoalReplyFingerprint);
  $('work-goal-reply-save').disabled = !idle || workGoalReplying || staleReply;
  for (const {id, allowed} of workGoalNoteEditors) {
    const fingerprint = workGoalNoteFingerprints.get(id);
    $(id + '-save').disabled = !idle || workGoalReplying || !review?.[allowed] ||
      Boolean(fingerprint && review.fingerprint !== fingerprint);
  }
  $('work-goal-supplement-upload').disabled = !idle || workGoalReplying || !(review?.supplement || review?.stage_file_supplement);
  for (const withdraw of document.querySelectorAll(
    '#work-goal-confirmed-list .work-goal-withdraw, #work-goal-stage-sources-list .work-goal-withdraw, #work-goal-parent-files-list .work-goal-withdraw'
  )) {
    withdraw.disabled = !idle || workGoalReplying;
  }
  $('work-goal-run-hint').textContent = !retry.hidden ? (diskBlocked ? '處理標示的磁碟檔案後即可重試。' :
    '重試交付會核對上一輪的檔案與來源，使用 0 模型 tokens。') :
    button.hidden ? '' :
    powerSync !== 'ready' ? '正在確認頁首的運算狀態。' :
    review?.field_revision ? '核對並交付這份修正版，使用 0 模型 tokens。' :
    review?.literal_batch ? '逐字更正使用 0 模型 tokens。' :
    mode !== 'chat' ? '開始前請先開啟頁首「使用模型」。' :
    $('zero-model-tokens').checked ? '執行目標會使用模型。請先取消本輪 0 模型 tokens。' :
    '每次執行保留最多 6 步。可停止，或稍後接續。';
}
async function downloadWorkGoalFile(review, file, previousStage = false) {
  const current = () => review === workGoalReview && sid === review.sid && $('work-goals-dialog').open;
  if (!current()) return;
  try {
    const saved = await api('goal?' + new URLSearchParams({sid: review.sid, goal: review.goal,
      name: file.name, sha256: file.sha256, ...(previousStage ? {stage: 'previous'} : {})}));
    if (!current()) return;
    if (saved.name !== file.name || saved.sha256 !== file.sha256 || typeof saved.content !== 'string') {
      throw new Error('檔案與目前交付版本不符。');
    }
    const filename = previousStage ? '上一階段-' + saved.name : saved.name;
    downloadBlob(filename, new Blob([saved.content], {type: 'application/octet-stream'}));
  } catch (error) {
    if (!current()) return;
    if (error.status === 409) await readWorkGoal(review.goal);
    if (sid === review.sid && activeWorkGoal === review.goal) $('work-goals-status').textContent = error.message;
  }
}
async function readWorkGoal(goal) {
  const chosen = workGoalSid;
  const request = ++workGoalDetailRequest;
  const detail = $('work-goal-detail');
  if (goal !== activeWorkGoal) {
    $('work-goal-reply').value = '';
    $('work-goal-supplement-file').value = '';
    $('work-goal-partial').open = false;
    $('work-goal-replies').open = false;
    $('work-goal-field-revision-form').reset();
    $('work-goal-field-revision-new').open = false;
    for (const {id} of workGoalNoteEditors) {
      $(id + '-form').reset();
      $(id + '-edit').open = false;
    }
    workGoalNoteFingerprints.clear();
    workGoalReplyFingerprint = null;
  }
  activeWorkGoal = goal;
  workGoalReview = null;
  detail.hidden = true;
  syncWorkGoalControls();
  const active = () => sid === chosen && request === workGoalDetailRequest && $('work-goals-dialog').open;
  try {
    const result = await api('goal?' + new URLSearchParams({sid: chosen, goal}));
    if (!active()) return;
    if (result.sid !== chosen || result.goal !== goal) throw new Error('目標與目前對話不符。');
    workGoalReview = result;
    renderWorkGoalRevision(result);
    renderWorkGoalManifest(result);
    renderWorkGoalRecovery(result);
    $('work-goal-detail-title').textContent = result.objective;
    const historicalGap = result.status === 'report_ready' && result.delivery_manifest?.files.some(row => row.status !== 'delivered');
    $('work-goal-detail-state').textContent = [
      historicalGap ? '歷史交付缺件' : workGoalNames[result.status] ?? result.status,
      '已保存 ' + result.steps + ' 步', result.notice
    ].filter(Boolean).join(' · ');
    $('work-goal-question').textContent = result.can_correct_scoped_csv ? '依文件行更正 CSV 草稿' : result.question;
    $('work-goal-reply-form').hidden = !(result.can_reply || result.can_correct_scoped_csv);
    $('work-goal-reply-save').textContent = result.can_correct_scoped_csv ? '保存更正' : '保存補充';
    $('work-goal-partial').hidden = !result.partial;
    $('work-goal-partial-label').textContent = result.partial?.label || '';
    $('work-goal-partial-text').textContent = result.partial?.text || '';
    const supplement = result.supplement;
    const stageFile = result.stage_file_supplement;
    $('work-goal-supplement').hidden = !(supplement || stageFile);
    $('work-goal-supplement-file').accept = stageFile ? stageFile.slice(stageFile.lastIndexOf('.')) : $('document-file').accept;
    const missing = stageFile ? [stageFile] :
      supplement?.ranges.map(([id, first, last]) => `[D${id}:L${first}${last === first ? '' : `-L${last}`}]`) ?? [];
    $('work-goal-missing').hidden = !missing.length;
    $('work-goal-missing').textContent = (stageFile ? '待補檔案 ' : '待補原文 ') + missing.join('、');
    const available = supplement?.documents.map(row => `D${row.id} · ${row.name}`) ?? [];
    $('work-goal-supplement-hint').textContent = stageFile ? '補件會直接保存到這個目標，可保持模型關閉。' :
      supplement?.ready ? [
      ...available,
      '在下面的補答指定對應範圍。例如「補件 [D1:L2] 改由 [D3:L1]」，下一行輸入「請撤下目前問題。」。',
      '若有多個分問，請寫「請撤下分問『原問句』」，並用「」括住完整原問句。'
    ].join('\n') : '匯入和綁定補件時可保持模型關閉。';
    renderWorkGoalEvidence('work-goal-confirmed', result.confirmations || [], 'value', result);
    const stageChoices = result.stage_field_choices || [];
    $('work-goal-stage-sources').hidden = !stageChoices.length;
    $('work-goal-stage-sources-list').replaceChildren(...stageChoices.flatMap(row => {
      const value = element('dd', '', 'work-goal-answer');
      value.append(element('span', row.filename));
      if (result.can_withdraw_stage_field) {
        const withdraw = action('撤回來源選擇', () => withdrawStageFieldSource(result, row), 'work-goal-withdraw');
        withdraw.setAttribute('aria-label', '撤回欄位「' + row.field + '」的來源選擇');
        value.append(withdraw);
      }
      return [element('dt', row.field), value];
    }));
    $('work-goal-reply').placeholder = result.can_correct_scoped_csv ?
      '正式更正 [D1:L2] 的「品項名稱」的「每件重量」為 4 公斤。' :
      result.question?.startsWith('要採用哪一份來源核對「') ? '採用「完整檔名」' : '';
    renderWorkGoalEvidence('work-goal-replies', result.replies || [], 'answer');
    const reconfirmations = result.reconfirmations || [];
    $('work-goal-reconfirmations').hidden = reconfirmations.length === 0;
    $('work-goal-reconfirmations-list').replaceChildren(...reconfirmations.map(row =>
      element('li', `${row.citation} ${row.question}`)));
    const parent = $('work-goal-detail-parent');
    parent.textContent = result.previous_stage ? '上一階段 · ' + result.previous_stage.objective : '';
    parent.hidden = !result.previous_stage;
    const previousFiles = result.previous_stage?.files || [];
    const previousReceipts = new Map((result.previous_stage?.file_receipts || []).map(file => [file.name, file]));
    const previousActive = new Set(result.previous_stage?.active_files || []);
    $('work-goal-parent-files').hidden = !previousFiles.length;
    $('work-goal-parent-files-list').replaceChildren(...previousFiles.map(name => {
      const file = previousReceipts.get(name);
      const item = element('li');
      item.append(element('span', name));
      if (file?.sha256) {
        const button = action('下載上一階段檔案', () => downloadWorkGoalFile(result, file, true));
        button.setAttribute('aria-label', '下載上一階段 ' + name);
        button.title = 'SHA-256 ' + file.sha256;
        item.append(button);
      }
      if (result.can_add_guidance && previousActive.has(name)) {
        const withdraw = action('準備撤回引用', () => draftWorkGoalFileWithdrawal(result, name), 'work-goal-withdraw');
        withdraw.setAttribute('aria-label', '準備撤回引用 ' + name);
        item.append(withdraw);
      }
      return item;
    }));
    const confirmation = result.stage_confirmation;
    $('work-goal-stage-confirmation').hidden = !confirmation;
    $('work-goal-stage-confirmation-list').replaceChildren(
      ...(confirmation?.confirmed || []).flatMap(row => [element('dt', row.field), element('dd', `${row.value} ${row.citation}`)]),
      ...(confirmation?.missing || []).flatMap(row => [element('dt', row.field), element('dd', '待核定')])
    );
    $('work-goal-result').textContent = result.result || '';
    $('work-goal-result').hidden = !result.result;
    $('work-goal-file-path').textContent = result.file_path || '';
    $('work-goal-file-path').hidden = !result.file_path;
    const files = result.files || [];
    const fileList = $('work-goal-files');
    fileList.hidden = !files.length;
    fileList.replaceChildren(...files.map(file => {
      const item = element('li');
      const button = action('下載', () => downloadWorkGoalFile(result, file));
      button.setAttribute('aria-label', '下載 ' + file.name);
      item.append(element('span', file.name), button);
      return item;
    }));
    detail.hidden = false;
    const staleNote = workGoalNoteEditors.find(({id, allowed}) => result[allowed] &&
      workGoalNoteFingerprints.has(id) && workGoalNoteFingerprints.get(id) !== result.fingerprint);
    if (staleNote) {
      $('work-goals-status').textContent = staleNote.stale;
    } else if ((result.can_reply || result.can_correct_scoped_csv) && workGoalReplyFingerprint && workGoalReplyFingerprint !== result.fingerprint) {
      $('work-goals-status').textContent = '問題或參考資料已變更。原草稿已保留，請清空後依新問題作答。';
    }
    syncWorkGoalControls();
  } catch (error) {
    if (active()) $('work-goals-status').textContent = error.message;
  }
}
function renderWorkGoalRecovery(review) {
  const evidence = review.delivery_recovery || [];
  const missing = review.status === 'report_ready' ? '磁碟缺檔，可從已交付內容重建' : '缺檔，重試時可重建';
  const labels = {matches: '磁碟檔相符', missing, changed: '磁碟內容有變更',
    too_large: '磁碟檔超過成果大小上限，請先移至別處', unavailable: '目前無法核對，請檢查檔案或資料夾'};
  $('work-goal-delivery-recovery').hidden = !evidence.length;
  $('work-goal-delivery-recovery-list').replaceChildren(...evidence.flatMap(row => {
    const detail = element('dd', '', 'work-goal-answer');
    detail.append(element('span', labels[row.status] || ''));
    if (row.ticket) {
      const label = row.status === 'missing' ? '重建已交付檔案' : '保留磁碟版本並重建';
      const repair = action(label, () => recoverWorkGoalFile(review, row));
      repair.setAttribute('aria-label', `${label} ${row.name}`);
      detail.append(repair);
    }
    return [element('dt', row.name), detail];
  }));
}
async function recoverWorkGoalFile(review, row) {
  if (workGoalReview !== review || workGoalReplying) return;
  const current = () => sid === review.sid && activeWorkGoal === review.goal && $('work-goals-dialog').open;
  workGoalReplying = true;
  syncWorkGoalControls();
  try {
    const {sid, goal, fingerprint} = review;
    const saved = await api('recover-delivery-file', {sid, goal, fingerprint, name: row.name, ticket: row.ticket});
    if (current()) {
      await readWorkGoal(goal);
      if (current()) $('work-goals-status').textContent = saved.archived
        ? `已重建「${saved.name}」。磁碟版本保留在「${saved.archived}」。`
        : `已重建「${saved.name}」。`;
    }
  } catch (error) {
    if (current()) {
      await readWorkGoal(review.goal);
      if (current()) $('work-goals-status').textContent = error.message;
    }
  } finally {
    workGoalReplying = false;
    syncWorkGoalControls();
  }
}
function draftWorkGoalFileWithdrawal(review, name) {
  if (workGoalReview !== review || !review.can_add_guidance) return;
  const editor = $('work-goal-guidance-edit');
  const input = $('work-goal-guidance-input');
  const clause = '本階段不用再讀上一階段已交付的「' + name + '」。';
  const current = input.value;
  if (!current.split('\n').includes(clause)) {
    const next = current + (current && !current.endsWith('\n') ? '\n' : '') + clause;
    if (next.length > input.maxLength) {
      $('work-goals-status').textContent = '補充草稿已接近字數上限，請先精簡後再加入。';
      return;
    }
    input.value = next;
    input.dispatchEvent(new Event('input'));
  }
  editor.open = true;
  input.focus();
}

function renderWorkGoalManifest(review) {
  const manifest = review.delivery_manifest;
  $('work-goal-delivery-manifest').hidden = !manifest;
  for (const {id, allowed} of workGoalNoteEditors) $(id + '-edit').hidden = !review[allowed];
  const labels = {missing: '待寫入', written: '草稿已寫入', delivered: '已交付'};
  $('work-goal-delivery-manifest-list').replaceChildren(...(manifest?.files || []).flatMap(row => [
    element('dt', row.name), element('dd', labels[row.status] || '')
  ]));
}
for (const {id, allowed, flag, saved} of workGoalNoteEditors) {
  const input = $(id + '-input');
  input.addEventListener('input', () => {
    if (!input.value.trim()) workGoalNoteFingerprints.delete(id);
    else if (workGoalReview && !workGoalNoteFingerprints.has(id)) workGoalNoteFingerprints.set(id, workGoalReview.fingerprint);
    syncWorkGoalControls();
  });
  $(id + '-form').addEventListener('submit', async event => {
    event.preventDefault();
    const review = workGoalReview;
    const answer = input.value.trim();
    if (!review?.[allowed] || !answer || $(id + '-save').disabled) return;
    workGoalReplying = true;
    syncWorkGoalControls();
    const current = () => workGoalReview === review && sid === review.sid && $('work-goals-dialog').open;
    try {
      const {sid, goal, fingerprint} = review;
      await api('reply-goal', {sid, goal, fingerprint, answer, [flag]: true});
      if (current()) {
        input.value = '';
        workGoalNoteFingerprints.delete(id);
        await loadWorkGoals(sid, saved);
        if (current()) await readWorkGoal(goal);
      }
    } catch (error) {
      if (current()) $('work-goals-status').textContent = error.message;
    } finally {
      workGoalReplying = false;
      syncWorkGoalControls();
    }
  });
}
function revisionFields() {
  return Array.from($('work-goal-field-revision-field').querySelectorAll('input:checked'), input => input.value);
}
function typeOnlyRevision() {
  return $('work-goal-field-revision-mode').value === 'types';
}
function renderRevisionSources(preserve) {
  const input = $('work-goal-field-revision-source');
  const mapping = $('work-goal-field-revision-map');
  const files = Array.from(input.files);
  const previous = new Map(preserve ? Array.from(mapping.querySelectorAll('select'), select => [select.name, select.value]) : []);
  const rows = !typeOnlyRevision() && files.length > 1 && files.length <= 8 ? revisionFields().map((field, index) => {
    const row = element('div');
    const label = element('label', field);
    const select = element('select');
    select.id = 'revision-field-source-' + index;
    label.htmlFor = select.id;
    select.name = field;
    select.required = true;
    const prompt = element('option', '選擇來源');
    prompt.value = '';
    select.append(prompt);
    files.forEach((file, index) => {
      const choice = element('option', file.name);
      choice.value = String(index);
      select.append(choice);
    });
    select.value = previous.get(field) ?? '';
    row.append(label, select);
    return row;
  }) : [];
  mapping.replaceChildren(mapping.querySelector('legend'), ...rows);
  mapping.hidden = !rows.length;
}
const revisionTypeLabels = {number: 'JSON 數字', string: 'JSON 字串'};
function renderRevisionTypes(preserve, saved = {}) {
  const typesOnly = typeOnlyRevision();
  const source = $('work-goal-field-revision-source');
  source.hidden = source.disabled = typesOnly;
  source.required = !typesOnly;
  $('work-goal-field-revision-source-label').hidden = typesOnly;
  const mapping = $('work-goal-field-revision-types');
  const previous = new Map(preserve ? Array.from(mapping.querySelectorAll('select'), select => [select.name, select.value]) :
    Object.entries(saved));
  const rows = typesOnly ? revisionFields().map((field, index) => {
    const row = element('div');
    const select = element('select');
    select.id = 'revision-field-type-' + index;
    select.name = field;
    select.required = true;
    const label = element('label', '「' + field + '」的 JSON 型別');
    label.htmlFor = select.id;
    for (const [value, text] of [['', '選擇新型別'], ...Object.entries(revisionTypeLabels)]) {
      const option = element('option', text);
      option.value = value;
      select.append(option);
    }
    select.value = previous.get(field) ?? '';
    row.append(label, select);
    return row;
  }) : [];
  mapping.replaceChildren(mapping.querySelector('legend'), ...rows);
  mapping.hidden = !rows.length;
}
function renderWorkGoalRevision(review) {
  const revision = review.field_revision;
  $('work-goal-field-revision').hidden = !revision;
  $('work-goal-field-revision-child').hidden = !review.field_revision_child;
  const options = review.field_revision_options;
  $('work-goal-field-revision-new').hidden = !options;
  $('work-goal-field-revision-action').textContent = options?.pending ?
    (options.type_changes ? '更新草稿的型別' : '更換草稿來源') : '更正已交付欄位';
  $('work-goal-field-revision-save').textContent = options?.pending ? '核對並更新草稿' : '核對並保存修正版';
  if (revision) {
    const changes = revision.changes ?? [revision];
    const showSource = (row, kind) => {
      const format = kind ? ' · ' + revisionTypeLabels[kind] : '';
      const entry = element('dd', `${row.value}${format} · ${row.filename} · ${row.sha256.slice(0, 12)}`);
      entry.title = 'SHA-256 ' + row.sha256;
      return entry;
    };
    const rows = changes.flatMap(({field, before, after, before_type, after_type}) => [
      element('dt', '原版 · ' + field), showSource(before, before_type),
      element('dt', '新版 · ' + field), showSource(after, after_type)
    ]);
    if (revision.retained.length) rows.push(element('dt', '沿用原版'), element('dd', revision.retained.join('、')));
    $('work-goal-field-revision-list').replaceChildren(
      ...rows, element('dt', '修正版檔名'), element('dd', revision.output));
  }
  const picker = $('work-goal-field-revision-field');
  const sameDraft = picker.dataset.goal === review.goal && picker.dataset.fingerprint === review.fingerprint;
  const checked = new Set(sameDraft ? Array.from(picker.querySelectorAll('input:checked'), input => input.value) :
    options?.selected ?? []);
  if (!sameDraft) {
    $('work-goal-field-revision-mode').value = options?.type_changes ? 'types' : 'csv';
    $('work-goal-field-revision-source').value = '';
    $('work-goal-field-revision-output').value = options?.output ?? '';
    picker.dataset.goal = review.goal;
    picker.dataset.fingerprint = review.fingerprint;
  }
  const fields = options?.fields ?? [];
  picker.replaceChildren(picker.querySelector('legend'), ...fields.map(field => {
    const label = element('label');
    const input = element('input');
    input.type = 'checkbox';
    input.value = field;
    input.checked = checked.has(field);
    label.append(input, document.createTextNode(field));
    return label;
  }));
  renderRevisionSources(sameDraft);
  renderRevisionTypes(sameDraft, options?.type_changes);
}
$('work-goal-field-revision-original').addEventListener('click', () => {
  if (workGoalReview?.field_revision) readWorkGoal(workGoalReview.field_revision.parent);
});
$('work-goal-field-revision-child').addEventListener('click', () => {
  if (workGoalReview?.field_revision_child) readWorkGoal(workGoalReview.field_revision_child.goal);
});
$('work-goal-field-revision-field').addEventListener('change', () => {
  renderRevisionSources(true);
  renderRevisionTypes(true);
  syncWorkGoalControls();
});
$('work-goal-field-revision-mode').addEventListener('change', () => {
  renderRevisionSources(true);
  renderRevisionTypes(false);
});
$('work-goal-field-revision-source').addEventListener('change', () => renderRevisionSources(false));
async function revisionCsvSelection(fields, files) {
  if (files.length > 8) throw new Error('最多可使用八份新版 CSV。');
  const assigned = new Map();
  const mappings = new Map(Array.from($('work-goal-field-revision-map').querySelectorAll('select'),
    select => [select.name, select.value]));
  for (const field of fields) {
    const value = mappings.get(field);
    const file = files.length === 1 ? files[0] : value ? files[Number(value)] : null;
    if (!file) throw new Error('請指定「' + field + '」採用的新版 CSV。');
    if (!assigned.has(file)) assigned.set(file, []);
    assigned.get(file).push(field);
  }
  if (Array.from(assigned.keys()).reduce((sum, file) => sum + file.size, 0) > 48000) {
    throw new Error('新版 CSV 來源合計不可超過 48,000 位元組。');
  }
  const sources = [];
  try {
    for (const [file, assignedFields] of assigned) {
      const content = new TextDecoder('utf-8', {fatal:true, ignoreBOM:true}).decode(await file.arrayBuffer());
      sources.push({fields: assignedFields, filename: file.name, content});
    }
  } catch {
    throw new Error('新版 CSV 必須採用 UTF-8 編碼。');
  }
  if (sources.length !== 1) return {sources};
  const [{filename, content}] = sources;
  return {...(fields.length === 1 ? {field: fields[0]} : {fields}), filename, content};
}
$('work-goal-field-revision-form').addEventListener('submit', async event => {
  event.preventDefault();
  const review = workGoalReview;
  const fields = revisionFields();
  const typesOnly = typeOnlyRevision();
  const files = Array.from($('work-goal-field-revision-source').files);
  const output = $('work-goal-field-revision-output').value.trim();
  if (!review?.field_revision_options || !fields.length || (!typesOnly && !files.length) || !output ||
      $('work-goal-field-revision-save').disabled) return;
  workGoalReplying = true;
  syncWorkGoalControls();
  const current = () => workGoalReview === review && sid === review.sid && $('work-goals-dialog').open;
  try {
    const selection = typesOnly ? {types: Object.fromEntries(Array.from($('work-goal-field-revision-types').querySelectorAll('select'),
      select => [select.name, select.value]))} : await revisionCsvSelection(fields, files);
    if (!current()) return;
    const {sid, goal, fingerprint} = review;
    if (review.field_revision_options.pending) selection.replace_pending = true;
    const saved = await api('revise-stage-field', {sid, goal, fingerprint, ...selection, output});
    if (current()) {
      await loadWorkGoals(review.sid, '請核對修正版差異，再按「交付修正版」。');
      if (current()) await readWorkGoal(saved.goal);
    }
  } catch (error) {
    if (current()) $('work-goals-status').textContent = error.message;
  } finally {
    workGoalReplying = false;
    syncWorkGoalControls();
  }
});
async function loadWorkGoals(chosen, notice = '') {
  const request = ++workGoalListRequest;
  const status = $('work-goals-status');
  const list = $('work-goals-items');
  const active = () => request === workGoalListRequest && sid === chosen && $('work-goals-dialog').open;
  status.textContent = '正在讀取目標…';
  list.replaceChildren();
  try {
    const result = await api('goals?' + new URLSearchParams({sid: chosen}));
    if (!active()) return;
    if (result.sid !== chosen) throw new Error('目標清單的對話不符。');
    list.replaceChildren(...result.goals.map(row => {
      const item = element('li');
      item.append(element('span', row.objective), element('small', workGoalNames[row.status] ?? row.status),
        action('查看', () => readWorkGoal(row.id)));
      return item;
    }));
    status.textContent = notice || (result.goals.length ? '' : '目前還沒有目標。');
  } catch (error) {
    if (active()) status.textContent = error.message;
  }
}
function selectWorkGoalParent(parent) {
  workGoalParent = parent;
  $('work-goal-parent').hidden = !parent;
  $('work-goal-parent-label').textContent = parent ? '上一階段 · ' + parent.objective : '';
}
$('work-goal-next-stage').addEventListener('click', event => {
  if (event.currentTarget.disabled || !workGoalReview?.stage_eligible || workGoalReview.sid !== sid) return;
  selectWorkGoalParent(workGoalReview);
  $('work-goal-objective').focus();
});
$('work-goal-parent-clear').addEventListener('click', () => selectWorkGoalParent(null));
$('workspace-goals').addEventListener('click', () => {
  if (workGoalSid !== sid) {
    $('work-goal-form').reset();
    selectWorkGoalParent(null);
    $('work-goal-reply').value = '';
    workGoalReplyFingerprint = null;
    activeWorkGoal = null;
    workGoalReview = null;
    $('work-goal-detail').hidden = true;
  }
  workGoalSid = sid;
  openWorkspacePanel('work-goals-dialog');
  loadWorkGoals(sid);
  if (activeWorkGoal) readWorkGoal(activeWorkGoal);
});
$('work-goal-form').addEventListener('submit', async event => {
  event.preventDefault();
  const chosen = workGoalSid;
  const objective = $('work-goal-objective').value.trim();
  const save = $('work-goal-save');
  if (!chosen || chosen !== sid || !objective || save.disabled) return;
  save.disabled = true;
  try {
    const body = {sid: chosen, objective, file_delivery: $('work-goal-file-delivery').checked};
    if (workGoalParent?.sid === chosen) {
      const {goal, fingerprint} = workGoalParent;
      body.parent_stage = {goal, fingerprint};
    }
    const result = await api('create-goal', body);
    if (result.sid !== chosen) throw new Error('新增目標的對話不符。');
    if (sid === chosen && $('work-goals-dialog').open) {
      $('work-goal-form').reset();
      selectWorkGoalParent(null);
      await loadWorkGoals(chosen, '目標已保存，待開始。');
      await readWorkGoal(result.goal);
    }
  } catch (error) {
    if (sid === chosen && $('work-goals-dialog').open) $('work-goals-status').textContent = error.message;
  } finally {
    save.disabled = false;
  }
});
async function submitWorkGoal(event) {
  if (event.currentTarget.disabled || !workGoalReview?.can_run) return;
  const {sid: chosen, goal, fingerprint, delivery_retry, field_revision} = workGoalReview;
  const operation = event.currentTarget.id === 'work-goal-retry-delivery' ? {delivery_retry} : {expected_model: selection ?? null};
  const accepted = await start('run-goal', {sid: chosen, goal, fingerprint, ...operation});
  if (accepted && sid === chosen && activeWorkGoal === goal && accepted.running) {
    $('work-goal-detail-state').textContent = '正在執行目標…';
  } else if (!accepted && sid === chosen && activeWorkGoal === goal) {
    const message = $('status').textContent;
    if (field_revision && $('work-goals-dialog').open) await readWorkGoal(goal);
    if (sid === chosen && activeWorkGoal === goal) $('work-goals-status').textContent = message;
  }
}
$('work-goal-run').addEventListener('click', submitWorkGoal);
$('work-goal-retry-delivery').addEventListener('click', submitWorkGoal);
$('work-goal-stop').addEventListener('click', async () => {
  if (!job?.running || job.kind !== 'goal' || job.goal_id !== activeWorkGoal || job.sid !== sid) return;
  try { await api('stop', {expected_job: job.id}); }
  catch (error) { $('work-goals-status').textContent = error.message; }
});
$('work-goal-reply').addEventListener('input', event => {
  workGoalReplyFingerprint = event.target.value.trim() ? workGoalReplyFingerprint || workGoalReview?.fingerprint : null;
  syncWorkGoalControls();
});
$('work-goal-reply-form').addEventListener('submit', async event => {
  event.preventDefault();
  const review = workGoalReview;
  const input = $('work-goal-reply');
  const answer = input.value.trim();
  const scoped = review?.can_correct_scoped_csv;
  if (!(review?.can_reply || scoped) || review.sid !== sid || !answer || $('work-goal-reply-save').disabled) return;
  workGoalReplying = true;
  syncWorkGoalControls();
  try {
    const body = {sid: review.sid, goal: review.goal, fingerprint: review.fingerprint, answer};
    if (scoped) body.scoped_csv = true;
    await api('reply-goal', body);
    if (sid === review.sid && activeWorkGoal === review.goal) {
      input.value = '';
      workGoalReplyFingerprint = null;
      await loadWorkGoals(sid, scoped ? '指定文件行的更正已保存。' : '補充已保存。');
      await readWorkGoal(review.goal);
    }
  } catch (error) {
    if (sid === review.sid && activeWorkGoal === review.goal && $('work-goals-dialog').open) {
      if (error.status === 409) await readWorkGoal(review.goal);
      if (sid === review.sid && activeWorkGoal === review.goal) $('work-goals-status').textContent = error.message;
    }
  } finally {
    workGoalReplying = false;
    syncWorkGoalControls();
  }
});
$('work-goal-supplement-file').accept = $('document-file').accept;
$('work-goal-supplement').addEventListener('submit', async event => {
  event.preventDefault();
  const review = workGoalReview;
  const picker = $('work-goal-supplement-file');
  const file = picker.files[0];
  if (!(review?.supplement || review?.stage_file_supplement) || review.sid !== sid || !file ||
      $('work-goal-supplement-upload').disabled) return;
  workGoalReplying = true;
  syncWorkGoalControls();
  const current = () => sid === review.sid && activeWorkGoal === review.goal && $('work-goals-dialog').open;
  try {
    let notice;
    if (review.stage_file_supplement) {
      if (file.name !== review.stage_file_supplement || file.size > 48000) {
        throw new Error('請選擇指定名稱且不超過 48,000 位元組的檔案。');
      }
      let content;
      try {
        content = new TextDecoder('utf-8', {fatal:true, ignoreBOM:true}).decode(await file.arrayBuffer());
      } catch {
        throw new Error('補件必須是有效的 UTF-8 文字檔。');
      }
      if (!current()) return;
      const {sid, goal, fingerprint} = review;
      await api('supplement-stage-file', {sid, goal, fingerprint, filename:file.name, content});
      notice = '補件已保存，可接續原目標。';
    } else {
      const saved = await saveAttachment(file, review.sid);
      notice = `已匯入補件 D${saved.id}。請核對原文與補件行號。`;
    }
    if (current()) {
      picker.value = '';
      await loadWorkGoals(review.sid, notice);
      await readWorkGoal(review.goal);
    }
  } catch (error) {
    if (current()) $('work-goals-status').textContent = error.message;
  } finally {
    workGoalReplying = false;
    syncWorkGoalControls();
  }
});
async function withdrawStageFieldSource(review, row) {
  if (review !== workGoalReview || workGoalReplying) return;
  const current = () => sid === review.sid && activeWorkGoal === review.goal && $('work-goals-dialog').open;
  workGoalReplying = true;
  syncWorkGoalControls();
  try {
    await api('reply-goal', {sid: review.sid, goal: review.goal, fingerprint: review.fingerprint,
      answer: '撤回「' + row.field + '」的來源選擇。'});
    if (current()) await readWorkGoal(review.goal);
  } catch (error) {
    if (current()) $('work-goals-status').textContent = error.message;
  } finally {
    workGoalReplying = false;
    syncWorkGoalControls();
  }
}

async function withdrawWorkGoalConfirmation(review, row) {
  if (review !== workGoalReview || workGoalReplying || !confirm(`撤回「${row.question}」目前的答覆並重新確認？`)) return;
  const stillSelected = () => review.sid === sid && review.goal === activeWorkGoal && $('work-goals-dialog').open;
  workGoalReplying = true;
  syncWorkGoalControls();
  try {
    await api('withdraw-goal-confirmation', {sid: review.sid, goal: review.goal, item_id: row.id,
      fingerprint: review.fingerprint});
    if (stillSelected()) {
      await loadWorkGoals(review.sid, '已撤回這項答覆。');
      if (stillSelected()) await readWorkGoal(review.goal);
    }
  } catch (error) {
    if (stillSelected()) {
      if (error.status === 409) await readWorkGoal(review.goal);
      if (stillSelected()) $('work-goals-status').textContent = error.message;
    }
  } finally {
    workGoalReplying = false;
    syncWorkGoalControls();
  }
}

$('workspace-github').addEventListener('click', () => {
  $('workspace-github-status').textContent = '';
  openWorkspacePanel('workspace-github-dialog');
});
$('workspace-github-operation').addEventListener('change', () => {
  const compare = $('workspace-github-operation').value === 'compare';
  $('workspace-github-count').hidden = $('workspace-github-count').disabled = compare;
  $('workspace-github-count-label').hidden = compare;
});
$('workspace-github-form').addEventListener('submit', event => {
  event.preventDefault();
  const editor = $('question');
  const status = $('workspace-github-status');
  if (editor.readOnly || draftConflict || editor.value.trim()) {
    status.textContent = '目前已有草稿。請先送出或清空草稿，再加入查詢。';
    return;
  }
  const kind = $('workspace-github-operation').value;
  const count = $('workspace-github-count').valueAsNumber;
  const request = kind === 'compare' ? '比較本機專案與 GitHub 的版本。' :
    kind === 'commits' ? `查看 GitHub 公開庫最近 ${count} 次提交。` : `我的 GitHub 最近 ${count} 筆改了什麼？`;
  $('workspace-github-dialog').close();
  updateWorkspaceDraft(request);
});

const sketch = $('workspace-canvas');
const sketchInk = sketch.getContext('2d');
let sketchPointer = null;
function resetWorkspaceSketch() {
  sketchInk.fillStyle = '#f6f7f3';
  sketchInk.fillRect(0, 0, sketch.width, sketch.height);
}
function sketchPoint(event) {
  const rect = sketch.getBoundingClientRect();
  return [(event.clientX - rect.left) * sketch.width / rect.width,
    (event.clientY - rect.top) * sketch.height / rect.height];
}
resetWorkspaceSketch();
$('workspace-sketch').addEventListener('click', () => openWorkspacePanel('workspace-sketch-dialog'));
$('workspace-sketch-clear').addEventListener('click', resetWorkspaceSketch);
sketch.addEventListener('pointerdown', event => {
  if (sketchPointer !== null || event.button !== 0) return;
  sketchPointer = event.pointerId;
  sketch.setPointerCapture(event.pointerId);
  sketchInk.strokeStyle = sketchInk.fillStyle = '#173730';
  sketchInk.lineWidth = 5;
  sketchInk.lineCap = sketchInk.lineJoin = 'round';
  const [x, y] = sketchPoint(event);
  sketchInk.beginPath();
  sketchInk.arc(x, y, 2.5, 0, Math.PI * 2);
  sketchInk.fill();
  sketchInk.beginPath();
  sketchInk.moveTo(x, y);
});
sketch.addEventListener('pointermove', event => {
  if (event.pointerId !== sketchPointer) return;
  const point = sketchPoint(event);
  sketchInk.lineTo(...point);
  sketchInk.stroke();
  sketchInk.beginPath();
  sketchInk.moveTo(...point);
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  sketch.addEventListener(name, event => { if (event.pointerId === sketchPointer) sketchPointer = null; });
}
$('workspace-sketch-save').addEventListener('click', () => {
  sketch.toBlob(blob => {
    if (!blob) return;
    const link = element('a');
    link.href = URL.createObjectURL(blob);
    link.download = '草圖.png';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  }, 'image/png');
});
$('trash-list').addEventListener('click', async () => {
  $('trash-status').textContent = '';
  $('trash-dialog').showModal();
  try { await loadTrash(); }
  catch (error) { $('trash-status').textContent = error.message; }
});
busyState();
let connectingDesktop = false;
async function connectDesktop() {
  if (connected || connectingDesktop) return;
  connectingDesktop = true;
  const attemptedKey = token;
  const connectionAtStart = desktopConnectionRevision;
  try {
    if (attemptedKey) {
      try {
        await api('connect', {});
        powerUpdates?.postMessage('desktop-connected');
      } catch (error) { if (error.status !== 401) throw error; }
      sessionStorage.removeItem('chatKey');
      if (token === attemptedKey) token = null;
    }
    // Power controls can read SQL while the first conversation is still loading.
    poll();
    await load();
    if (connected) poll();
  } catch (error) {
    if (!connected) showDesktopConnectionError(error.status, error.message);
  } finally {
    connectingDesktop = false;
    if (connected) token = null;
    else if ((token && token !== attemptedKey) || connectionAtStart !== desktopConnectionRevision) void connectDesktop();
  }
}
window.addEventListener('hashchange', () => {
  const key = takeDesktopKey();
  if (key && !connected) {
    token = key;
    connectDesktop();
  }
});
function resumeDesktopConnection(refreshPower = false) {
  if (powerSync !== 'unauthorized') {
    // A restored page can still have a power request in flight from before it was hidden.
    if (refreshPower || (powerSync === 'ready' && Math.abs(Date.now() - powerReadAt) >= powerReadTimeout)) {
      invalidatePowerRead(true);
    }
    poll();
  }
  if (!connected) connectDesktop();
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') resumeDesktopConnection(true);
});
window.addEventListener('pageshow', event => {
  if (event.persisted) resumeDesktopConnection(true);
});
window.addEventListener('focus', () => resumeDesktopConnection());
window.addEventListener('online', () => resumeDesktopConnection(true));
window.addEventListener('offline', () => {
  if (powerSync === 'unauthorized') return;
  powerSync = 'unavailable';
  busyState();
  // The loopback site may still respond when external networking is unavailable.
  invalidatePowerRead();
  poll();
});
connectDesktop();
