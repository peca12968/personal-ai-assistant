'use strict';

const assistantOrigin = 'http://127.0.0.1:18765';
const button = document.getElementById('share');
const status = document.getElementById('status');

function getSelectionForAttachment() {
  const text = window.getSelection()?.toString().trim() ?? '';
  return {url: location.href, excerpt: text.length <= 32000 ? text : null};
}

function pendingAttachment(origin) {
  if (location.origin !== origin || location.pathname !== '/') return null;
  return document.documentElement.dataset.chromeAttachmentNonce ?? null;
}

function showAttachmentPreview(origin, payload) {
  if (location.origin !== origin || location.pathname !== '/' ||
      document.documentElement.dataset.chromeAttachmentNonce !== payload.nonce) {
    return false;
  }
  return new Promise(resolve => {
    const onReply = event => {
      if (event.source === window && event.origin === origin &&
          event.data?.type === 'personal-ai.chrome.previewed' && event.data.nonce === payload.nonce) {
        finish(true);
      }
    };
    function finish(accepted) {
      clearTimeout(timer);
      window.removeEventListener('message', onReply);
      resolve(accepted);
    }
    const timer = setTimeout(() => finish(false), 2500);
    window.addEventListener('message', onReply);
    window.postMessage({type: 'personal-ai.chrome.attachment', ...payload}, origin);
  });
}

async function script(tabId, func, args = []) {
  const [result] = await chrome.scripting.executeScript({target: {tabId}, func, args});
  return result?.result;
}

async function attachSelection() {
  const [source] = await chrome.tabs.query({active: true, currentWindow: true});
  if (!Number.isInteger(source?.id) || !/^https?:\/\//u.test(source.url ?? '')) {
    throw new Error('請先在一般 HTTP 或 HTTPS 分頁選取要附加的文字。');
  }
  const assistants = await chrome.tabs.query({url: assistantOrigin + '/*'});
  const waiting = [];
  for (const tab of assistants) {
    if (!Number.isInteger(tab.id)) continue;
    const nonce = await script(tab.id, pendingAttachment, [assistantOrigin]).catch(() => null);
    if (typeof nonce === 'string' && /^[a-f0-9-]{36}$/u.test(nonce)) waiting.push({tab, nonce});
  }
  if (!waiting.length) throw new Error('請先在要附加的助理對話按「＋ → 附加 Chrome」。');
  if (waiting.length !== 1) throw new Error('多個助理分頁正在等待。請只保留要接收的對話。');
  const attachment = await script(source.id, getSelectionForAttachment).catch(() => {
    throw new Error('Chrome 無法讀取此分頁，請在支援的網頁選取文字後重試。');
  });
  if (!attachment || attachment.excerpt === null) throw new Error('選取文字最多 32,000 字，請縮小選取範圍。');
  if (!attachment.excerpt) throw new Error('請先在目前分頁選取要附加的文字。');
  if (attachment.url.length > 2048) throw new Error('分頁網址超過 2,048 字。');
  const {tab, nonce} = waiting[0];
  const accepted = await script(tab.id, showAttachmentPreview, [assistantOrigin, {nonce, ...attachment}]);
  if (!accepted) throw new Error('預覽已失效，請回助理對話重新選擇「附加 Chrome」。');
  status.textContent = '已帶入預覽，請回助理確認保存。';
  const focusWindow = Number.isInteger(tab.windowId) ? chrome.windows.update(tab.windowId, {focused: true}) : null;
  await Promise.allSettled([chrome.tabs.update(tab.id, {active: true}), focusWindow]);
}

button.addEventListener('click', async () => {
  button.disabled = true;
  status.textContent = '正在帶入預覽…';
  try { await attachSelection(); }
  catch (error) { status.textContent = error.message; }
  finally { button.disabled = false; }
});
