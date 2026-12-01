function mountReactionGame(root, seconds, slots) {
  const create = (tag, text) => {
    const node = root.ownerDocument.createElement(tag);
    node.textContent = text;
    return node;
  };
  const clock = create('p', '');
  const status = create('p', '');
  status.setAttribute('role', 'status');
  const board = create('div', '');
  board.className = 'reaction-targets';
  const cells = Array.from({length: slots}, () => create('button', ''));
  const start = create('button', '開始');
  start.className = 'primary';
  board.append(...cells);
  root.append(clock, status, board, start);

  let timer = null;
  let deadline = 0;
  let score = 0;
  let target = -1;

  function drawTargets() {
    cells.forEach((cell, index) => {
      cell.disabled = timer === null;
      cell.classList.toggle('primary', index === target);
      cell.textContent = index === target ? '命中' : '等待';
    });
  }
  function tick() {
    const remaining = Math.max(0, Math.ceil((deadline - performance.now()) / 1000));
    clock.textContent = `剩餘 ${remaining} 秒`;
    if (remaining === 0) {
      clearInterval(timer);
      timer = null;
      target = -1;
      drawTargets();
      status.textContent = `時間到。命中 ${score} 次。`;
      start.disabled = false;
      start.textContent = '再玩一次';
    }
    return remaining > 0;
  }
  start.addEventListener('click', () => {
    score = 0;
    deadline = performance.now() + 1000 * seconds;
    timer = setInterval(tick, 100);
    start.disabled = true;
    status.textContent = '命中 0 次';
    target = Math.floor(Math.random() * cells.length);
    tick();
    drawTargets();
    cells[0].focus();
  });
  cells.forEach((cell, index) => cell.addEventListener('click', () => {
    if (timer === null || !tick() || index !== target) return;
    score += 1;
    status.textContent = `命中 ${score} 次`;
    target = (target + 1 + Math.floor(Math.random() * (cells.length - 1))) % cells.length;
    drawTargets();
  }));
  clock.textContent = `時限 ${seconds} 秒`;
  status.textContent = '準備開始';
  drawTargets();
  return () => clearInterval(timer);
}
function mountMemoryGame(root, rounds) {
  const create = (tag, text) => {
    const node = root.ownerDocument.createElement(tag);
    node.textContent = text;
    return node;
  };
  const status = create('p', `準備開始，共 ${rounds} 關`);
  status.setAttribute('role', 'status');
  const board = create('div', '');
  board.className = 'reaction-targets';
  const cells = Array.from({length: 4}, (_, index) => create('button', `格子 ${index + 1}`));
  const start = create('button', '開始');
  start.className = 'primary';
  board.append(...cells);
  root.append(status, board, start);

  const sequence = [];
  let timer;
  let input = -1;
  function setInput(enabled) {
    cells.forEach(cell => { cell.disabled = !enabled; });
  }
  function nextRound() {
    input = -1;
    setInput(false);
    status.textContent = `第 ${sequence.length + 1} 關，共 ${rounds} 關。請看亮燈順序。`;
    sequence.push(Math.floor(Math.random() * cells.length));
    let step = 0;
    function flash() {
      if (step === sequence.length) {
        input = 0;
        status.textContent = `第 ${sequence.length} 關，請依序點選 ${sequence.length} 個格子。`;
        setInput(true);
        cells[0].focus();
        return;
      }
      const position = sequence[step++];
      const cell = cells[position];
      cell.classList.add('primary');
      cell.textContent = `亮燈 ${position + 1}`;
      status.textContent = `第 ${sequence.length} 關。亮燈 ${position + 1}。`;
      timer = setTimeout(() => {
        cell.classList.remove('primary');
        cell.textContent = `格子 ${position + 1}`;
        timer = setTimeout(flash, 230);
      }, 530);
    }
    timer = setTimeout(flash, 420);
  }
  function finish(text) {
    input = -1;
    setInput(false);
    status.textContent = text;
    start.disabled = false;
    start.textContent = '再玩一次';
    start.focus();
  }
  cells.forEach((cell, index) => cell.addEventListener('click', () => {
    if (input < 0) return;
    if (index !== sequence[input]) {
      finish(`順序有誤。已完成 ${sequence.length - 1} 關。`);
      return;
    }
    input += 1;
    if (input < sequence.length) {
      status.textContent = `第 ${sequence.length} 關。已輸入 ${input} / ${sequence.length}。`;
    } else if (sequence.length === rounds) {
      finish(`過關！已完成全部 ${rounds} 關。`);
    } else {
      nextRound();
    }
  }));
  start.addEventListener('click', () => {
    start.disabled = true;
    sequence.length = 0;
    nextRound();
  });
  setInput(false);
  return () => clearTimeout(timer);
}
const reactionInstructions = '時間內點擊顯示「命中」的格子。';
const memoryInstructions = '記住依序亮起的格子，等提示後以相同順序點選。';
