const snakeDirections = {
  ArrowUp: [0, -1, '上'],
  ArrowDown: [0, 1, '下'],
  ArrowLeft: [-1, 0, '左'],
  ArrowRight: [1, 0, '右'],
};
const snakePace = {'慢速': 280, '一般': 190, '快速': 125};
const snakeInstructions = '用方向鍵或畫面按鈕轉向。吃到食物加一分，達標過關。撞到牆壁或蛇身時結束。';

function createSnakeRun(width, height, goal, random = Math.random) {
  const row = Math.floor(height / 2);
  const body = [3, 2, 1].map(x => ({x, y: row}));
  let heading = 'ArrowRight';
  let pending = null;
  let score = 0;
  let state = 'running';

  function placeFood() {
    const occupied = new Set(body.map(({x, y}) => y * width + x));
    let remaining = Math.floor(random() * (width * height - body.length));
    for (let index = 0; index < width * height; index++) {
      if (!occupied.has(index) && remaining-- === 0) {
        return {x: index % width, y: Math.floor(index / width)};
      }
    }
    return null;
  }

  let food = placeFood();
  return {
    body,
    get food() { return food; },
    get score() { return score; },
    get state() { return state; },
    turn(key) {
      if (state !== 'running' || pending || !Object.hasOwn(snakeDirections, key)) return;
      const [x, y] = snakeDirections[key];
      const [dx, dy] = snakeDirections[heading];
      if (x * dx + y * dy === 0) pending = key;
    },
    step() {
      if (state !== 'running') return;
      heading = pending ?? heading;
      pending = null;
      const [dx, dy] = snakeDirections[heading];
      const x = body[0].x + dx;
      const y = body[0].y + dy;
      const grows = food?.x === x && food.y === y;
      const collision = body.some((part, index) => (grows || index < body.length - 1) && part.x === x && part.y === y);
      if (x < 0 || x >= width || y < 0 || y >= height || collision) {
        state = 'lost';
        return;
      }
      body.unshift({x, y});
      if (grows) {
        score += 1;
        food = score >= goal ? null : placeFood();
        if (!food) state = 'won';
      } else {
        body.pop();
      }
    },
  };
}

function mountSnakeGame(root, width, height, goal, interval) {
  const document = root.ownerDocument;
  const status = document.createElement('p');
  status.setAttribute('role', 'status');
  status.textContent = `準備開始 · 目標 ${goal} 分`;
  const board = document.createElement('canvas');
  const cell = Math.floor(360 / Math.max(width, height));
  board.className = 'snake-board';
  board.width = width * cell;
  board.height = height * cell;
  board.setAttribute('aria-label', `貪食蛇棋盤 ${width}×${height}`);
  const ctx = board.getContext('2d');
  const directionPad = document.createElement('div');
  directionPad.className = 'snake-controls';
  const start = document.createElement('button');
  start.type = 'button';
  start.className = 'primary';
  start.textContent = '開始';
  let run;
  let timer = null;

  function draw() {
    ctx.fillStyle = '#15211f';
    ctx.fillRect(0, 0, board.width, board.height);
    ctx.fillStyle = '#1e302b';
    for (let y = 0; y < height; y++) {
      for (let x = y % 2; x < width; x += 2) ctx.fillRect(x * cell, y * cell, cell, cell);
    }
    run.body.forEach(({x, y}, index) => {
      ctx.fillStyle = index === 0 ? '#e2ffe8' : '#76cfac';
      ctx.fillRect(x * cell + 1, y * cell + 1, cell - 2, cell - 2);
    });
    if (run.food) {
      ctx.fillStyle = '#ffc782';
      ctx.beginPath();
      ctx.arc((run.food.x + 0.5) * cell, (run.food.y + 0.5) * cell, cell * 0.32, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  function stop() {
    clearInterval(timer);
    timer = null;
  }
  function tick() {
    const previous = run.score;
    run.step();
    draw();
    if (run.state !== 'running') {
      stop();
      status.textContent = `${run.state === 'won' ? '過關' : '遊戲結束'} · 得分 ${run.score} / ${goal}`;
      start.textContent = '再玩一次';
      start.disabled = false;
      start.focus();
    } else if (previous !== run.score) {
      status.textContent = `得分 ${run.score} / ${goal}`;
    }
  }
  function steer(event) {
    if (timer === null || !Object.hasOwn(snakeDirections, event.key)) return;
    event.preventDefault();
    if (!event.repeat) run.turn(event.key);
  }
  for (const [key, [, , label]] of Object.entries(snakeDirections)) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-label', '向' + label);
    button.addEventListener('click', () => {
      if (timer !== null) run.turn(key);
    });
    directionPad.append(button);
  }
  root.addEventListener('keydown', steer);
  start.addEventListener('click', () => {
    if (timer !== null) return;
    run = createSnakeRun(width, height, goal);
    status.textContent = `得分 0 / ${goal}`;
    draw();
    start.disabled = true;
    directionPad.firstElementChild.focus();
    timer = setInterval(tick, interval);
  });
  root.append(status, board, directionPad, start);
  run = createSnakeRun(width, height, goal);
  draw();
  return () => {
    stop();
    root.removeEventListener('keydown', steer);
  };
}
