/**
 * script.js — MNIST 手書き数字認識デモ  v1.1
 *
 * 役割:
 *   - キャンバス描画（マウス / タッチ）
 *   - キャンバス画像を MNIST 形式（28×28, 0-1）へ前処理
 *   - NN 推論: nn_weights.json から JS で MLP フォワードパス（TF.js 不要）
 *   - ロジスティック回帰推論: logistic.json の係数から JS で Softmax 計算
 *   - モデル選択 UI: 両方 / NN のみ / ロジスティックのみ
 *   - 判別モード: 手動（ボタン）/ リアルタイム（描画中に自動更新）
 */

'use strict';

// ── 設定 ──────────────────────────────────────────────────
const REALTIME_DEBOUNCE_MS = 100; // リアルタイムモードの推論間隔 (ms)

// ── グローバル変数 ─────────────────────────────────────────
let nnWeights     = null;   // { layers: [{name, units, activation, kernel, bias}] }
let logisticModel = null;   // { coef: number[][], intercept: number[] }
let currentMode   = 'both'; // 'both' | 'nn' | 'lr'
let realtimeMode  = false;  // リアルタイム推論モード
let realtimeTimer = null;   // デバウンス用タイマー
let isDrawing     = false;
let hasDrawn      = false;

const canvas = document.getElementById('drawCanvas');
const ctx    = canvas.getContext('2d');

// ══════════════════════════════════════════════════════════════
//  初期化
// ══════════════════════════════════════════════════════════════
window.addEventListener('load', async () => {
  initCanvas();
  initModelSelector();
  initRealtimeToggle();
  await loadModels();
});

// ══════════════════════════════════════════════════════════════
//  リアルタイムトグル
// ══════════════════════════════════════════════════════════════

function initRealtimeToggle() {
  const toggle      = document.getElementById('realtimeToggle');
  const predictBtn  = document.getElementById('predictBtn');
  const labelManual = document.getElementById('labelManual');
  const labelRT     = document.getElementById('labelRealtime');

  toggle.addEventListener('change', () => {
    realtimeMode = toggle.checked;

    // 手動モード用ボタンの表示切り替え
    predictBtn.style.display = realtimeMode ? 'none' : '';

    // ラベルの強調
    labelManual.classList.toggle('active', !realtimeMode);
    labelRT.classList.toggle('active',      realtimeMode);

    // モード切り替え時は結果をリセット
    document.getElementById('results').style.display = 'none';
  });

  // 初期状態: 手動ラベルをアクティブ
  labelManual.classList.add('active');
}

// ══════════════════════════════════════════════════════════════
//  モデル選択トグル
// ══════════════════════════════════════════════════════════════

function initModelSelector() {
  document.querySelectorAll('.seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      if (btn.disabled) return;
      document.querySelectorAll('.seg-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentMode = btn.dataset.mode;
      document.getElementById('results').style.display = 'none';
    });
  });
}

function updateSelectorAvailability(nnOk, lrOk) {
  document.querySelectorAll('.seg-btn').forEach(btn => {
    const mode = btn.dataset.mode;
    const available =
      (mode === 'both' && nnOk && lrOk) ||
      (mode === 'nn'   && nnOk)          ||
      (mode === 'lr'   && lrOk);
    btn.disabled = !available;

    if (btn.disabled && btn.classList.contains('active')) {
      btn.classList.remove('active');
      const fallback = nnOk ? 'nn' : 'lr';
      const fallbackBtn = document.querySelector(`.seg-btn[data-mode="${fallback}"]`);
      if (fallbackBtn) {
        fallbackBtn.classList.add('active');
        currentMode = fallback;
      }
    }
  });
}

// ══════════════════════════════════════════════════════════════
//  キャンバス描画
// ══════════════════════════════════════════════════════════════

function initCanvas() {
  ctx.strokeStyle = '#000000';
  ctx.lineWidth   = 18;
  ctx.lineCap     = 'round';
  ctx.lineJoin    = 'round';

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  canvas.addEventListener('mousedown',  onPointerDown);
  canvas.addEventListener('mousemove',  onPointerMove);
  canvas.addEventListener('mouseup',    onPointerUp);
  canvas.addEventListener('mouseleave', onPointerUp);

  canvas.addEventListener('touchstart', e => { e.preventDefault(); onPointerDown(e.touches[0]); }, { passive: false });
  canvas.addEventListener('touchmove',  e => { e.preventDefault(); onPointerMove(e.touches[0]); }, { passive: false });
  canvas.addEventListener('touchend',   e => { e.preventDefault(); onPointerUp();                }, { passive: false });

  document.getElementById('predictBtn').addEventListener('click', () => predict(false));
  document.getElementById('clearBtn').addEventListener('click', clearCanvas);
}

function getCanvasPos(e) {
  const rect   = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top)  * scaleY,
  };
}

function onPointerDown(e) {
  isDrawing = true;
  const { x, y } = getCanvasPos(e);
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + 0.01, y + 0.01);
  ctx.stroke();

  if (!hasDrawn) {
    hasDrawn = true;
    document.getElementById('canvasHint').classList.add('hidden');
  }
}

function onPointerMove(e) {
  if (!isDrawing) return;
  const { x, y } = getCanvasPos(e);
  ctx.lineTo(x, y);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x, y);

  // リアルタイムモード: デバウンスして推論
  if (realtimeMode && hasDrawn) {
    clearTimeout(realtimeTimer);
    realtimeTimer = setTimeout(() => predict(true), REALTIME_DEBOUNCE_MS);
  }
}

function onPointerUp() {
  if (!isDrawing) return;
  isDrawing = false;
  ctx.beginPath();

  // ストローク完了時に即座に推論（デバウンスをキャンセルして確定）
  if (realtimeMode && hasDrawn) {
    clearTimeout(realtimeTimer);
    predict(true);
  }
}

function clearCanvas() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  hasDrawn = false;
  clearTimeout(realtimeTimer);
  document.getElementById('canvasHint').classList.remove('hidden');
  document.getElementById('results').style.display = 'none';
  setStatus('');
}

// ══════════════════════════════════════════════════════════════
//  モデル読み込み
// ══════════════════════════════════════════════════════════════

async function loadModels() {
  const btn = document.getElementById('predictBtn');
  btn.disabled = true;

  let nnOk = false, lrOk = false;

  try {
    setStatus('ニューラルネットワークを読み込み中...');
    const res = await fetch('nn_weights.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    nnWeights = await res.json();
    nnOk = true;
    console.log('[NN] 読み込み完了:', nnWeights.layers.map(l => `${l.name}(${l.units})`).join(' → '));
  } catch (err) {
    console.warn('[NN] 読み込み失敗:', err.message);
  }

  try {
    setStatus('ロジスティック回帰モデルを読み込み中...');
    const res = await fetch('logistic.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    logisticModel = await res.json();
    lrOk = true;
    console.log('[LR] 読み込み完了');
  } catch (err) {
    console.warn('[LR] 読み込み失敗:', err.message);
  }

  updateSelectorAvailability(nnOk, lrOk);

  if (nnOk && lrOk) {
    setStatus('✓ 両モデルの読み込み完了', 'ok');
  } else if (nnOk) {
    setStatus('⚠ NN のみ読み込み完了', 'warn');
  } else if (lrOk) {
    setStatus('⚠ ロジスティック回帰のみ読み込み完了', 'warn');
  } else {
    setStatus('✗ モデルの読み込みに失敗。ローカルサーバー経由で開いてください。', 'error');
    return;
  }

  btn.disabled = false;
}

// ══════════════════════════════════════════════════════════════
//  前処理: Canvas → 28×28 Float32Array（MNIST 形式）
// ══════════════════════════════════════════════════════════════

function preprocessCanvas() {
  const W = canvas.width, H = canvas.height;
  const imgData = ctx.getImageData(0, 0, W, H).data;

  let x1 = W, x2 = 0, y1 = H, y2 = 0;
  for (let py = 0; py < H; py++) {
    for (let px = 0; px < W; px++) {
      const i = (py * W + px) * 4;
      if (imgData[i] < 230 || imgData[i + 1] < 230 || imgData[i + 2] < 230) {
        if (px < x1) x1 = px;
        if (px > x2) x2 = px;
        if (py < y1) y1 = py;
        if (py > y2) y2 = py;
      }
    }
  }

  if (x1 >= x2 || y1 >= y2) return new Float32Array(784);

  const spanW = x2 - x1, spanH = y2 - y1;
  const pad   = Math.round(Math.max(spanW, spanH) * 0.3);
  x1 = Math.max(0, x1 - pad);
  x2 = Math.min(W - 1, x2 + pad);
  y1 = Math.max(0, y1 - pad);
  y2 = Math.min(H - 1, y2 + pad);

  const size = Math.max(x2 - x1, y2 - y1);
  const cx   = (x1 + x2) / 2, cy = (y1 + y2) / 2;
  const nx1  = Math.max(0, Math.floor(cx - size / 2));
  const ny1  = Math.max(0, Math.floor(cy - size / 2));
  const nx2  = Math.min(W, nx1 + size);
  const ny2  = Math.min(H, ny1 + size);

  const offCanvas = document.createElement('canvas');
  offCanvas.width = 28; offCanvas.height = 28;
  const offCtx = offCanvas.getContext('2d');
  offCtx.fillStyle = '#ffffff';
  offCtx.fillRect(0, 0, 28, 28);
  offCtx.drawImage(canvas, nx1, ny1, nx2 - nx1, ny2 - ny1, 0, 0, 28, 28);

  const pixels = offCtx.getImageData(0, 0, 28, 28).data;
  const input  = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    const r = pixels[i * 4], g = pixels[i * 4 + 1], b = pixels[i * 4 + 2];
    input[i] = 1.0 - (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
  }
  return input;
}

// ══════════════════════════════════════════════════════════════
//  NN 推論（純 JavaScript MLP フォワードパス）
// ══════════════════════════════════════════════════════════════

function inferNN(inputArr) {
  if (!nnWeights) return null;

  let x = Array.from(inputArr);

  for (const layer of nnWeights.layers) {
    const { units, activation, kernel, bias } = layer;
    const out = new Float32Array(units);

    for (let j = 0; j < units; j++) {
      let s = bias[j];
      for (let i = 0; i < x.length; i++) s += x[i] * kernel[i][j];
      out[j] = s;
    }

    if (activation === 'relu') {
      x = Array.from(out).map(v => Math.max(0, v));
    } else if (activation === 'softmax') {
      const mx  = Math.max(...out);
      const exp = Array.from(out).map(v => Math.exp(v - mx));
      const sum = exp.reduce((a, b) => a + b, 0);
      x = exp.map(v => v / sum);
    } else {
      x = Array.from(out);
    }
  }

  const probs      = x;
  const prediction = probs.indexOf(Math.max(...probs));
  return { prediction, probs };
}

// ══════════════════════════════════════════════════════════════
//  ロジスティック回帰推論
// ══════════════════════════════════════════════════════════════

function inferLogistic(inputArr) {
  if (!logisticModel) return null;

  const { coef, intercept } = logisticModel;
  const scores = new Float32Array(10);

  for (let c = 0; c < 10; c++) {
    let score = intercept[c];
    for (let j = 0; j < 784; j++) score += coef[c][j] * inputArr[j];
    scores[c] = score;
  }

  const maxScore = Math.max(...scores);
  const exps     = scores.map(s => Math.exp(s - maxScore));
  const sumExp   = exps.reduce((a, b) => a + b, 0);
  const probs    = Array.from(exps).map(e => e / sumExp);

  const prediction = probs.indexOf(Math.max(...probs));
  return { prediction, probs };
}

// ══════════════════════════════════════════════════════════════
//  判別実行
//  silent=true: リアルタイムモード用（ボタン操作・ステータス更新なし）
// ══════════════════════════════════════════════════════════════

function predict(silent = false) {
  if (!hasDrawn) {
    if (!silent) setStatus('⚠ 数字を描いてから判別してください', 'warn');
    return;
  }

  const btn = document.getElementById('predictBtn');
  if (!silent) btn.disabled = true;

  const input = preprocessCanvas();

  const showNN = currentMode === 'nn'   || currentMode === 'both';
  const showLR = currentMode === 'lr'   || currentMode === 'both';

  const nnResult = showNN ? inferNN(input)       : null;
  const lrResult = showLR ? inferLogistic(input) : null;

  const nnCard = document.getElementById('nn-card');
  const lrCard = document.getElementById('lr-card');
  nnCard.style.display = showNN ? '' : 'none';
  lrCard.style.display = showLR ? '' : 'none';

  document.getElementById('results').style.display = 'flex';

  if (nnResult) {
    nnCard.style.opacity = '1';
    renderResult('nn', nnResult.prediction, nnResult.probs);
  }
  if (lrResult) {
    lrCard.style.opacity = '1';
    renderResult('lr', lrResult.prediction, lrResult.probs);
  }

  if (!silent) {
    setStatus('');
    btn.disabled = false;
  }
}

// ══════════════════════════════════════════════════════════════
//  結果の描画
// ══════════════════════════════════════════════════════════════

function renderResult(prefix, prediction, probs) {
  document.getElementById(`${prefix}-pred`).textContent = prediction;

  const container = document.getElementById(`${prefix}-probs`);
  const maxProb   = Math.max(...probs);

  // 既存の行を再利用（初回は生成）
  const existingRows = container.querySelectorAll('.prob-row');
  const isFirstRender = existingRows.length === 0;

  for (let digit = 0; digit < 10; digit++) {
    const p      = probs[digit];
    const isTop  = (p === maxProb);
    const pctStr = (p * 100).toFixed(1) + '%';
    const widPct = (p * 100).toFixed(3) + '%';

    if (isFirstRender) {
      const row = document.createElement('div');
      row.className = 'prob-row';
      row.innerHTML = `
        <span class="prob-digit">${digit}</span>
        <div class="prob-bar-bg">
          <div class="prob-bar-fill ${isTop ? 'top' : ''}" style="width:${widPct}"></div>
        </div>
        <span class="prob-pct ${isTop ? 'top' : ''}">${pctStr}</span>
      `;
      container.appendChild(row);
    } else {
      // リアルタイム更新: DOM を再生成せず値だけ更新
      const row  = existingRows[digit];
      const fill = row.querySelector('.prob-bar-fill');
      const pct  = row.querySelector('.prob-pct');
      fill.style.width = widPct;
      fill.className   = `prob-bar-fill ${isTop ? 'top' : ''}`;
      pct.textContent  = pctStr;
      pct.className    = `prob-pct ${isTop ? 'top' : ''}`;
    }
  }
}

// ══════════════════════════════════════════════════════════════
//  ユーティリティ
// ══════════════════════════════════════════════════════════════

function setStatus(msg, type = '') {
  const el = document.getElementById('status');
  el.textContent = msg;
  el.className   = type ? `status ${type}` : 'status';
}
