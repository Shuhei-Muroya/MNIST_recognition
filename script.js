/**
 * script.js — MNIST 手書き数字認識デモ  v1.2
 *
 * - 常にリアルタイム推論（描きながら確率バーが更新）
 * - 常に NN + ロジスティック回帰の両方を表示
 * - 消去ボタンのみ
 */

'use strict';

const REALTIME_DEBOUNCE_MS = 100;

let nnWeights     = null;
let logisticModel = null;
let realtimeTimer = null;
let isDrawing     = false;
let hasDrawn      = false;

const canvas = document.getElementById('drawCanvas');
const ctx    = canvas.getContext('2d');

// ══════════════════════════════════════════════════════════════
//  初期化
// ══════════════════════════════════════════════════════════════
window.addEventListener('load', async () => {
  initCanvas();
  await loadModels();
});

// ══════════════════════════════════════════════════════════════
//  キャンバス描画
// ══════════════════════════════════════════════════════════════

function initCanvas() {
  ctx.strokeStyle = '#000000';
  ctx.lineWidth   = 18;
  ctx.lineCap     = 'round';
  ctx.lineJoin    = 'round';
  ctx.fillStyle   = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  canvas.addEventListener('mousedown',  onPointerDown);
  canvas.addEventListener('mousemove',  onPointerMove);
  canvas.addEventListener('mouseup',    onPointerUp);
  canvas.addEventListener('mouseleave', onPointerUp);

  canvas.addEventListener('touchstart', e => { e.preventDefault(); onPointerDown(e.touches[0]); }, { passive: false });
  canvas.addEventListener('touchmove',  e => { e.preventDefault(); onPointerMove(e.touches[0]); }, { passive: false });
  canvas.addEventListener('touchend',   e => { e.preventDefault(); onPointerUp();                }, { passive: false });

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

  // デバウンスして推論
  clearTimeout(realtimeTimer);
  realtimeTimer = setTimeout(predict, REALTIME_DEBOUNCE_MS);
}

function onPointerUp() {
  if (!isDrawing) return;
  isDrawing = false;
  ctx.beginPath();

  // ストローク完了時は即座に推論
  if (hasDrawn) {
    clearTimeout(realtimeTimer);
    predict();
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
  let nnOk = false, lrOk = false;

  try {
    setStatus('ニューラルネットワークを読み込み中...');
    const res = await fetch('nn_weights.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    nnWeights = await res.json();
    nnOk = true;
  } catch (err) {
    console.warn('[NN] 読み込み失敗:', err.message);
  }

  try {
    setStatus('ロジスティック回帰を読み込み中...');
    const res = await fetch('logistic.json');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    logisticModel = await res.json();
    lrOk = true;
  } catch (err) {
    console.warn('[LR] 読み込み失敗:', err.message);
  }

  if (nnOk && lrOk) {
    setStatus('✓ 読み込み完了 — 数字を描くと自動で判別します', 'ok');
  } else if (nnOk) {
    setStatus('⚠ NN のみ読み込み完了', 'warn');
  } else if (lrOk) {
    setStatus('⚠ ロジスティック回帰のみ読み込み完了', 'warn');
  } else {
    setStatus('✗ 読み込み失敗。ローカルサーバー経由で開いてください。', 'error');
  }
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
  x1 = Math.max(0, x1 - pad);  x2 = Math.min(W - 1, x2 + pad);
  y1 = Math.max(0, y1 - pad);  y2 = Math.min(H - 1, y2 + pad);

  const size = Math.max(x2 - x1, y2 - y1);
  const cx   = (x1 + x2) / 2, cy = (y1 + y2) / 2;
  const nx1  = Math.max(0, Math.floor(cx - size / 2));
  const ny1  = Math.max(0, Math.floor(cy - size / 2));
  const nx2  = Math.min(W, nx1 + size);
  const ny2  = Math.min(H, ny1 + size);

  const off = document.createElement('canvas');
  off.width = 28; off.height = 28;
  const offCtx = off.getContext('2d');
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
//  推論
// ══════════════════════════════════════════════════════════════

function inferNN(inputArr) {
  if (!nnWeights) return null;
  let x = Array.from(inputArr);
  for (const { units, activation, kernel, bias } of nnWeights.layers) {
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
  return { prediction: x.indexOf(Math.max(...x)), probs: x };
}

function inferLogistic(inputArr) {
  if (!logisticModel) return null;
  const { coef, intercept } = logisticModel;
  const scores = new Float32Array(10);
  for (let c = 0; c < 10; c++) {
    let s = intercept[c];
    for (let j = 0; j < 784; j++) s += coef[c][j] * inputArr[j];
    scores[c] = s;
  }
  const mx   = Math.max(...scores);
  const exps = Array.from(scores).map(s => Math.exp(s - mx));
  const sum  = exps.reduce((a, b) => a + b, 0);
  const probs = exps.map(e => e / sum);
  return { prediction: probs.indexOf(Math.max(...probs)), probs };
}

// ══════════════════════════════════════════════════════════════
//  判別 & 描画
// ══════════════════════════════════════════════════════════════

function predict() {
  if (!hasDrawn) return;

  const input    = preprocessCanvas();
  const nnResult = inferNN(input);
  const lrResult = inferLogistic(input);

  document.getElementById('results').style.display = 'flex';

  if (nnResult) renderResult('nn', nnResult.prediction, nnResult.probs);
  if (lrResult) renderResult('lr', lrResult.prediction, lrResult.probs);
}

function renderResult(prefix, prediction, probs) {
  document.getElementById(`${prefix}-pred`).textContent = prediction;

  const container = document.getElementById(`${prefix}-probs`);
  const maxProb   = Math.max(...probs);
  const existing  = container.querySelectorAll('.prob-row');

  for (let digit = 0; digit < 10; digit++) {
    const p      = probs[digit];
    const isTop  = p === maxProb;
    const pctStr = (p * 100).toFixed(1) + '%';
    const widPct = (p * 100).toFixed(3) + '%';

    if (existing.length === 0) {
      // 初回生成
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
      // 更新のみ（DOM 再生成なし）
      const row  = existing[digit];
      const fill = row.querySelector('.prob-bar-fill');
      const pct  = row.querySelector('.prob-pct');
      fill.style.width = widPct;
      fill.className   = `prob-bar-fill${isTop ? ' top' : ''}`;
      pct.textContent  = pctStr;
      pct.className    = `prob-pct${isTop ? ' top' : ''}`;
    }
  }
}

function setStatus(msg, type = '') {
  const el = document.getElementById('status');
  el.textContent = msg;
  el.className   = type ? `status ${type}` : 'status';
}
