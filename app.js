const canvas = document.getElementById('draw');
const ctx = canvas.getContext('2d');
const modelSelect = document.getElementById('modelSelect');
const epSelect = document.getElementById('epSelect');
const loadBtn = document.getElementById('loadBtn');
const crayonBtn = document.getElementById('crayonBtn');
const gommeBtn = document.getElementById('gommeBtn');
const clearBtn = document.getElementById('clearBtn');
const statusEl = document.getElementById('status');
const msgEl = document.getElementById('msg');
const resultEl = document.getElementById('result');
const barsEl = document.getElementById('bars');
const currentModelEl = document.getElementById('currentModel');

let session = null;
let mode = 'crayon';
let drawing = false;
let predictTimeout = null;

ctx.fillStyle = 'black';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.lineWidth = 20;
ctx.lineCap = 'round';
ctx.lineJoin = 'round';

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const p = e.touches ? e.touches[0] : e;
  return {
    x: (p.clientX - rect.left) * (canvas.width / rect.width),
    y: (p.clientY - rect.top) * (canvas.height / rect.height)
  };
}

let lastX = 0, lastY = 0;

function startDraw(e) {
  drawing = true;
  const { x, y } = getPos(e);
  lastX = x;
  lastY = y;
}

function draw(e) {
  if (!drawing) return;
  const { x, y } = getPos(e);
  ctx.strokeStyle = mode === 'crayon' ? 'white' : 'black';
  ctx.beginPath();
  ctx.moveTo(lastX, lastY);
  ctx.lineTo(x, y);
  ctx.stroke();
  lastX = x;
  lastY = y;
  
  if (session) {
    clearTimeout(predictTimeout);
    predictTimeout = setTimeout(() => {
      predict();
    }, 150);
  }
}

function endDraw() {
  drawing = false;
  if (session) {
    clearTimeout(predictTimeout);
    setTimeout(() => {
      predict();
    }, 50);
  }
}

canvas.addEventListener('pointerdown', startDraw);
canvas.addEventListener('pointermove', draw);
canvas.addEventListener('pointerup', endDraw);
canvas.addEventListener('pointerleave', endDraw);

crayonBtn.addEventListener('click', () => {
  mode = 'crayon';
  crayonBtn.className = 'rounded border-2 border-blue-500 bg-blue-50 px-3 py-1 text-sm font-medium';
  gommeBtn.className = 'rounded border-2 border-transparent px-3 py-1 text-sm font-medium hover:bg-gray-100';
});

gommeBtn.addEventListener('click', () => {
  mode = 'gomme';
  gommeBtn.className = 'rounded border-2 border-blue-500 bg-blue-50 px-3 py-1 text-sm font-medium';
  crayonBtn.className = 'rounded border-2 border-transparent px-3 py-1 text-sm font-medium hover:bg-gray-100';
});

clearBtn.addEventListener('click', () => {
  ctx.fillStyle = 'black';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  resultEl.textContent = 'Je pense : — (—%)';
  barsEl.innerHTML = '';
  clearTimeout(predictTimeout);
});

async function checkWebGPU() {
  const ok = !!navigator.gpu && (await ort.env.webgpu.isSupported());
  if (!ok) {
    msgEl.textContent = 'WebGPU requis. Chrome/Edge ≥113, accélération matérielle ON, chrome://flags/#enable-unsafe-webgpu si besoin.';
    loadBtn.disabled = true;
    statusEl.textContent = 'EP: — | Chargement: —';
    return false;
  }
  msgEl.textContent = '';
  statusEl.textContent = 'EP: — | Chargement: —';
  return true;
}

async function loadModel() {
  let modelUrl = modelSelect.value;
  if (!modelUrl.startsWith('./') && !modelUrl.startsWith('/')) {
    modelUrl = './' + modelUrl;
  }

  const t0 = performance.now();
  try {
    session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['webgpu'] });
    const dt = (performance.now() - t0).toFixed(0);
    const ep = session.executionProvider || 'webgpu';
    statusEl.textContent = `EP: ${ep} | Chargement: ${dt} ms`;
    console.log('ORT EP used:', ep);
    
    const modelName = modelUrl.includes('cnn') ? 'CNN (Conv2d + MaxPool)' : 'MLP (784 → 128 → 10)';
    const inputShape = modelUrl.includes('cnn') ? '[1,1,28,28]' : '[1,784]';
    const configMatch = modelUrl.match(/_config(\d)/);
    const configText = configMatch ? ` Config ${configMatch[1]}` : '';
    currentModelEl.textContent = `✅ Modèle actif: ${modelName}${configText} | Entrée: ${inputShape}`;
    currentModelEl.className = 'text-xs text-center text-emerald-600 font-medium';
    
    msgEl.textContent = '';
  } catch (err) {
    console.error('Échec chargement:', err);
    const errorMsg = err.message || String(err);
    msgEl.textContent = `Échec chargement: ${errorMsg.substring(0, 100)}`;
    currentModelEl.textContent = 'Aucun modèle chargé';
    currentModelEl.className = 'text-xs text-center text-gray-500';
    session = null;
  }
}

loadBtn.addEventListener('click', loadModel);

function to28x28ArrayMNISTlike() {
  const sctx = canvas.getContext('2d');
  const src = sctx.getImageData(0, 0, canvas.width, canvas.height).data;

  let minx = 9999, miny = 9999, maxx = -1, maxy = -1;
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      const i = (y * canvas.width + x) * 4;
      if (src[i] > 10) {
        if (x < minx) minx = x;
        if (y < miny) miny = y;
        if (x > maxx) maxx = x;
        if (y > maxy) maxy = y;
      }
    }
  }
  if (maxx < 0) return new Float32Array(28*28);

  const pad = 20;
  minx = Math.max(0, minx - pad);
  miny = Math.max(0, miny - pad);
  maxx = Math.min(canvas.width - 1, maxx + pad);
  maxy = Math.min(canvas.height - 1, maxy + pad);
  const bw = maxx - minx + 1, bh = maxy - miny + 1;

  const tmp = document.createElement('canvas');
  tmp.width = 28; tmp.height = 28;
  const tctx = tmp.getContext('2d');
  tctx.fillStyle = 'black'; tctx.fillRect(0,0,28,28);
  tctx.imageSmoothingEnabled = true;

  const scale = 20 / Math.max(bw, bh);
  const dw = Math.max(1, Math.round(bw * scale));
  const dh = Math.max(1, Math.round(bh * scale));
  const dx = Math.round((28 - dw) / 2);
  const dy = Math.round((28 - dh) / 2);
  tctx.drawImage(canvas, minx, miny, bw, bh, dx, dy, dw, dh);

  const d = tctx.getImageData(0, 0, 28, 28).data;
  const out = new Float32Array(28 * 28);
  for (let i = 0, j = 0; i < d.length; i += 4, j++) {
    let v = d[i] / 255.0;
    if (v < 0.1) v = 0;
    out[j] = v;
  }
  return out;
}

function makeInputTensor(modelUrl) {
  const arr = to28x28ArrayMNISTlike();
  if (modelUrl.includes('cnn')) {
    return new ort.Tensor('float32', arr, [1, 1, 28, 28]);
  } else {
    return new ort.Tensor('float32', arr, [1, 784]);
  }
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map(v => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / sum);
}

async function predict() {
  if (!session) {
    msgEl.textContent = 'Chargez d\'abord un modèle.';
    return;
  }

  const t0 = performance.now();
  const input = makeInputTensor(modelSelect.value);
  const inputNames = session.inputNames || ['input'];
  const feeds = { [inputNames[0]]: input };
  
  const outputMap = await session.run(feeds);
  const inferenceTime = (performance.now() - t0).toFixed(1);
  
  console.log('Output keys:', Object.keys(outputMap));
  console.log('Session input names:', session.inputNames);
  console.log('Session output names:', session.outputNames);

  const outputName = session.outputNames?.[0] || Object.keys(outputMap)[0];
  const output = outputMap[outputName];
  console.log('Output shape:', output.dims, 'data length:', output.data.length);
  
  const logits = Array.from(output.data);
  console.log('Logits:', logits);
  
  const probs = softmax(logits);
  console.log('Probs:', probs);

  const best = probs.indexOf(Math.max(...probs));
  const pct = (probs[best] * 100).toFixed(1);
  resultEl.textContent = `Je pense : ${best} (${pct}%) | ${inferenceTime} ms`;

  barsEl.innerHTML = '';
  for (let i = 0; i < 10; i++) {
    const p = (probs[i] * 100).toFixed(1);
    const row = document.createElement('div');
    row.className = 'flex items-center gap-2';
    row.innerHTML = `
      <span class="w-3 text-right text-sm">${i}</span>
      <div class="flex-1 bg-gray-200 h-3 rounded overflow-hidden">
        <div class="bg-blue-500 h-3 rounded" style="width: ${p}%"></div>
      </div>
      <span class="w-12 text-right text-sm tabular-nums">${p}%</span>
    `;
    barsEl.appendChild(row);
  }
}

(async () => {
  await checkWebGPU();
})();
