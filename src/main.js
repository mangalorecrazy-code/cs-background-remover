
import {
  AutoModel,
  RawImage,
  Tensor
} from '@huggingface/transformers';

import './style.css';

const MODEL_ID = 'shozebDev/birefnet-lite-512-onnx';
const MAX_FILE_SIZE = 15 * 1024 * 1024;
const MODEL_SIZE = 512;
const MAX_UNDO = 8;

const app = document.querySelector('#app');

app.innerHTML = `
  <header class="topbar">
    <a class="brand" href="#">
      <span class="brand-icon">CS</span>
      <strong>CS Background Remover</strong>
    </a>
    <span class="free-badge">100% FREE</span>
  </header>

  <main class="hero">
    <div class="eyebrow"><span></span> AI-POWERED IMAGE EDITING</div>
    <h1>Remove backgrounds.<br><span>Keep every detail.</span></h1>
    <p class="subtitle">
      Remove backgrounds directly in your browser.
      Your images stay on your device.
    </p>

    <section class="workspace">
      <div class="upload-panel" id="drop-zone">
        <div class="upload-icon">✦</div>
        <h2>Upload your image</h2>
        <p>Choose a photo or drag and drop it here.</p>
        <button class="primary-btn" id="choose-btn" type="button">
          Choose an image
        </button>
        <small>JPG, PNG or WebP · Maximum 15 MB</small>
        <input id="file-input" type="file"
          accept="image/jpeg,image/png,image/webp" hidden>
      </div>

      <div class="editor" id="editor" hidden>
        <div class="preview-grid">
          <div class="preview-card">
            <div class="preview-label">ORIGINAL</div>
            <img id="original-image" alt="Original image">
          </div>

          <div class="preview-card">
            <div class="preview-label">BACKGROUND REMOVED</div>
            <div class="transparent-bg">
              <canvas id="result-canvas"
                aria-label="Background removed image"
                style="display:block;max-width:100%;max-height:500px;width:auto;height:auto;object-fit:contain;touch-action:none;cursor:crosshair"
                hidden></canvas>
              <div id="result-placeholder">
                Your processed image will appear here.
              </div>
            </div>
          </div>
        </div>

        <div id="brush-tools" hidden>
          <div class="actions">
            <button class="secondary-btn" id="erase-btn"
              type="button">Erase ✓</button>
            <button class="secondary-btn" id="restore-btn"
              type="button">Restore</button>
            <button class="secondary-btn" id="undo-btn"
              type="button" disabled>Undo</button>
            <label>
              Brush size
              <input id="brush-size" type="range"
                min="4" max="100" value="24">
            </label>
          </div>
          <small>Use Erase or Restore to correct the edges.</small>
        </div>

        <p class="status" id="status" role="status" aria-live="polite">
          Image ready.
        </p>

        <div class="actions">
          <button class="primary-btn" id="remove-btn" type="button">
            Remove background
          </button>
          <button class="secondary-btn" id="download-btn"
            type="button" disabled>Download PNG ↓</button>
          <button class="secondary-btn" id="reset-btn"
            type="button">Choose another</button>
        </div>
      </div>
    </section>

    <section class="features">
      <div><span>✦</span><strong>AI powered</strong><small>Automatic removal</small></div>
      <div><span>⌘</span><strong>Private processing</strong><small>Browser-based AI</small></div>
      <div><span>↓</span><strong>Transparent PNG</strong><small>Ready to download</small></div>
    </section>
  </main>

  <footer>
    <center>Made with care by <strong>CS Edits</strong> · Free to use</center>
  </footer>
`;

// ---------- Elements ----------

const $ = selector => document.querySelector(selector);

const dropZone = $('#drop-zone');
const fileInput = $('#file-input');
const chooseBtn = $('#choose-btn');
const editor = $('#editor');
const originalImage = $('#original-image');
const resultCanvas = $('#result-canvas');
const resultPlaceholder = $('#result-placeholder');
const brushTools = $('#brush-tools');
const eraseBtn = $('#erase-btn');
const restoreBtn = $('#restore-btn');
const undoBtn = $('#undo-btn');
const brushSize = $('#brush-size');
const status = $('#status');
const removeBtn = $('#remove-btn');
const downloadBtn = $('#download-btn');
const resetBtn = $('#reset-btn');

const resultCtx = resultCanvas.getContext('2d', {
  willReadFrequently: true
});

// ---------- State ----------

let sourceCanvas = null;
let originalUrl = null;
let modelPromise = null;
let busy = false;
let operationId = 0;
let brushMode = 'erase';
let lastPoint = null;
let undoStack = [];
let hasResult = false;

// ---------- Model loader ----------

async function loadModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      if (navigator.gpu) {
        try {
          setStatus('Loading the lightweight AI model for your GPU...');

          return await AutoModel.from_pretrained(MODEL_ID, {
            dtype: 'fp16',
            device: 'webgpu'
          });
        } catch (error) {
          console.warn(
            'WebGPU loading failed; trying CPU/WASM instead.',
            error
          );
        }
      }

      setStatus('Loading the AI model for CPU processing...');

      return await AutoModel.from_pretrained(MODEL_ID, {
        dtype: 'fp32',
        device: 'wasm'
      });
    })();
  }

  try {
    return await modelPromise;
  } catch (error) {
    modelPromise = null;
    throw error;
  }
}

// ---------- Helpers ----------

function setStatus(message) {
  status.textContent = message;
}

function setBusy(value) {
  busy = value;
  removeBtn.disabled = value;
  chooseBtn.disabled = value;
  resetBtn.disabled = value;

  removeBtn.textContent = value
    ? 'Processing image...'
    : 'Remove background';
}

function canvasToBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => {
      if (blob) resolve(blob);
      else reject(new Error('Could not create image data.'));
    }, 'image/png');
  });
}

function clearResult() {
  resultCanvas.width = 0;
  resultCanvas.height = 0;
  resultCanvas.hidden = true;
  resultPlaceholder.hidden = false;
  brushTools.hidden = true;
  downloadBtn.disabled = true;
  undoBtn.disabled = true;
  undoStack = [];
  lastPoint = null;
  hasResult = false;
}

function clearAll() {
  operationId++;

  if (originalUrl) URL.revokeObjectURL(originalUrl);

  originalUrl = null;
  sourceCanvas = null;

  clearResult();

  originalImage.removeAttribute('src');
  fileInput.value = '';
  editor.hidden = true;
  dropZone.hidden = false;

  setStatus('Upload an image to begin.');
}

function makeSourceCanvas(file) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    const url = URL.createObjectURL(file);

    image.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;

        const ctx = canvas.getContext('2d', {
          willReadFrequently: true
        });

        ctx.drawImage(image, 0, 0);
        URL.revokeObjectURL(url);
        resolve(canvas);
      } catch (error) {
        URL.revokeObjectURL(url);
        reject(error);
      }
    };

    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not open this image.'));
    };

    image.src = url;
  });
}

async function loadFile(file) {
  if (busy || !file) return;

  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
    alert('Please choose a JPG, PNG or WebP image.');
    return;
  }

  if (file.size > MAX_FILE_SIZE) {
    alert('This image exceeds 15 MB. Please choose a smaller image.');
    return;
  }

  clearAll();
  const id = operationId;

  try {
    setStatus('Opening your image...');

    const canvas = await makeSourceCanvas(file);
    if (id !== operationId) return;

    sourceCanvas = canvas;
    originalUrl = URL.createObjectURL(file);
    originalImage.src = originalUrl;

    dropZone.hidden = true;
    editor.hidden = false;

    setStatus('Image ready. Click Remove background.');
  } catch (error) {
    console.error(error);
    alert(error.message || 'Could not open the image.');
  }
}

// ---------- Image input ----------

chooseBtn.addEventListener('click', () => {
  if (!busy) fileInput.click();
});

fileInput.addEventListener('change', event => {
  loadFile(event.target.files?.[0]);
});

dropZone.addEventListener('dragover', event => {
  event.preventDefault();
  dropZone.classList.add('dragging');
});

dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('dragging');
});

dropZone.addEventListener('drop', event => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
  loadFile(event.dataTransfer?.files?.[0]);
});

// ---------- Prepare BiRefNet input ----------

async function prepareModelInput(source) {
  // The Lite model requires a fixed 512 × 512 RGB image.
  const rawImage = await RawImage.fromBlob(
    await canvasToBlob(source)
  );

  const resized = await rawImage
    .rgb()
    .resize(MODEL_SIZE, MODEL_SIZE);

  const pixels = resized.data;
  const planeSize = MODEL_SIZE * MODEL_SIZE;
  const normalized = new Float32Array(3 * planeSize);

  // Convert RGB HWC pixels to normalized CHW tensor.
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];

  for (let i = 0; i < planeSize; i++) {
    normalized[i] =
      (pixels[i * 3] / 255 - mean[0]) / std[0];

    normalized[planeSize + i] =
      (pixels[i * 3 + 1] / 255 - mean[1]) / std[1];

    normalized[2 * planeSize + i] =
      (pixels[i * 3 + 2] / 255 - mean[2]) / std[2];
  }

  return new Tensor(
    'float32',
    normalized,
    [1, 3, MODEL_SIZE, MODEL_SIZE]
  );
}

// ---------- AI background removal ----------

removeBtn.addEventListener('click', async () => {
  if (!sourceCanvas || busy) return;

  const id = ++operationId;

  setBusy(true);
  clearResult();

  try {
    setStatus('Loading the AI model. The first download may take time...');

    const model = await loadModel();
    if (id !== operationId) return;

    setStatus('Preparing image for AI...');

    const pixelValues = await prepareModelInput(sourceCanvas);
    if (id !== operationId) return;

    setStatus('AI is identifying the foreground...');

    const output = await model({
      input_image: pixelValues
    });

    if (id !== operationId) return;

    if (!output.output_image?.[0]) {
      throw new Error('The model did not return a foreground mask.');
    }

    // The model returns logits. Apply sigmoid to get alpha values.
    const maskTensor = output.output_image[0]
      .sigmoid()
      .mul(255)
      .to('uint8');

    let maskImage = RawImage.fromTensor(maskTensor);

    if (maskImage.channels !== 1) {
      maskImage = maskImage.grayscale();
    }

    const fullMask = await maskImage.resize(
      sourceCanvas.width,
      sourceCanvas.height
    );

    if (id !== operationId) return;

    const width = sourceCanvas.width;
    const height = sourceCanvas.height;
    const pixelCount = width * height;

    if (fullMask.data.length < pixelCount) {
      throw new Error('The model returned an invalid mask.');
    }

    // Copy the original pixels. Only their alpha is changed.
    resultCanvas.width = width;
    resultCanvas.height = height;

    resultCtx.clearRect(0, 0, width, height);
    resultCtx.drawImage(sourceCanvas, 0, 0);

    const imageData = resultCtx.getImageData(0, 0, width, height);
    const pixels = imageData.data;
    const mask = fullMask.data;

    for (let i = 0; i < pixelCount; i++) {
      pixels[i * 4 + 3] = mask[i];
    }

    resultCtx.putImageData(imageData, 0, 0);

    resultCanvas.hidden = false;
    resultPlaceholder.hidden = true;
    brushTools.hidden = false;
    downloadBtn.disabled = false;
    hasResult = true;

    undoStack = [];
    undoBtn.disabled = true;
    setBrushMode('erase');

    setStatus(
      'Background removal complete. Check the edges and correct them if needed.'
    );
  } catch (error) {
    if (id !== operationId) return;

    console.error('Background removal error:', error);
    clearResult();

    setStatus(
      'Processing failed: ' +
      (error instanceof Error ? error.message : String(error))
    );
  } finally {
    if (id === operationId) setBusy(false);
  }
});

// ---------- Erase and Restore brushes ----------

function setBrushMode(mode) {
  brushMode = mode;

  const erasing = mode === 'erase';

  eraseBtn.textContent = erasing ? 'Erase ✓' : 'Erase';
  restoreBtn.textContent = erasing ? 'Restore' : 'Restore ✓';

  eraseBtn.setAttribute('aria-pressed', String(erasing));
  restoreBtn.setAttribute('aria-pressed', String(!erasing));
}

function getPoint(event) {
  const rect = resultCanvas.getBoundingClientRect();

  if (!rect.width || !rect.height) return null;

  const scaleX = resultCanvas.width / rect.width;
  const scaleY = resultCanvas.height / rect.height;

  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
    radius: Number(brushSize.value) * (scaleX + scaleY) / 4
  };
}

function createBrushMask(from, to) {
  const mask = document.createElement('canvas');
  mask.width = resultCanvas.width;
  mask.height = resultCanvas.height;

  const ctx = mask.getContext('2d');
  const radius = Math.max(1, to.radius);

  ctx.fillStyle = '#fff';
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = radius * 2;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(to.x, to.y, radius, 0, Math.PI * 2);
  ctx.fill();

  return mask;
}

function paint(from, to) {
  if (!sourceCanvas || !hasResult) return;

  const mask = createBrushMask(from, to);

  if (brushMode === 'erase') {
    resultCtx.save();
    resultCtx.globalCompositeOperation = 'destination-out';
    resultCtx.drawImage(mask, 0, 0);
    resultCtx.restore();
    return;
  }

  const patch = document.createElement('canvas');
  patch.width = sourceCanvas.width;
  patch.height = sourceCanvas.height;

  const patchCtx = patch.getContext('2d');
  patchCtx.drawImage(sourceCanvas, 0, 0);
  patchCtx.globalCompositeOperation = 'destination-in';
  patchCtx.drawImage(mask, 0, 0);

  resultCtx.save();
  resultCtx.globalCompositeOperation = 'source-over';
  resultCtx.drawImage(patch, 0, 0);
  resultCtx.restore();
}

resultCanvas.addEventListener('pointerdown', event => {
  if (busy || resultCanvas.hidden || event.button !== 0) return;

  event.preventDefault();

  try {
    resultCanvas.setPointerCapture(event.pointerId);
  } catch {}

  undoStack.push(
    resultCtx.getImageData(
      0, 0, resultCanvas.width, resultCanvas.height
    )
  );

  if (undoStack.length > MAX_UNDO) undoStack.shift();
  undoBtn.disabled = false;

  lastPoint = getPoint(event);

  if (lastPoint) paint(lastPoint, lastPoint);
});

resultCanvas.addEventListener('pointermove', event => {
  if (!lastPoint || busy) return;

  const point = getPoint(event);
  if (!point) return;

  paint(lastPoint, point);
  lastPoint = point;
});

for (const eventName of [
  'pointerup',
  'pointercancel',
  'lostpointercapture'
]) {
  resultCanvas.addEventListener(eventName, () => {
    lastPoint = null;
  });
}

eraseBtn.addEventListener('click', () => setBrushMode('erase'));
restoreBtn.addEventListener('click', () => setBrushMode('restore'));

undoBtn.addEventListener('click', () => {
  const previous = undoStack.pop();

  if (previous) {
    resultCtx.putImageData(previous, 0, 0);
  }

  undoBtn.disabled = undoStack.length === 0;
});

// ---------- Download transparent PNG ----------

downloadBtn.addEventListener('click', async () => {
  if (busy || !hasResult || resultCanvas.hidden) return;

  try {
    const blob = await canvasToBlob(resultCanvas);
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');

    link.href = url;
    link.download = 'cs-background-removed.png';

    document.body.appendChild(link);
    link.click();
    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 2000);
  } catch (error) {
    console.error(error);
    setStatus('Could not download the PNG. Please try again.');
  }
});

// ---------- Reset ----------

resetBtn.addEventListener('click', () => {
  if (!busy) clearAll();
});

window.addEventListener('beforeunload', () => {
  if (originalUrl) URL.revokeObjectURL(originalUrl);
});
