(function () {
  'use strict';

  const LABELS = '1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  const MAX_SIZE = 800;

  const uploadZone = document.getElementById('uploadZone');
  const fileInput = document.getElementById('fileInput');
  const uploadText = document.getElementById('uploadText');
  const uploadPreview = document.getElementById('uploadPreview');
  const statusLine = document.getElementById('statusLine');
  const processBtn = document.getElementById('processBtn');
  const resultSection = document.getElementById('resultSection');
  const outputCanvas = document.getElementById('outputCanvas');
  const legendEl = document.getElementById('legend');
  const downloadSvgBtn = document.getElementById('downloadSvgBtn');
  const downloadPngBtn = document.getElementById('downloadPngBtn');
  const svgPreview = document.getElementById('svgPreview');
  const progressSteps = document.getElementById('progressSteps');
  const progressStepsList = document.getElementById('progressStepsList');
  const processStages = document.getElementById('processStages');
  const processStagesTabs = document.getElementById('processStagesTabs');
  const processStageImage = document.getElementById('processStageImage');
  const cropSection = document.getElementById('cropSection');
  const cropCanvas = document.getElementById('cropCanvas');
  const cropContainer = document.getElementById('cropContainer');
  const formatA4Btn = document.getElementById('formatA4');
  const formatA5Btn = document.getElementById('formatA5');

  const FORMAT_A4_RATIO = 210 / 297;
  const FORMAT_A5_RATIO = 148 / 210;

  let cropState = {
    aspect: 210 / 297,
    scale: 1,
    offsetX: 0,
    offsetY: 0,
    panStart: null
  };

  const PIPELINE_STEP_NAMES = [
    'Подготовка изображения',
    'Квантование изображения',
    'Очистка карты зон',
    'Векторизация границ',
    'Сегментация границ',
    'Расстановка меток'
  ];

  let sourceImage = null;
  let imageData = null;
  let width = 0;
  let height = 0;
  let progressIntervalId = null;
  const REQUEST_TIMEOUT_MS = 120000;

  function setStatus(text, isProgress, isError) {
    statusLine.textContent = '';
    statusLine.className = 'status-line' + (isProgress ? ' progress' : '') + (isError ? ' error' : '');
    if (isProgress && text) {
      const span = document.createElement('span');
      span.className = 'spinner';
      span.setAttribute('aria-hidden', 'true');
      statusLine.appendChild(span);
      statusLine.appendChild(document.createTextNode(' ' + text));
    } else if (text) {
      statusLine.textContent = text;
    }
  }

  function showProgressSteps() {
    progressSteps.hidden = false;
    progressStepsList.innerHTML = '';
    PIPELINE_STEP_NAMES.forEach(function (name, i) {
      var el = document.createElement('div');
      el.className = 'progress-step';
      el.setAttribute('data-step', String(i + 1));
      el.innerHTML = '<span class="progress-step-bar"></span><span>Процесс ' + (i + 1) + ': ' + name + '</span>';
      progressStepsList.appendChild(el);
    });
  }

  function setProgressStepActive(step1based) {
    var steps = progressStepsList.querySelectorAll('.progress-step');
    steps.forEach(function (el, i) {
      var n = i + 1;
      el.classList.toggle('active', n === step1based);
      el.classList.toggle('done', n < step1based);
    });
  }

  function setProgressStepsDone() {
    if (progressIntervalId) {
      clearInterval(progressIntervalId);
      progressIntervalId = null;
    }
    var steps = progressStepsList.querySelectorAll('.progress-step');
    steps.forEach(function (el) {
      el.classList.remove('active');
      el.classList.add('done');
    });
  }

  uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('dragover');
  });
  uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
  uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) loadFile(file);
  });
  fileInput.addEventListener('change', () => {
    const file = fileInput.files[0];
    if (file) loadFile(file);
  });

  let currentSvgString = null;

  processBtn.addEventListener('click', processImage);
  downloadSvgBtn.addEventListener('click', () => {
    if (!currentSvgString) return;
    const blob = new Blob([currentSvgString], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.download = 'numpaint-раскраска.svg';
    link.href = url;
    link.click();
    URL.revokeObjectURL(url);
  });
  downloadPngBtn.addEventListener('click', () => {
    if (currentSvgString) {
      var img = new Image();
      var blob = new Blob([currentSvgString], { type: 'image/svg+xml;charset=utf-8' });
      var url = URL.createObjectURL(blob);
      img.onload = function () {
        var c = document.createElement('canvas');
        c.width = 2480;
        c.height = 3508;
        var ctx = c.getContext('2d');
        ctx.fillStyle = 'white';
        ctx.fillRect(0, 0, c.width, c.height);
        ctx.drawImage(img, 0, 0, c.width, c.height);
        c.toBlob(function (blob) {
          URL.revokeObjectURL(url);
          if (!blob) return;
          var a = document.createElement('a');
          a.download = 'numpaint-раскраска.png';
          a.href = URL.createObjectURL(blob);
          a.click();
          URL.revokeObjectURL(a.href);
        }, 'image/png', 0.95);
      };
      img.onerror = function () { URL.revokeObjectURL(url); };
      img.src = url;
    } else if (outputCanvas.width) {
      var link = document.createElement('a');
      link.download = 'numpaint-раскраска.png';
      link.href = outputCanvas.toDataURL('image/png');
      link.click();
    }
  });

  function loadFile(file) {
    setStatus('Загрузка изображения…', true, false);
    uploadText.hidden = true;
    uploadPreview.hidden = true;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      URL.revokeObjectURL(url);
      sourceImage = img;
      setStatus('');
      uploadText.hidden = true;
      uploadPreview.hidden = false;
      const thumb = document.createElement('img');
      thumb.src = URL.createObjectURL(file);
      thumb.alt = '';
      thumb.onload = () => URL.revokeObjectURL(thumb.src);
      const nameEl = document.createElement('div');
      nameEl.className = 'upload-filename';
      nameEl.textContent = '✓ ' + (file.name || 'Изображение загружено');
      uploadPreview.innerHTML = '';
      uploadPreview.appendChild(thumb);
      uploadPreview.appendChild(nameEl);
      cropSection.hidden = false;
      requestAnimationFrame(function () {
        initCropEditor();
      });
      processBtn.disabled = false;
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      setStatus('Не удалось загрузить изображение.', false, true);
      uploadText.hidden = false;
      uploadPreview.hidden = true;
      alert('Не удалось загрузить изображение.');
    };
    img.src = url;
  }

  function getCropBox() {
    const cw = cropCanvas.width;
    const ch = cropCanvas.height;
    const R = cropState.aspect;
    let cropW, cropH;
    if (cw / ch > R) {
      cropH = ch;
      cropW = ch * R;
    } else {
      cropW = cw;
      cropH = cw / R;
    }
    const left = (cw - cropW) / 2;
    const top = (ch - cropH) / 2;
    return { left, top, width: cropW, height: cropH };
  }

  function getMinScale() {
    if (!sourceImage) return 0.2;
    const box = getCropBox();
    const imgH = sourceImage.naturalHeight;
    return box.height / imgH;
  }

  function fitImageToCrop() {
    if (!sourceImage) return;
    const imgW = sourceImage.naturalWidth;
    const imgH = sourceImage.naturalHeight;
    const box = getCropBox();
    const scale = Math.min(box.width / imgW, box.height / imgH);
    cropState.scale = scale;
    cropState.offsetX = box.left + (box.width - imgW * scale) / 2;
    cropState.offsetY = box.top + (box.height - imgH * scale) / 2;
    drawCropView();
  }

  function drawCropView() {
    if (!sourceImage || !cropCanvas) return;
    const ctx = cropCanvas.getContext('2d');
    const cw = cropCanvas.width;
    const ch = cropCanvas.height;
    const box = getCropBox();
    const s = cropState.scale;
    const ox = cropState.offsetX;
    const oy = cropState.offsetY;
    const imgW = sourceImage.naturalWidth;
    const imgH = sourceImage.naturalHeight;

    ctx.fillStyle = '#2a2a3e';
    ctx.fillRect(0, 0, cw, ch);
    ctx.save();
    ctx.translate(ox, oy);
    ctx.scale(s, s);
    ctx.drawImage(sourceImage, 0, 0, imgW, imgH, 0, 0, imgW, imgH);
    ctx.restore();

    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(0, 0, cw, box.top);
    ctx.fillRect(0, box.top + box.height, cw, ch - (box.top + box.height));
    ctx.fillRect(0, box.top, box.left, box.height);
    ctx.fillRect(box.left + box.width, box.top, cw - (box.left + box.width), box.height);

    ctx.strokeStyle = 'rgba(100, 180, 255, 0.9)';
    ctx.lineWidth = 2;
    ctx.strokeRect(box.left, box.top, box.width, box.height);
    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = 'rgba(255,255,255,0.25)';
    const thirdW = box.width / 3;
    const thirdH = box.height / 3;
    for (let i = 1; i <= 2; i++) {
      ctx.beginPath();
      ctx.moveTo(box.left + i * thirdW, box.top);
      ctx.lineTo(box.left + i * thirdW, box.top + box.height);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(box.left, box.top + i * thirdH);
      ctx.lineTo(box.left + box.width, box.top + i * thirdH);
      ctx.stroke();
    }
  }

  function getCroppedImageSourceRect() {
    const imgW = sourceImage.naturalWidth;
    const imgH = sourceImage.naturalHeight;
    const box = getCropBox();
    const s = cropState.scale;
    const ox = cropState.offsetX;
    const oy = cropState.offsetY;
    let x0 = (box.left - ox) / s;
    let y0 = (box.top - oy) / s;
    let w = box.width / s;
    let h = box.height / s;
    x0 = Math.max(0, Math.min(imgW - 1, x0));
    y0 = Math.max(0, Math.min(imgH - 1, y0));
    const x1 = Math.min(imgW, x0 + w);
    const y1 = Math.min(imgH, y0 + h);
    x0 = Math.max(0, x1 - w);
    y0 = Math.max(0, y1 - h);
    return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  }

  function getCroppedImageBlob(done) {
    const rect = getCroppedImageSourceRect();
    if (rect.w < 1 || rect.h < 1) {
      done(null);
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(rect.w);
    canvas.height = Math.round(rect.h);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(
      sourceImage,
      rect.x, rect.y, rect.w, rect.h,
      0, 0, canvas.width, canvas.height
    );
    canvas.toBlob(function (blob) {
      done(blob || null);
    }, 'image/png', 0.95);
  }

  function initCropEditor() {
    const rect = cropContainer.getBoundingClientRect();
    cropCanvas.width = Math.round(rect.width);
    cropCanvas.height = Math.round(rect.height);
    cropCanvas.style.width = rect.width + 'px';
    cropCanvas.style.height = rect.height + 'px';
    cropState.aspect = FORMAT_A4_RATIO;
    cropState.scale = 1;
    cropState.offsetX = 0;
    cropState.offsetY = 0;
    formatA4Btn.classList.add('active');
    formatA5Btn.classList.remove('active');
    fitImageToCrop();

    cropCanvas.onmousedown = function (e) {
      if (e.button !== 0) return;
      e.preventDefault();
      cropState.panStart = { x: e.clientX, y: e.clientY, ox: cropState.offsetX, oy: cropState.offsetY };
    };
    window.onmousemove = function (e) {
      if (!cropState.panStart) return;
      cropState.offsetX = cropState.panStart.ox + (e.clientX - cropState.panStart.x);
      cropState.offsetY = cropState.panStart.oy + (e.clientY - cropState.panStart.y);
      drawCropView();
    };
    window.onmouseup = function () {
      cropState.panStart = null;
    };

    document.getElementById('cropToolZoomIn').onclick = function () {
      const box = getCropBox();
      const cx = box.left + box.width / 2;
      const cy = box.top + box.height / 2;
      const imgX = (cx - cropState.offsetX) / cropState.scale;
      const imgY = (cy - cropState.offsetY) / cropState.scale;
      cropState.scale *= 1.25;
      cropState.offsetX = cx - imgX * cropState.scale;
      cropState.offsetY = cy - imgY * cropState.scale;
      drawCropView();
    };
    document.getElementById('cropToolZoomOut').onclick = function () {
      const box = getCropBox();
      const cx = box.left + box.width / 2;
      const cy = box.top + box.height / 2;
      const imgX = (cx - cropState.offsetX) / cropState.scale;
      const imgY = (cy - cropState.offsetY) / cropState.scale;
      cropState.scale = Math.max(getMinScale(), cropState.scale / 1.25);
      cropState.offsetX = cx - imgX * cropState.scale;
      cropState.offsetY = cy - imgY * cropState.scale;
      drawCropView();
    };
    document.getElementById('cropToolFit').onclick = fitImageToCrop;

    formatA4Btn.onclick = function () {
      cropState.aspect = FORMAT_A4_RATIO;
      formatA4Btn.classList.add('active');
      formatA5Btn.classList.remove('active');
      fitImageToCrop();
    };
    formatA5Btn.onclick = function () {
      cropState.aspect = FORMAT_A5_RATIO;
      formatA5Btn.classList.add('active');
      formatA4Btn.classList.remove('active');
      fitImageToCrop();
    };

    cropCanvas.addEventListener('wheel', function (e) {
      e.preventDefault();
      const box = getCropBox();
      const cx = box.left + box.width / 2;
      const cy = box.top + box.height / 2;
      const imgX = (cx - cropState.offsetX) / cropState.scale;
      const imgY = (cy - cropState.offsetY) / cropState.scale;
      if (e.deltaY < 0) {
        cropState.scale *= 1.15;
      } else {
        cropState.scale /= 1.15;
      }
      cropState.scale = Math.max(getMinScale(), Math.min(20, cropState.scale));
      cropState.offsetX = cx - imgX * cropState.scale;
      cropState.offsetY = cy - imgY * cropState.scale;
      drawCropView();
    }, { passive: false });
  }

  function getScaledDimensions(img) {
    let w = img.width;
    let h = img.height;
    if (w > MAX_SIZE || h > MAX_SIZE) {
      if (w > h) {
        h = Math.round((h * MAX_SIZE) / w);
        w = MAX_SIZE;
      } else {
        w = Math.round((w * MAX_SIZE) / h);
        h = MAX_SIZE;
      }
    }
    return { w, h };
  }

  function getImageData(img) {
    const { w, h } = getScaledDimensions(img);
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, w, h);
    return { data: ctx.getImageData(0, 0, w, h), width: w, height: h };
  }

  function quantizeColors(data, width, height, K) {
    const pixels = [];
    const step = Math.max(1, Math.floor((width * height) / 8000));
    for (let i = 0; i < data.length; i += 4 * step) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const a = data[i + 3];
      if (a < 128) continue;
      pixels.push([r, g, b]);
    }
    if (pixels.length === 0) return { centers: [[0, 0, 0]], indexAt: () => 0 };

    const centers = [];
    for (let k = 0; k < K && k < pixels.length; k++) {
      centers.push(pixels[Math.floor((k * pixels.length) / K)].slice());
    }

    for (let iter = 0; iter < 12; iter++) {
      const sums = centers.map(() => [0, 0, 0]);
      const counts = new Array(centers.length).fill(0);
      for (const p of pixels) {
        let best = 0;
        let bestD = 1e9;
        for (let c = 0; c < centers.length; c++) {
          const d = (p[0] - centers[c][0]) ** 2 + (p[1] - centers[c][1]) ** 2 + (p[2] - centers[c][2]) ** 2;
          if (d < bestD) {
            bestD = d;
            best = c;
          }
        }
        sums[best][0] += p[0];
        sums[best][1] += p[1];
        sums[best][2] += p[2];
        counts[best]++;
      }
      for (let c = 0; c < centers.length; c++) {
        if (counts[c] > 0) {
          centers[c][0] = Math.round(sums[c][0] / counts[c]);
          centers[c][1] = Math.round(sums[c][1] / counts[c]);
          centers[c][2] = Math.round(sums[c][2] / counts[c]);
        }
      }
    }

    return {
      centers,
      indexAt: function (r, g, b) {
        let best = 0;
        let bestD = 1e9;
        for (let c = 0; c < centers.length; c++) {
          const d = (r - centers[c][0]) ** 2 + (g - centers[c][1]) ** 2 + (b - centers[c][2]) ** 2;
          if (d < bestD) {
            bestD = d;
            best = c;
          }
        }
        return best;
      }
    };
  }

  function buildColorIndexMap(imd, width, height, quant) {
    const map = new Uint8Array(width * height);
    const d = imd.data;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        if (d[i + 3] < 128) {
          map[y * width + x] = 255;
          continue;
        }
        map[y * width + x] = quant.indexAt(d[i], d[i + 1], d[i + 2]);
      }
    }
    return map;
  }

  function findConnectedComponents(colorIndex, width, height) {
    const compId = new Int32Array(width * height);
    compId.fill(-1);
    let nextId = 0;
    const stack = [];
    const dx = [0, 1, 0, -1];
    const dy = [-1, 0, 1, 0];

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (compId[idx] >= 0 || colorIndex[idx] === 255) continue;
        const c = colorIndex[idx];
        compId[idx] = nextId;
        stack.length = 0;
        stack.push(x, y);
        while (stack.length) {
          const cx = stack.pop();
          const cy = stack.pop();
          for (let d = 0; d < 4; d++) {
            const nx = cx + dx[d];
            const ny = cy + dy[d];
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            const ni = ny * width + nx;
            if (compId[ni] >= 0 || colorIndex[ni] !== c) continue;
            compId[ni] = nextId;
            stack.push(nx, ny);
          }
        }
        nextId++;
      }
    }
    return { compId, numComponents: nextId };
  }

  function computeCentroids(compId, colorIndex, width, height, numComponents) {
    const sumX = new Float64Array(numComponents);
    const sumY = new Float64Array(numComponents);
    const count = new Int32Array(numComponents);
    const colorOfComp = new Int32Array(numComponents);

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        const cid = compId[idx];
        if (cid < 0) continue;
        sumX[cid] += x;
        sumY[cid] += y;
        count[cid]++;
        colorOfComp[cid] = colorIndex[idx];
      }
    }

    const centroids = [];
    for (let c = 0; c < numComponents; c++) {
      if (count[c] > 0) {
        centroids.push({
          x: Math.round(sumX[c] / count[c]),
          y: Math.round(sumY[c] / count[c]),
          colorIndex: colorOfComp[c],
          size: count[c]
        });
      }
    }
    return centroids;
  }

  function isBoundary(colorIndex, x, y, width, height) {
    const c = colorIndex[y * width + x];
    if (c === 255) return true;
    const dx = [0, 1, 0, -1];
    const dy = [-1, 0, 1, 0];
    for (let d = 0; d < 4; d++) {
      const nx = x + dx[d];
      const ny = y + dy[d];
      if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
        if (colorIndex[ny * width + nx] !== c) return true;
      }
    }
    return false;
  }

  function showResultFromServer(svgString, legend, steps) {
    currentSvgString = svgString;
    var blob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    svgPreview.data = url;
    svgPreview.style.display = '';
    outputCanvas.style.display = 'none';
    downloadSvgBtn.style.display = '';
    legendEl.innerHTML = '';
    for (var i = 0; i < legend.length; i++) {
      var item = legend[i];
      var r = item.rgb[0], g = item.rgb[1], b = item.rgb[2];
      var hex = '#' + [r,g,b].map(function(x){ return Math.max(0, Math.min(255, x)).toString(16).padStart(2, '0'); }).join('');
      var div = document.createElement('div');
      div.className = 'legend-item';
      div.innerHTML = '<span class="legend-swatch" style="background:' + hex + '"></span><span>' + item.label + '</span>';
      legendEl.appendChild(div);
    }
    if (processStages && processStagesTabs && processStageImage) {
      if (steps && steps.length > 0) {
        processStages.hidden = false;
        processStagesTabs.innerHTML = '';
        steps.forEach(function (s, idx) {
          var btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'process-stage-tab' + (idx === 0 ? ' active' : '');
          btn.textContent = s.name;
          btn.setAttribute('data-index', String(idx));
          btn.addEventListener('click', function () {
            processStagesTabs.querySelectorAll('.process-stage-tab').forEach(function (t) { t.classList.remove('active'); });
            btn.classList.add('active');
            processStageImage.src = s.image;
            processStageImage.alt = s.name;
          });
          processStagesTabs.appendChild(btn);
        });
        processStageImage.src = steps[0].image;
        processStageImage.alt = steps[0].name;
      } else {
        processStages.hidden = true;
      }
    }
    resultSection.hidden = false;
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    processBtn.disabled = false;
    setStatus('Готово.');
  }

  function getImageBlob(img, done) {
    var canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth || img.width;
    canvas.height = img.naturalHeight || img.height;
    var ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0);
    canvas.toBlob(function (blob) {
      if (blob) done(blob); else done(null);
    }, 'image/png', 0.95);
  }

  function processImage() {
    if (!sourceImage) {
      setStatus('Сначала загрузите изображение.', false, true);
      return;
    }
    processBtn.disabled = true;
    setStatus('Подготовка изображения…', true, false);
    showProgressSteps();
    var currentStep = 1;
    setProgressStepActive(1);

    function doRequest(blob) {
      if (!blob) {
        processBtn.disabled = false;
        setProgressStepsDone();
        setStatus('Не удалось подготовить изображение. Попробуйте другое фото.', false, true);
        return;
      }
      var formData = new FormData();
      formData.append('image', blob, 'image.png');
      var validateEl = document.getElementById('validateCheckbox');
      if (validateEl && validateEl.checked) formData.append('validate', 'true');
      setStatus('Обработка на сервере… Подождите.', true, false);
      progressIntervalId = setInterval(function () {
        currentStep = Math.min(6, currentStep + 1);
        setProgressStepActive(currentStep);
      }, 2500);

      var timedOut = false;
      var timeoutId = setTimeout(function () {
        if (timedOut) return;
        timedOut = true;
        timeoutId = null;
        setProgressStepsDone();
        setStatus('Сервер не ответил вовремя. Запускаем обработку в браузере…', true, false);
        var img = new Image();
        var blobUrl = URL.createObjectURL(blob);
        img.onload = function () {
          URL.revokeObjectURL(blobUrl);
          try {
            fallbackProcessImage(img);
            setStatus('Готово (локальная обработка).');
          } catch (e) {
            setStatus('Ошибка: ' + (e.message || String(e)), false, true);
            processBtn.disabled = false;
          }
        };
        img.onerror = function () {
          URL.revokeObjectURL(blobUrl);
          setStatus('Не удалось подготовить кадр для обработки.', false, true);
          processBtn.disabled = false;
        };
        img.src = blobUrl;
      }, REQUEST_TIMEOUT_MS);

      fetch('/api/process', { method: 'POST', body: formData })
        .then(function (r) {
          if (timedOut) return;
          if (timeoutId) { clearTimeout(timeoutId); timeoutId = null; }
          if (!r.ok) {
            return r.json()
              .then(function (d) { throw (d.error || r.statusText); })
              .catch(function () { throw 'Сервер вернул ошибку ' + r.status; });
          }
          return r.json();
        })
        .then(function (data) {
          if (timedOut) return;
          setProgressStepsDone();
          showResultFromServer(data.svg, data.legend, data.steps);
        })
        .catch(function (err) {
          if (timedOut) return;
          setProgressStepsDone();
          if (timeoutId) { clearTimeout(timeoutId); timeoutId = null; }
          var msg = typeof err === 'string' ? err : 'Сервер недоступен';
          setStatus(msg + ' Обработка в браузере…', true, false);
          var img = new Image();
          var blobUrl = URL.createObjectURL(blob);
          img.onload = function () {
            URL.revokeObjectURL(blobUrl);
            try {
              fallbackProcessImage(img);
              setStatus('Готово (локальная обработка).');
            } catch (e) {
              setStatus('Ошибка: ' + (e.message || String(e)), false, true);
              processBtn.disabled = false;
            }
          };
          img.onerror = function () {
            URL.revokeObjectURL(blobUrl);
            setStatus('Не удалось подготовить кадр.', false, true);
            processBtn.disabled = false;
          };
          img.src = blobUrl;
        });
    }

    getCroppedImageBlob(doRequest);
  }

  function fallbackProcessImage(img) {
    var source = img || sourceImage;
    if (!source) return;
    setStatus('Обработка в браузере…', true, false);
    currentSvgString = null;
    svgPreview.style.display = 'none';
    svgPreview.data = '';
    outputCanvas.style.display = '';
    downloadSvgBtn.style.display = 'none';
    const { data: imd, width: w, height: h } = getImageData(source);
    width = w;
    height = h;
    imageData = imd;

    var K = 14;
    const quant = quantizeColors(imd.data, w, h, K);
    const colorIndex = buildColorIndexMap(imd, w, h, quant);
    const { compId, numComponents } = findConnectedComponents(colorIndex, w, h);
    const centroids = computeCentroids(compId, colorIndex, w, h, numComponents);

    const outW = w;
    const outH = h;

    outputCanvas.width = outW;
    outputCanvas.height = outH;
    const ctx = outputCanvas.getContext('2d');

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, outW, outH);

    const boundaryColor = '#333333';
    const textColor = '#555555';
    ctx.strokeStyle = boundaryColor;
    ctx.lineWidth = 1;
    ctx.fillStyle = textColor;

    const imageDataOut = ctx.getImageData(0, 0, outW, outH);
    const out = imageDataOut.data;
    for (let y = 0; y < outH; y++) {
      for (let x = 0; x < outW; x++) {
        if (isBoundary(colorIndex, x, y, outW, outH)) {
          const i = (y * outW + x) * 4;
          out[i] = 51;
          out[i + 1] = 51;
          out[i + 2] = 51;
          out[i + 3] = 255;
        }
      }
    }
    ctx.putImageData(imageDataOut, 0, 0);

    const fontSize = Math.max(10, Math.min(14, Math.floor(outW / 50)));
    ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    const minRegionSize = Math.max(20, Math.floor((outW * outH) / 15000));
    for (const c of centroids) {
      if (c.size < minRegionSize) continue;
      const label = LABELS[c.colorIndex];
      ctx.fillStyle = textColor;
      ctx.fillText(label, c.x, c.y);
    }

    legendEl.innerHTML = '';
    for (let k = 0; k < quant.centers.length; k++) {
      const [r, g, b] = quant.centers[k];
      const hex = '#' + [r, g, b].map((x) => x.toString(16).padStart(2, '0')).join('');
      const item = document.createElement('div');
      item.className = 'legend-item';
      item.innerHTML = `<span class="legend-swatch" style="background:${hex}"></span><span>${LABELS[k]}</span>`;
      legendEl.appendChild(item);
    }

    resultSection.hidden = false;
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    processBtn.disabled = false;
    setStatus('Готово.');
  }
})();
