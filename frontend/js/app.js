// Light3D Studio frontend controller

import { StudioViewer } from './viewer.js';

const $ = (id) => document.getElementById(id);

const state = {
  hardware: null,
  engines: [],
  models: [],
  samples: [],
  history: [],
  selectedFile: null,
  selectedSample: null,
  originalDataUrl: null,
  cutoutDataUrl: null,
  previewTab: 'original',
  engineId: 'sculpt',
  presetId: 'low_mem',
  activeJobId: null,
  activeAsset: null,
  pollTimer: null,
  modelPollTimer: null,
  preprocessTimer: null,
};

const viewer = new StudioViewer($('viewerCanvas'));

function showToast(msg, ms = 2600) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add('hidden'), ms);
}

function fmtBytes(bytes) {
  if (!bytes) return '0 MB';
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(1)} MB`;
}

function fmtNum(n) {
  return Number(n || 0).toLocaleString();
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      detail = data.detail || detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json();
}

/* ── Hardware & Telemetry ─────────────────────────────────────────── */
async function loadHardware() {
  try {
    const [hw, settings] = await Promise.all([
      apiJson('/api/hardware'),
      apiJson('/api/settings').catch(() => ({})),
    ]);
    state.hardware = hw;
    state.providerOverride = settings?.provider_override || null;
    updateTelemetryUI(hw.live, hw);
    // Apply hardware-recommended preset on initial boot
    if (hw.recommended_preset && hw.presets?.[hw.recommended_preset]) {
      applyPreset(hw.recommended_preset, false);
    }
  } catch (err) {
    console.warn('Hardware check failed:', err);
  }
}

function updateTelemetryUI(live, hw = state.hardware) {
  if (live) {
    $('ramTelemetry').textContent = `RAM ${live.ram_used_gb.toFixed(1)} / ${live.ram_total_gb.toFixed(1)} GB`;
    const dot = $('hwStatusDot');
    dot.classList.toggle('warn', live.ram_percent > 85);
  }
  if (hw) {
    const active = state.providerOverride || hw.recommended_provider || 'CPUExecutionProvider';
    const pShort = active
      .replace('ExecutionProvider', '')
      .replace('Dml', 'DirectML');
    $('providerTelemetry').textContent = pShort;
  }
}

function renderHardwareModal() {
  const hw = state.hardware;
  if (!hw) return;
  const gpuLabel = hw.primary_gpu?.name || 'CPU Only';
  const vram = hw.primary_gpu?.vram_mb ? `${(hw.primary_gpu.vram_mb / 1024).toFixed(1)} GB` : 'Shared / N/A';
  const curOverride = state.providerOverride || '';
  const hasDml = (hw.available_providers || []).includes('DmlExecutionProvider');
  $('hardwareBody').innerHTML = `
    <div class="hw-grid">
      <div class="hw-kv"><div class="hw-k">Operating System</div><div class="hw-v">${hw.os_name} ${hw.os_version}</div></div>
      <div class="hw-kv"><div class="hw-k">Processor</div><div class="hw-v">${hw.cpu_name}</div></div>
      <div class="hw-kv"><div class="hw-k">GPU</div><div class="hw-v">${gpuLabel}</div></div>
      <div class="hw-kv"><div class="hw-k">VRAM / RAM</div><div class="hw-v mono">${vram} · ${hw.ram_total_gb} GB RAM</div></div>
      <div class="hw-kv"><div class="hw-k">Active Provider</div><div class="hw-v mono">${curOverride || hw.recommended_provider}</div></div>
      <div class="hw-kv"><div class="hw-k">Recommended Profile</div><div class="hw-v">${hw.presets[hw.recommended_preset]?.label || hw.recommended_preset}</div></div>
    </div>
    <div class="field-row" style="margin-top:4px;">
      <label for="providerOverrideSelect">Execution Provider</label>
      <select id="providerOverrideSelect" class="control-select">
        <option value="" ${curOverride === '' ? 'selected' : ''}>Auto (DirectML → CPU fallback)</option>
        ${hasDml ? `<option value="DmlExecutionProvider" ${curOverride === 'DmlExecutionProvider' ? 'selected' : ''}>DirectML (AMD/Intel GPU)</option>` : ''}
        <option value="CPUExecutionProvider" ${curOverride === 'CPUExecutionProvider' ? 'selected' : ''}>CPU Only (Most Stable)</option>
      </select>
    </div>
    <ul class="hw-notes">
      ${(hw.notes || []).map((n) => `<li>${n}</li>`).join('')}
      <li>If DirectML hits a Windows GPU reset (<code>0x887A0007</code>), Light3D now automatically falls back to CPU.</li>
      <li>Available ONNX providers: <span class="mono">${(hw.available_providers || []).join(', ')}</span></li>
      <li>Optional external Lux3D GGUF CLI: <span class="mono">${hw.has_lux3d_cli ? 'Detected' : 'Not installed'}</span></li>
    </ul>
  `;
  $('providerOverrideSelect')?.addEventListener('change', async (e) => {
    const val = e.target.value || null;
    try {
      await apiJson('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider_override: val }),
      });
      state.providerOverride = val;
      updateTelemetryUI(null, hw);
      showToast(val ? `Provider pinned to ${val}` : 'Provider set to Auto (with CPU fallback)');
    } catch (err) {
      showToast(`Failed to save provider: ${err.message}`);
    }
  });
}

/* ── Engines & Presets ────────────────────────────────────────────── */
async function loadEngines() {
  const data = await apiJson('/api/engines');
  state.engines = data.engines || [];
  renderEngines();
}

function renderEngines() {
  const wrap = $('engineList');
  wrap.innerHTML = '';
  for (const eng of state.engines) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `engine-card${state.engineId === eng.id ? ' active' : ''}${eng.available ? '' : ' unavailable'}`;
    btn.innerHTML = `
      <div class="engine-card-top">
        <span class="engine-name">${eng.name}</span>
        <span class="engine-state${eng.available ? '' : ' missing'}">${eng.available ? 'READY' : 'SETUP'}</span>
      </div>
      <div class="engine-meta">
        <span>${eng.tagline}</span>
        <span class="mono">${eng.vram_hint}</span>
      </div>
    `;
    btn.addEventListener('click', () => selectEngine(eng.id));
    wrap.appendChild(btn);
  }
  syncContextualControls();
}

function selectEngine(engineId) {
  state.engineId = engineId;
  const eng = state.engines.find((e) => e.id === engineId);
  if (eng) {
    $('activeEngineLabel').textContent = eng.name;
    if (!eng.available) {
      showToast(`${eng.name}: ${eng.status_message}`);
    }
  }
  renderEngines();
}

function syncContextualControls() {
  const isTripo = state.engineId === 'triposr_onnx' || state.engineId === 'triposr_gguf';
  $('sculptControls').classList.toggle('hidden', isTripo);
  $('triposrControls').classList.toggle('hidden', !isTripo);
  const preset = state.hardware?.presets?.[state.presetId];
  if (preset) {
    const resVal = isTripo ? preset.mc_resolution : preset.sculpt_resolution;
    $('gridResSlider').value = resVal;
    $('gridResVal').textContent = resVal;
  }
}

function applyPreset(presetId, toast = true) {
  const preset = state.hardware?.presets?.[presetId];
  if (!preset) return;
  state.presetId = presetId;
  document.querySelectorAll('#presetGroup button').forEach((b) => {
    b.classList.toggle('active', b.dataset.preset === presetId);
  });
  const isTripo = state.engineId === 'triposr_onnx' || state.engineId === 'triposr_gguf';
  const res = isTripo ? preset.mc_resolution : preset.sculpt_resolution;
  $('gridResSlider').value = res;
  $('gridResVal').textContent = res;
  $('targetTrisSlider').value = preset.target_triangles;
  $('targetTrisVal').textContent = fmtNum(preset.target_triangles);
  $('texSizeSelect').value = String(preset.texture_size);
  syncPolyChips(preset.target_triangles);
  if (toast) showToast(`Profile switched to ${preset.label}`);
}

function syncPolyChips(val) {
  document.querySelectorAll('#polyChips button').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.tris) === Number(val));
  });
}

/* ── Input Image & Preprocessing Preview ──────────────────────────── */
async function loadSamples() {
  const data = await apiJson('/api/samples');
  state.samples = data.samples || [];
  const strip = $('sampleStrip');
  strip.innerHTML = '';
  for (const s of state.samples) {
    const tile = document.createElement('button');
    tile.type = 'button';
    tile.className = 'sample-tile';
    tile.dataset.sample = s.name;
    tile.innerHTML = `<img src="${s.url}" alt="${s.label}" /><span>${s.label}</span>`;
    tile.addEventListener('click', () => selectSample(s));
    strip.appendChild(tile);
  }
}

function selectSample(sample) {
  state.selectedFile = null;
  state.selectedSample = sample.name;
  state.originalDataUrl = sample.url;
  state.cutoutDataUrl = null;
  $('assetNameInput').value = sample.label;
  document.querySelectorAll('.sample-tile').forEach((el) => {
    el.classList.toggle('active', el.dataset.sample === sample.name);
  });
  updatePreviewDisplay();
  schedulePreprocessPreview();
}

function selectFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    showToast('Please select a PNG, JPG, or WebP image.');
    return;
  }
  state.selectedFile = file;
  state.selectedSample = null;
  state.cutoutDataUrl = null;
  const stem = file.name.replace(/\.[^/.]+$/, '').replace(/[_-]+/g, ' ').trim();
  if (stem) $('assetNameInput').value = stem.slice(0, 48);
  document.querySelectorAll('.sample-tile').forEach((el) => el.classList.remove('active'));

  const reader = new FileReader();
  reader.onload = () => {
    state.originalDataUrl = reader.result;
    updatePreviewDisplay();
    schedulePreprocessPreview();
  };
  reader.readAsDataURL(file);
}

function updatePreviewDisplay() {
  const url = state.previewTab === 'cutout' && state.cutoutDataUrl
    ? state.cutoutDataUrl
    : state.originalDataUrl;
  const has = Boolean(url);
  $('dropEmpty').classList.toggle('hidden', has);
  $('previewImg').classList.toggle('hidden', !has);
  $('clearImgBtn').classList.toggle('hidden', !has);
  $('dropzone').classList.toggle('has-image', has);
  if (has) $('previewImg').src = url;
}

function schedulePreprocessPreview() {
  if (!state.selectedFile && !state.selectedSample) return;
  clearTimeout(state.preprocessTimer);
  state.preprocessTimer = setTimeout(async () => {
    try {
      const fd = new FormData();
      if (state.selectedFile) fd.append('file', state.selectedFile);
      else if (state.selectedSample) fd.append('sample_name', state.selectedSample);
      fd.append('bg_mode', $('bgModeSelect').value);
      fd.append('foreground_fill', String(Number($('fgFillSlider').value) / 100));
      const res = await apiJson('/api/preprocess', { method: 'POST', body: fd });
      state.cutoutDataUrl = res.preview_data_url;
      if (state.previewTab === 'cutout') updatePreviewDisplay();
    } catch (err) {
      console.warn('Preprocess preview failed:', err);
    }
  }, 220);
}

/* ── Generation Pipeline ──────────────────────────────────────────── */
function setError(msg) {
  const el = $('errorBanner');
  el.textContent = msg || '';
  el.classList.toggle('hidden', !msg);
}

async function startGeneration() {
  setError('');
  if (!state.selectedFile && !state.selectedSample) {
    setError('Select an image or click a built-in sample first.');
    return;
  }
  const eng = state.engines.find((e) => e.id === state.engineId);
  if (eng && !eng.available) {
    setError(`${eng.name} requires local weights. Click "Manage models" to set it up.`);
    return;
  }

  const fd = new FormData();
  if (state.selectedFile) fd.append('file', state.selectedFile);
  else fd.append('sample_name', state.selectedSample);
  fd.append('asset_name', $('assetNameInput').value.trim() || 'Untitled Asset');
  fd.append('engine_id', state.engineId);
  fd.append('preset_id', state.presetId);
  fd.append('bg_mode', $('bgModeSelect').value);
  fd.append('foreground_fill', String(Number($('fgFillSlider').value) / 100));
  fd.append('grid_resolution', $('gridResSlider').value);
  fd.append('depth_strength', $('depthStrengthSlider').value);
  fd.append('relief_mode', $('reliefModeSelect').value);
  fd.append('detail_strength', $('detailStrengthSlider').value);
  fd.append('mc_threshold', $('mcThresholdSlider').value);
  fd.append('seed', $('seedInput').value);
  fd.append('remove_floaters', String($('removeFloatersChk').checked));
  fd.append('smooth_iterations', $('smoothSlider').value);
  fd.append('target_triangles', $('targetTrisSlider').value);
  fd.append('auto_ground', String($('autoGroundChk').checked));
  fd.append('bake_texture', String($('bakeTexChk').checked));
  fd.append('texture_size', $('texSizeSelect').value);

  $('generateBtn').disabled = true;
  $('generateBtnLabel').textContent = 'Generating…';
  $('progressBox').classList.remove('hidden');
  $('progressFill').style.width = '5%';
  $('progressPct').textContent = '5%';
  $('progressMessage').textContent = 'Starting local pipeline…';

  try {
    const job = await apiJson('/api/generate', { method: 'POST', body: fd });
    state.activeJobId = job.job_id;
    pollJob(job.job_id);
  } catch (err) {
    setError(err.message);
    resetGenerateUI();
  }
}

function resetGenerateUI() {
  clearTimeout(state.pollTimer);
  state.activeJobId = null;
  $('generateBtn').disabled = false;
  $('generateBtnLabel').textContent = 'Generate 3D Model';
}

function pollJob(jobId) {
  state.pollTimer = setTimeout(async () => {
    try {
      const job = await apiJson(`/api/jobs/${jobId}`);
      $('progressFill').style.width = `${Math.max(4, job.progress)}%`;
      $('progressPct').textContent = `${Math.round(job.progress)}%`;
      $('progressMessage').textContent = job.message || job.stage;
      $('progressTiming').textContent = `${job.elapsed_sec.toFixed(1)}s · Peak ${job.peak_rss_mb.toFixed(0)} MB`;

      if (job.status === 'running' || job.status === 'queued') {
        pollJob(jobId);
        return;
      }

      resetGenerateUI();
      if (job.status === 'completed' && job.report) {
        showToast(`Generated ${job.report.name} (${fmtNum(job.report.triangles)} tris)`);
        await loadHistory();
        await selectAsset(job.report);
        setTimeout(() => $('progressBox').classList.add('hidden'), 1800);
      } else if (job.status === 'cancelled') {
        $('progressBox').classList.add('hidden');
        showToast('Generation cancelled');
      } else {
        $('progressBox').classList.add('hidden');
        setError(job.error || 'Generation failed.');
      }
    } catch (err) {
      resetGenerateUI();
      setError(err.message);
    }
  }, 220);
}

/* ── Active Asset, Viewport Stats & History ───────────────────────── */
async function loadHistory() {
  const data = await apiJson('/api/history');
  state.history = data.items || [];
  $('historyCount').textContent = String(state.history.length);
  const list = $('historyList');
  list.innerHTML = '';

  if (state.history.length === 0) {
    list.innerHTML = '<div class="muted-note">No local models yet.</div>';
    return;
  }

  for (const item of state.history) {
    const row = document.createElement('div');
    row.className = `history-item${state.activeAsset?.asset_id === item.asset_id ? ' active' : ''}`;
    row.innerHTML = `
      <img src="${item.thumb_url}" alt="${item.name || item.asset_id}" loading="lazy" />
      <div class="history-info">
        <div class="history-name">${item.name || item.asset_id}</div>
        <div class="history-meta">${fmtNum(item.triangles)} tris · ${item.engine_id}</div>
      </div>
      <button type="button" class="history-del" title="Delete asset">✕</button>
    `;
    row.addEventListener('click', (e) => {
      if (e.target.closest('.history-del')) return;
      selectAsset(item);
    });
    row.querySelector('.history-del').addEventListener('click', async (e) => {
      e.stopPropagation();
      await apiJson(`/api/history/${item.asset_id}`, { method: 'DELETE' });
      if (state.activeAsset?.asset_id === item.asset_id) {
        state.activeAsset = null;
        viewer.clearModel();
        $('emptyOverlay').classList.remove('hidden');
        $('statsStrip').classList.add('hidden');
        $('noAssetExport').classList.remove('hidden');
        $('exportActions').classList.add('hidden');
      }
      await loadHistory();
      showToast('Asset deleted');
    });
    list.appendChild(row);
  }
}

async function selectAsset(report) {
  state.activeAsset = report;
  const glbUrl = report.glb_url || `/api/assets/${report.asset_id}/model.glb`;
  try {
    await viewer.loadGLB(glbUrl);
    $('emptyOverlay').classList.add('hidden');
    $('statsStrip').classList.remove('hidden');
    $('statTris').textContent = fmtNum(report.triangles);
    $('statVerts').textContent = fmtNum(report.vertices);
    const dims = (report.dimensions_m || [0, 0, 0]).map((v) => v.toFixed(2)).join('×');
    $('statDims').textContent = `${dims}m`;
    $('statWatertight').textContent = report.watertight ? 'Watertight' : 'Open';
    $('statGlbSize').textContent = `${report.glb_size_kb} KB`;
    $('statTime').textContent = report.total_sec ? `${report.total_sec}s` : '—';

    $('noAssetExport').classList.add('hidden');
    $('exportActions').classList.remove('hidden');
    $('exportAssetName').textContent = report.name || report.asset_id;
    $('exportAssetSub').textContent = `${fmtNum(report.triangles)} tris · ${report.has_texture ? `${report.texture_size}px UV` : 'Vertex Color'}`;

    document.querySelectorAll('.history-item').forEach((el, idx) => {
      el.classList.toggle('active', state.history[idx]?.asset_id === report.asset_id);
    });
  } catch (err) {
    showToast(`Failed to load 3D mesh: ${err.message}`);
  }
}

function downloadExport(kind) {
  if (!state.activeAsset) return;
  const id = state.activeAsset.asset_id;
  const map = {
    glb: 'model.glb',
    obj_zip: 'bundle_obj.zip',
    ply: 'model.ply',
    stl: 'model.stl',
  };
  const fname = map[kind];
  if (!fname) return;
  const a = document.createElement('a');
  a.href = `/api/assets/${id}/${fname}?download=true`;
  a.download = `${id}_${fname}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

/* ── Models Manager Modal ─────────────────────────────────────────── */
async function loadModels() {
  const data = await apiJson('/api/models');
  state.models = data.models || [];
  renderModelsList();
  const activeDl = state.models.some((m) => m.download?.status === 'downloading');
  clearTimeout(state.modelPollTimer);
  if (activeDl && !$('modelsModal').classList.contains('hidden')) {
    state.modelPollTimer = setTimeout(async () => {
      await loadModels();
      await loadEngines();
    }, 600);
  }
}

function renderModelsList() {
  const wrap = $('modelsList');
  wrap.innerHTML = '';
  for (const m of state.models) {
    const dl = m.download || {};
    const isDl = dl.status === 'downloading';
    const row = document.createElement('div');
    row.className = 'model-row';

    let actionHtml = '';
    if (m.external_only) {
      actionHtml = m.installed
        ? '<span class="badge-ok">DETECTED</span>'
        : '<span class="model-badges">Manual setup</span>';
    } else if (m.installed) {
      const isLegacyTripo = m.id === 'triposr_onnx' && !m.has_q8;
      const optBtn = isLegacyTripo && !m.has_fp16
        ? `<button type="button" class="mini-btn" data-opt-fp16="1">Convert FP16</button>`
        : '';
      const badgeLabel = m.has_q8 ? 'INT8 Q8 READY' : (m.has_fp16 ? 'FP16 READY' : (isLegacyTripo ? 'LEGACY 3.35GB' : 'INSTALLED'));
      actionHtml = `
        <span class="badge-ok">${badgeLabel}</span>
        ${optBtn}
        <button type="button" class="mini-btn" data-del="${m.id}">Delete</button>
      `;
    } else if (isDl) {
      actionHtml = `<button type="button" class="mini-btn" data-cancel="${m.id}">Cancel</button>`;
    } else {
      actionHtml = `<button type="button" class="mini-btn" data-dl="${m.id}">Download</button>`;
    }

    const dlBar = isDl
      ? `<div class="progress-box" style="margin:6px 0 0;">
           <div class="progress-meta"><span>${dl.current_file || 'Downloading…'}</span><span class="mono">${dl.progress || 0}% · ${dl.speed_mb_s || 0} MB/s</span></div>
           <div class="progress-track"><div class="progress-fill" style="width:${dl.progress || 0}%"></div></div>
         </div>`
      : '';

    row.innerHTML = `
      <div class="model-row-head">
        <div>
          <div class="model-title">${m.name}</div>
          <div class="model-badges">
            <span>${m.size_label}</span><span>·</span><span>${m.license}</span><span>·</span><span>VRAM ${m.vram_hint}</span><span>·</span><span>RAM ${m.ram_hint}</span>
          </div>
        </div>
        <div class="model-actions">${actionHtml}</div>
      </div>
      <p class="model-desc">${m.description}</p>
      ${m.install_guide ? `<div class="model-guide">${m.install_guide}</div>` : ''}
      ${dl.error ? `<div class="error-banner" style="margin-top:6px;">${dl.error}</div>` : ''}
      ${dlBar}
    `;

    row.querySelector('[data-dl]')?.addEventListener('click', async () => {
      try {
        await apiJson(`/api/models/${m.id}/download`, { method: 'POST' });
        await loadModels();
      } catch (err) {
        showToast(err.message);
      }
    });
    row.querySelector('[data-cancel]')?.addEventListener('click', async () => {
      await apiJson(`/api/models/${m.id}/cancel`, { method: 'POST' });
      await loadModels();
    });
    row.querySelector('[data-del]')?.addEventListener('click', async () => {
      await apiJson(`/api/models/${m.id}`, { method: 'DELETE' });
      await loadModels();
      await loadEngines();
      showToast(`Removed ${m.name}`);
    });
    row.querySelector('[data-opt-fp16]')?.addEventListener('click', async (e) => {
      e.target.disabled = true;
      e.target.textContent = 'Converting…';
      try {
        await apiJson('/api/models/triposr_onnx/optimize-fp16', { method: 'POST' });
        showToast('TripoSR converted to FP16 (~50% lower VRAM)');
        await loadModels();
        await loadEngines();
      } catch (err) {
        showToast(err.message);
        e.target.disabled = false;
        e.target.textContent = 'Convert FP16';
      }
    });
    wrap.appendChild(row);
  }
}

/* ── Event Wiring ─────────────────────────────────────────────────── */
function bindEvents() {
  // Dropzone
  const dz = $('dropzone');
  dz.addEventListener('click', (e) => {
    if (e.target.id === 'clearImgBtn') return;
    $('fileInput').click();
  });
  $('fileInput').addEventListener('change', (e) => {
    if (e.target.files?.[0]) selectFile(e.target.files[0]);
  });
  $('clearImgBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    $('fileInput').click();
  });
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    if (e.dataTransfer.files?.[0]) selectFile(e.dataTransfer.files[0]);
  });

  // Preview Source vs Cutout
  document.querySelectorAll('#previewToggle button').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.previewTab = btn.dataset.preview;
      document.querySelectorAll('#previewToggle button').forEach((b) => b.classList.toggle('active', b === btn));
      updatePreviewDisplay();
      if (state.previewTab === 'cutout' && !state.cutoutDataUrl) schedulePreprocessPreview();
    });
  });

  $('bgModeSelect').addEventListener('change', schedulePreprocessPreview);
  $('fgFillSlider').addEventListener('input', (e) => {
    $('fgFillVal').textContent = `${e.target.value}%`;
    schedulePreprocessPreview();
  });

  // Sliders
  $('depthStrengthSlider').addEventListener('input', (e) => { $('depthStrengthVal').textContent = Number(e.target.value).toFixed(2); });
  $('detailStrengthSlider').addEventListener('input', (e) => { $('detailStrengthVal').textContent = Number(e.target.value).toFixed(2); });
  $('mcThresholdSlider').addEventListener('input', (e) => { $('mcThresholdVal').textContent = Number(e.target.value).toFixed(1); });
  $('gridResSlider').addEventListener('input', (e) => { $('gridResVal').textContent = e.target.value; });
  $('smoothSlider').addEventListener('input', (e) => { $('smoothVal').textContent = e.target.value; });
  $('targetTrisSlider').addEventListener('input', (e) => {
    $('targetTrisVal').textContent = fmtNum(e.target.value);
    syncPolyChips(e.target.value);
  });

  document.querySelectorAll('#polyChips button').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('targetTrisSlider').value = btn.dataset.tris;
      $('targetTrisVal').textContent = fmtNum(btn.dataset.tris);
      syncPolyChips(btn.dataset.tris);
    });
  });

  document.querySelectorAll('#presetGroup button').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });

  $('randSeedBtn').addEventListener('click', () => {
    $('seedInput').value = Math.floor(Math.random() * 99999);
  });

  // Generate / Cancel
  $('generateBtn').addEventListener('click', startGeneration);
  $('cancelJobBtn').addEventListener('click', async () => {
    if (state.activeJobId) await apiJson(`/api/jobs/${state.activeJobId}/cancel`, { method: 'POST' });
  });

  // Viewport controls
  document.querySelectorAll('#shadingModeGroup button').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#shadingModeGroup button').forEach((b) => b.classList.toggle('active', b === btn));
      viewer.setShadingMode(btn.dataset.mode);
    });
  });
  $('wireOverlayBtn').addEventListener('click', (e) => {
    const active = e.currentTarget.classList.toggle('active');
    viewer.setWireOverlay(active);
  });
  $('turntableBtn').addEventListener('click', (e) => {
    const active = e.currentTarget.classList.toggle('active');
    viewer.setTurntable(active);
  });
  $('backdropSelect').addEventListener('change', (e) => viewer.setBackdrop(e.target.value));
  document.querySelectorAll('.camera-bar button').forEach((btn) => {
    btn.addEventListener('click', () => viewer.setCameraPreset(btn.dataset.cam));
  });

  // Right drawer toggle
  $('toggleRightPanelBtn').addEventListener('click', (e) => {
    const collapsed = $('rightDrawer').classList.toggle('collapsed');
    e.currentTarget.classList.toggle('active', !collapsed);
    setTimeout(() => viewer.resize(), 200);
  });

  // Export buttons
  document.querySelectorAll('.export-btn').forEach((btn) => {
    btn.addEventListener('click', () => downloadExport(btn.dataset.export));
  });
  $('openFolderBtn').addEventListener('click', async () => {
    if (!state.activeAsset) return;
    const res = await apiJson(`/api/assets/${state.activeAsset.asset_id}/open-folder`, { method: 'POST' });
    showToast(res.opened ? 'Opened asset folder' : res.path);
  });
  $('copyReportBtn').addEventListener('click', async () => {
    if (!state.activeAsset) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(state.activeAsset, null, 2));
      showToast('Copied topology report JSON');
    } catch {
      showToast('Clipboard unavailable');
    }
  });

  // Modals
  const openModels = async () => {
    $('modelsModal').classList.remove('hidden');
    await loadModels();
  };
  $('modelsBtn').addEventListener('click', openModels);
  $('openModelsInline').addEventListener('click', openModels);
  $('closeModelsModal').addEventListener('click', () => {
    $('modelsModal').classList.add('hidden');
    clearTimeout(state.modelPollTimer);
  });
  $('modelsModal').addEventListener('click', (e) => {
    if (e.target === $('modelsModal')) $('closeModelsModal').click();
  });

  $('hardwareBtn').addEventListener('click', () => {
    renderHardwareModal();
    $('hardwareModal').classList.remove('hidden');
  });
  $('closeHwModal').addEventListener('click', () => $('hardwareModal').classList.add('hidden'));
  $('hardwareModal').addEventListener('click', (e) => {
    if (e.target === $('hardwareModal')) $('hardwareModal').classList.add('hidden');
  });
}

/* ── Boot ─────────────────────────────────────────────────────────── */
async function init() {
  bindEvents();
  await Promise.all([loadHardware(), loadEngines(), loadSamples(), loadHistory()]);
  if (state.history.length > 0) {
    await selectAsset(state.history[0]);
  }
  setInterval(async () => {
    try {
      const live = await apiJson('/api/live-stats');
      updateTelemetryUI(live);
    } catch { /* ignore */ }
  }, 4500);
}

init();
