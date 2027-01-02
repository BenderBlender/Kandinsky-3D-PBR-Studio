import { DualModelViewer, CLAY_PRESETS, STUDIO_LOOKS } from '/static/viewer.js?v=4.7';

const FALLBACK_POSTPROCESS_PRESETS = {
  original: {
    label: '★ Original — исходная структура (макс. мелких деталей, по умолчанию)',
    mode: 'kandinsky_qem',
    taubin_iters: 0,
    remesh_resolution: 384,
    description: 'Прямое упрощение любого .glb (~0.2 с GPU, без .pt латентов). Сохраняет оригинальную структуру и максимум мелких деталей (в 2.6× точнее на острых кромках; оставляет больше узких треугольников).',
  },
  cumesh_taubin0: {
    label: 'CuMesh (Taubin=0) — аккуратный меш под UV (−64% швов, чуть сглаживает)',
    mode: 'repair',
    taubin_iters: 0,
    remesh_resolution: 384,
    description: 'Ремонт дыр + удаление обломков + аккуратная сетка CuMesh (в 13.5× меньше иголок, в 2.8× меньше UV-швов, 0 вырожд. граней), но из-за lambda_skinny=5e-3 чуть сглаживает самые мелкие детали.',
  },
  cumesh_taubin1: {
    label: 'CuMesh (Taubin=1) — аккуратный меш + 1 шаг мягкого выравнивания',
    mode: 'repair',
    taubin_iters: 1,
    remesh_resolution: 384,
    description: 'Ремонт дыр + аккуратная сетка CuMesh + 1 шаг Taubin: деликатно выравнивает мелкий шум и даёт чистую топологию под запекание (err к 1.5M: 0.000071 на 240k).',
  },
  cumesh_taubin2: {
    label: 'CuMesh (Taubin=2) — гладкий меш (полировка для стилизации)',
    mode: 'repair',
    taubin_iters: 2,
    remesh_resolution: 384,
    description: 'Ремонт дыр + 2 шага сглаживания Taubin + QEM: убирает мелкую зернистость и ступеньки вокселей, делая поверхность гладкой.',
  },
  cumesh_remesh_dc: {
    label: 'CuMesh Dual Contouring 384³ — перестройка битых сеток (особые случаи)',
    mode: 'remesh_dc',
    taubin_iters: 0,
    remesh_resolution: 384,
    description: 'Перестраивает сетку с нуля по узкополосному объёму 384³ для лечения тяжёлых самопересечений и рваной геометрии (сглаживает микрорельеф).',
  },
};

const FALLBACK_UNBAKE_PRESETS = {
  keep_original_sharp: {
    label: '★ Original — исходная сетка + 4K Normal (без Unbake, по умолчанию)',
    enabled: false,
    description: 'Ничего не сглаживает: 100% оригинальные острые фаски + микрорельеф на 4K карте нормалей (а для честных 1.5M полигонов без сглаживания используйте Метод 2).',
  },
  unbake_gn_crisp_1lvl: {
    label: 'CuMesh Unbake GN (1 ур., нормали 1.35× · меньше сглаживания)',
    enabled: true,
    solver: 'gn',
    max_levels: 1,
    normal_scale: 1.35,
    displacement_weight: 12.0,
    description: 'Умеренное подразделение крупных граней (1 уровень) с усиленным акцентом рельефа 1.35× (~0.3 с GPU).',
  },
  unbake_gn_smooth: {
    label: 'CuMesh Unbake GN (2 ур. PN · аккуратнее грани, чуть сглаживает)',
    enabled: true,
    solver: 'gn',
    max_levels: 2,
    normal_scale: 1.0,
    displacement_weight: 12.0,
    description: 'Кубическое PN-подразделение + Gauss-Newton (~0.5 с GPU): делает угловатую сетку плавной, но слегка сглаживает острые фаски на уже детальных 125k моделях.',
  },
  unbake_pcg_coarse: {
    label: 'CuMesh Unbake PCG (для грубых болванок 10k–40k без High-Poly)',
    enabled: true,
    solver: 'pcg',
    max_levels: 2,
    normal_scale: 1.15,
    displacement_weight: 8.0,
    description: 'Сильное физическое выдавливание рельефа из 4K Normal Map (~4 с GPU) — полезно только для внешних низкополигональных сеток 10k–40k.',
  },
};

const $ = (id) => document.getElementById(id);

const GEO_QUICK_TILES = [
  { key: 'draft_fast', name: '⚡ Черновик', tag: '50k', sub: '~25с · проверка формы' },
  { key: 'balanced', name: '⚖ Баланс', tag: '150k', sub: '~60с · на каждый день' },
  { key: 'for_texture_100k', name: '🎨 Под PBR', tag: '100k ★', sub: '~90с · готов для текстуры' },
  { key: 'hard_surface_armor', name: '🛡 Броня / Тех', tag: '800k', sub: '~115с · острые фаски' },
  { key: 'hero_sculpt_face', name: '🗿 Скульпт', tag: '1.0M', sub: '~125с · персонажи и лица' },
  { key: 'ultra_print', name: '🖨 Ультра', tag: '1.5M', sub: '~160с · максимум + аудит' },
];

const TEX_QUICK_TILES = [
  { key: 'tex_supertex_4k', name: '👑 SuperTex 4K', tag: '4× AI ★', sub: '~210с · 4× AI + 4K Hybrid' },
  { key: 'tex_ultra_4k', name: '💎 Ультра 4K', tag: '4K', sub: '~200с · базовый 4096 UV' },
  { key: 'tex_hero_2k', name: '✦ Hero 2K', tag: '35 ш.', sub: '~125с · чистые стыки' },
  { key: 'tex_balanced_2k', name: '⚖ Стандарт 2K', tag: '2K', sub: '~90с · баланс качества' },
  { key: 'tex_metal_armor', name: '⚙ Металл', tag: 'Armor', sub: '~110с · броня и оружие' },
  { key: 'tex_organic_face', name: '🧬 Органика', tag: 'Skin', sub: '~110с · лица и существа' },
];

const ULTRATEX_QUICK_TILES = [
  { key: 'ultratex_fast_1k', name: '⚡ Fast 1024', tag: '1K', sub: '~60с · 1 проход → 4K' },
  { key: 'ultratex_hero_4k', name: '👑 Hero 1536', tag: '+45° ★', sub: '~145с · 2 прохода + 4K' },
  { key: 'ultratex_max_2k', name: '🔥 Max 2048', tag: '2K×10', sub: '~230с · максимум 4K' },
  { key: 'ultratex_ultra_8k', name: '🌌 Ultra 8K', tag: '8K UV', sub: '~380с · 2× AI + 8K атлас' },
];

const STAGE_META = {
  create: { eyebrow: 'ШАГ 1 · ГЕНЕРАЦИЯ ФОРМЫ', title: 'Image → 3D Модель', cta: 'btnRunGeo' },
  refine: { eyebrow: 'ШАГ 2 · РЕТОПОЛОГИЯ ИЗ ЛАТЕНТОВ', title: 'Ретопо & Плотность сетки', cta: 'btnRunRefine' },
  texture: { eyebrow: 'ШАГ 3 · KANDINSKY SUPERTEX 4K', title: 'PBR Текстурирование', cta: 'btnRunTex' },
  ultratex: { eyebrow: 'ШАГ 3B · АВТОНОМНЫЙ FLUX.2 9B', title: 'UltraTex FLUX.2 + 4K Hybrid', cta: 'btnRunUltraTex' },
  export: { eyebrow: 'ШАГ 4 · ФАЙЛЫ И КАРТЫ', title: 'Экспорт 3D & PBR Карт', cta: null },
  batch: { eyebrow: 'БЕНЧМАРК ПРЕСЕТОВ', title: 'Тест-матрица качества', cta: 'btnRunBatch' },
};

const VIEW_NAMES = ['Front', 'Right', 'Back', 'Left', 'Top', 'Bottom'];

const state = {
  bootstrap: null,
  capabilities: null,
  presetsCatalog: null,
  workspace: 'studio', // 'studio' | 'library' | 'system' | 'audit'
  stage: 'create', // 'create' | 'refine' | 'texture' | 'export' | 'batch'
  uiMode: 'simple', // 'simple' | 'pro'
  refineMode: 'redecode',
  refineRawFmc: false,
  geoImagePath: '',
  geoImageUrl: '',
  texImagePath: '',
  texImageUrl: '',
  texMeshPath: '',
  texSourceJobId: '',
  texCustomMeshUploaded: false,
  texCustomImgUploaded: false,
  lastFullTexPreset: 'tex_supertex_4k',
  utPreset: 'ultratex_hero_4k',
  utSides: 1,
  utFrontPath: '',
  utFrontUrl: '',
  utSidePaths: ['', '', ''], // [right, back, left]
  utMeshPath: '',
  utSourceJobId: '',
  utCustomMeshUploaded: false,
  utCustomImgUploaded: false,
  busyStartedAt: 0,
  busyBaseStageText: '',
  busyProgressPct: 0,
  busyTimerHandle: null,
  lightboxItems: [],
  lightboxIndex: 0,
  lastSyncedModelKey: '',
  activeLookKey: 'tripo_pbr',
  activeCamPreset: '3/4',
  activeBlobUrl: '',
  meshLoadSeq: 0,
  secondaryLoadSeq: 0,
  bufferedJobEvents: [],
  chainedNextAction: null, // used for 1-click Auto-100k Retopo -> PBR Texture chain!
  currentJob: null,
  currentModel: null,
  activeSlot: 'detail',
  activeViewMode: 'pbr',
  jobs: [],
  models: [],
  testInputs: [],
  projects: [],
  railMode: 'models', // 'models' | 'runs' | 'inputs'
  railProject: '__all__',
  railSearch: '',
  railFavOnly: false,
  libProject: '__all__',
  libViewMode: 'models',
  libRefreshSeq: 0,
  compareB: null,
  viewer: null,
  splitEnabled: false,
  drawerExpanded: false,
  meshSlots: { coarse: null, detail: null, redecode: null, textured: null, pbr_normal: null, pbr_highpoly: null },
  inspectorModel: null,
  inspectorJobId: null,
  lastViewerStats: null,
};
window.__k3d = { state };

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function pluralRu(n, one, two, five) {
  const abs = Math.abs(Number(n) || 0) % 100;
  const n1 = abs % 10;
  if (abs > 10 && abs < 20) return `${n} ${five}`;
  if (n1 > 1 && n1 < 5) return `${n} ${two}`;
  if (n1 === 1) return `${n} ${one}`;
  return `${n} ${five}`;
}

function fmtFaces(faces) {
  if (!faces) return '—';
  if (faces >= 995000) return `${(faces / 1000000).toFixed(1)}M`;
  return `${Math.round(faces / 1000)}k`;
}

function shortSampleLabel(title, slug) {
  const t = String(title || slug || '');
  if (slug === 'big_ben_soldier' || /big\s*ben/i.test(t)) return 'Big Ben';
  if (slug === 'motoruota_1931' || /motoruota|моноцикл/i.test(t)) return 'Моноцикл 1931';
  if (slug === 'space_orc_armored' || /доспех|armor/i.test(t)) return 'Орк в броне';
  if (slug === 'space_orc_head' || /лицо|head/i.test(t)) return 'Лицо Орка';
  return t.slice(0, 18);
}

function toast(msg, kind = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $('toastWrap').appendChild(el);
  setTimeout(() => el.remove(), 4300);
}

function appendLog(boxId, text, cls = '') {
  const box = $(boxId);
  if (box) {
    const line = document.createElement('div');
    if (cls) line.className = cls;
    line.textContent = text;
    box.appendChild(line);
    if (box.childElementCount > 450) box.removeChild(box.firstChild);
    box.scrollTop = box.scrollHeight;
  }
  const live = $('drawerLiveLine');
  if (live && text) live.textContent = text;
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
  if (!res.ok) throw new Error(data.detail || data.error || text || `HTTP ${res.status}`);
  return data;
}

// ==================== WORKSPACE, STAGE & SIMPLE/PRO NAVIGATION ====================
function switchWorkspace(ws) {
  state.workspace = ws;
  document.querySelectorAll('#mainNav .nav-tab').forEach(b => b.classList.toggle('active', b.dataset.workspace === ws));
  $('studioWorkspace').classList.toggle('hidden', ws !== 'studio');
  $('pane-library').classList.toggle('hidden', ws !== 'library');
  $('pane-system').classList.toggle('hidden', ws !== 'system');
  $('pane-audit').classList.toggle('hidden', ws !== 'audit');
  if (ws === 'studio') {
    requestAnimationFrame(() => state.viewer?.resize());
  } else if (ws === 'library') {
    refreshLibrary();
  } else if (ws === 'audit') {
    loadAgentInfo();
  }
}

function switchStage(stage) {
  state.stage = stage;
  if (state.workspace !== 'studio') switchWorkspace('studio');

  document.querySelectorAll('.stage-rail [data-stage]').forEach(b => b.classList.toggle('active', b.dataset.stage === stage));
  $('railBtnBatch').classList.toggle('active', stage === 'batch');

  ['create', 'refine', 'texture', 'ultratex', 'export', 'batch'].forEach(s => {
    $(`stage-${s}`)?.classList.toggle('hidden', s !== stage);
  });

  const meta = STAGE_META[stage] || STAGE_META.create;
  $('stageEyebrow').textContent = meta.eyebrow;
  $('stagePanelTitle').textContent = meta.title;

  ['btnRunGeo', 'btnRunRefine', 'btnRunTex', 'btnRunUltraTex', 'btnRunBatch'].forEach(id => {
    $(id)?.classList.toggle('hidden', id !== meta.cta);
  });
  $('leftFooter').classList.toggle('hidden', stage === 'export');

  syncContextualStagesWithActiveModel();
}

function setUiMode(mode) {
  state.uiMode = mode === 'pro' ? 'pro' : 'simple';
  document.body.classList.toggle('uimode-simple', state.uiMode === 'simple');
  document.body.classList.toggle('uimode-pro', state.uiMode === 'pro');
  document.querySelectorAll('#uiModeToggle [data-uimode]').forEach(b => {
    b.classList.toggle('active', b.dataset.uimode === state.uiMode);
  });
  $('railBtnProToggle').classList.toggle('active', state.uiMode === 'pro');
  $('railProLbl').textContent = state.uiMode === 'pro' ? 'Pro ✓' : 'Pro';
}

function setDrawerExpanded(expanded, tabKey = null) {
  state.drawerExpanded = Boolean(expanded);
  $('bottomDrawer').classList.toggle('collapsed', !state.drawerExpanded);
  $('btnToggleDrawer').textContent = state.drawerExpanded ? '▾ Свернуть' : '▴ Инспектор';
  if (tabKey) {
    document.querySelectorAll('#drawerTabs .drawer-tab').forEach(b => b.classList.toggle('active', b.dataset.dtab === tabKey));
    ['previews', 'params', 'logs', 'repro'].forEach(k => $(`dtab-${k}`)?.classList.toggle('hidden', k !== tabKey));
  }
  requestAnimationFrame(() => state.viewer?.resize());
}

// ==================== INIT ====================
async function init() {
  state.viewer = new DualModelViewer($('viewerPrimary'), $('viewerSecondary'));
  buildSixViewInputs('texViewWeights', 'vw', [1, 1, 1, 1, 1, 1], 0.1, 0, 5);
  buildSixViewInputs('texOwnerFactors', 'of', [1, 1, 1, 1, 0.5, 0.5], 0.1, 0, 5);
  buildSixViewInputs('texCosThresholds', 'ct', [55, 55, 55, 55, 95, 95], 1, 0, 179);

  const boot = await api('/api/bootstrap');
  state.bootstrap = boot;
  state.testInputs = boot.test_inputs || [];
  state.projects = boot.projects || [];
  $('libRootPath').textContent = boot.library_root || '';

  const kandiTexPresets = Object.fromEntries(
    Object.entries(boot.presets_tex || {}).filter(([, v]) => (v.params?.tex_engine || 'kandinsky') !== 'ultratex')
  );
  fillSelect($('geoPreset'), boot.presets_geo);
  fillSelect($('texPreset'), kandiTexPresets);
  fillFilterPresetSelect(boot.presets_geo, boot.presets_tex);
  buildBatchPresetChecks(boot.presets_geo);

  // Default everyday preset = for_texture_100k & SuperTex 4K + UltraTex Hero 4K
  if (boot.presets_geo.for_texture_100k) $('geoPreset').value = 'for_texture_100k';
  if (kandiTexPresets.tex_supertex_4k) $('texPreset').value = 'tex_supertex_4k';
  else if (kandiTexPresets.tex_balanced_2k) $('texPreset').value = 'tex_balanced_2k';

  renderQuickPresetTiles();
  selectGeoPreset($('geoPreset').value, false);
  selectTexPreset($('texPreset').value, false);
  selectUltraTexPreset(state.utPreset, false);

  populateBlenders(boot.blenders, boot.settings.blender_path);
  applySettingsUI(boot.settings);
  renderDrives(boot.drives);
  renderModelsStatus(boot.models);
  updateHfBadge(boot.hf_token_present);
  $('k3dJsonBox').textContent = JSON.stringify(boot.kandinsky3d_json || {}, null, 2);
  renderAuditTable(boot.hidden_audit, '', '');
  renderGeoTestStrip();
  renderLibTestInputs();
  renderProjectsList();

  for (const ev of (boot.recent_logs || [])) handleEvent(ev);
  bindUI();
  connectSSE();
  await Promise.all([refreshJobs(), refreshModelsData(), loadAgentInfo()]);
  renderRightAssetRail();

  // Auto-collapse right rail on compact viewports (<=1180px) so it never overlaps 3D stage by default
  if (window.innerWidth <= 1180) {
    $('studioWorkspace')?.classList.add('right-collapsed');
    $('btnToggleRightRail')?.classList.remove('active-pill');
  }

  // Auto-open newest unified model on 3D stage!
  if (!state.currentJob && state.models.length) {
    await openUnifiedModel(state.models[0]);
  } else {
    syncContextualStagesWithActiveModel();
  }
}

// ==================== PRESET TILES & SELECTS ====================
function getPostprocessPresets() {
  return state.bootstrap?.presets_postprocess || FALLBACK_POSTPROCESS_PRESETS;
}

function getUnbakePresets() {
  return state.bootstrap?.presets_unbake || FALLBACK_UNBAKE_PRESETS;
}

function applyPostprocessPreset(presetKey) {
  const presets = getPostprocessPresets();
  const cfg = presets[presetKey];
  if (!cfg) return;
  if ($('cumeshPostMode') && cfg.mode) $('cumeshPostMode').value = cfg.mode;
  if ($('cumeshTaubinIters') && cfg.taubin_iters !== undefined) $('cumeshTaubinIters').value = cfg.taubin_iters;
  if ($('cumeshDcRes') && cfg.remesh_resolution !== undefined) $('cumeshDcRes').value = String(cfg.remesh_resolution);
  if ($('cumeshPostPresetHint')) $('cumeshPostPresetHint').textContent = cfg.description || '';
  const modeVal = $('cumeshPostMode')?.value || cfg.mode;
  $('cumeshTaubinWrap')?.classList.toggle('hidden', modeVal !== 'repair');
  $('cumeshDcWrap')?.classList.toggle('hidden', modeVal !== 'remesh_dc');
}

function syncUnbakePresetUI(selectId, hintId, btnId) {
  const sel = $(selectId);
  const presets = getUnbakePresets();
  const key = sel?.value || 'keep_original_sharp';
  const cfg = presets[key] || presets.keep_original_sharp;
  const hint = $(hintId);
  if (hint && cfg) hint.textContent = cfg.description || '';
  const btn = $(btnId);
  if (btn) {
    const enabled = Boolean(cfg?.enabled);
    btn.classList.toggle('hidden', !enabled);
    if (enabled) {
      btn.textContent = key === 'unbake_pcg_coarse'
        ? '🗿 Запустить Unbake PCG (~4с GPU)'
        : '🗿 Запустить Unbake GN (~0.5с GPU)';
    }
  }
}

function fillSelect(sel, map) {
  sel.innerHTML = '';
  for (const [k, v] of Object.entries(map || {})) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = v.label || k;
    opt.title = v.description || '';
    sel.appendChild(opt);
  }
}

function fillFilterPresetSelect(geoMap, texMap) {
  const sel = $('libFilterPreset');
  sel.innerHTML = '<option value="">Все пресеты</option>';
  for (const [k, v] of Object.entries({ ...(geoMap || {}), ...(texMap || {}) })) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = v.label || k;
    sel.appendChild(opt);
  }
}

function renderQuickPresetTiles() {
  const gWrap = $('geoQuickPresets');
  gWrap.innerHTML = GEO_QUICK_TILES.map(t => `
    <button type="button" class="preset-tile" data-geotile="${escHtml(t.key)}">
      <div class="pt-top"><span class="pt-name">${escHtml(t.name)}</span><span class="pt-tag">${escHtml(t.tag)}</span></div>
      <div class="pt-sub">${escHtml(t.sub)}</div>
    </button>`).join('');
  gWrap.querySelectorAll('[data-geotile]').forEach(b => {
    b.addEventListener('click', () => selectGeoPreset(b.dataset.geotile, true));
  });

  const tWrap = $('texQuickPresets');
  tWrap.innerHTML = TEX_QUICK_TILES.map(t => `
    <button type="button" class="preset-tile" data-textile="${escHtml(t.key)}">
      <div class="pt-top"><span class="pt-name">${escHtml(t.name)}</span><span class="pt-tag">${escHtml(t.tag)}</span></div>
      <div class="pt-sub">${escHtml(t.sub)}</div>
    </button>`).join('');
  tWrap.querySelectorAll('[data-textile]').forEach(b => {
    b.addEventListener('click', () => selectTexPreset(b.dataset.textile, true));
  });

  const utWrap = $('utQuickPresets');
  if (utWrap) {
    utWrap.innerHTML = ULTRATEX_QUICK_TILES.map(t => `
      <button type="button" class="preset-tile" data-uttile="${escHtml(t.key)}">
        <div class="pt-top"><span class="pt-name">${escHtml(t.name)}</span><span class="pt-tag">${escHtml(t.tag)}</span></div>
        <div class="pt-sub">${escHtml(t.sub)}</div>
      </button>`).join('');
    utWrap.querySelectorAll('[data-uttile]').forEach(b => {
      b.addEventListener('click', () => selectUltraTexPreset(b.dataset.uttile, true));
    });
  }
}

function selectUltraTexPreset(key, showToast = false) {
  const preset = state.bootstrap?.presets_tex?.[key];
  if (!preset) return;
  state.utPreset = key;
  document.querySelectorAll('[data-uttile]').forEach(b => b.classList.toggle('active', b.dataset.uttile === key));
  const p = { ...(state.bootstrap?.defaults_tex || {}), ...(preset.params || {}) };
  const setUt = (id, val) => {
    const el = $(id);
    if (!el || val === undefined) return;
    if (el.type === 'checkbox') el.checked = Boolean(val);
    else el.value = val;
  };
  setUt('ut_ultratex_resolution', p.ultratex_resolution);
  setUt('ut_uv_resolution', p.uv_resolution);
  setUt('ut_ultratex_upscale_2x', p.ultratex_upscale_2x);
  setUt('ut_num_inference_steps', p.num_inference_steps);
  setUt('ut_mr_inference_steps', p.mr_inference_steps);
  setUt('ut_second_pass_45', p.ultratex_second_pass_45);
  setUt('ut_second_pass_denoise', p.ultratex_second_pass_denoise);
  setUt('ut_second_pass_elevation', p.ultratex_second_pass_elevation);
  setUt('ut_hybrid_4k', p.ultratex_hybrid_4k);
  setUt('ut_bottom_cure', p.bottom_cure);
  setUt('ut_source_color_match', p.source_color_match);
  setUt('ut_source_color_strength', p.source_color_strength);
  setUt('ut_pbr_mr', p.ultratex_pbr_mr);
  setUt('ut_bake_normal_from_highpoly', p.bake_normal_from_highpoly);
  setUt('ut_export_highpoly_pbr', p.export_highpoly_pbr);
  setUt('ut_lora_strength', p.ultratex_lora_strength);
  setUt('ut_image_cfg', p.ultratex_image_cfg);
  setUt('ut_white_rim_px', p.white_rim_px);
  setUt('ut_hybrid_first_wins', p.hybrid_first_wins);
  setUt('ut_hybrid_group_sharpness', p.hybrid_group_sharpness);
  setUt('ut_ultratex_front_own', p.ultratex_front_own);
  setUt('ut_uv_method', p.uv_method);

  const est = preset.est_time || preset.estimated_time_rtx4090 || '';
  const vram = preset.est_vram || (preset.peak_vram_gb ? `~${preset.peak_vram_gb} GB` : '');
  if ($('utEstBadge')) $('utEstBadge').textContent = [est, vram].filter(Boolean).join(' · ');
  if ($('utPresetCard')) $('utPresetCard').textContent = preset.description || preset.label || '';
  syncUltraTexCtaLabel();
  if (showToast) toast(`Пресет UltraTex: ${preset.label}`);
}

function syncUltraTexCtaLabel() {
  const btn = $('btnRunUltraTex');
  if (!btn) return;
  const uv = Number($('ut_uv_resolution')?.value || 4096);
  const k = uv >= 8192 ? '8K' : (uv >= 4096 ? '4K' : '2K');
  btn.textContent = `⚡ Запечь UltraTex FLUX.2 ${k}`;
}

function readUltraTexParams() {
  const d = state.bootstrap?.defaults_tex || {};
  const presetP = state.bootstrap?.presets_tex?.[state.utPreset]?.params || {};
  const base = { ...d, ...presetP, tex_engine: 'ultratex', mode: 'full' };
  const num = (id, fb) => ($(id) ? Number($(id).value) : fb);
  const chk = (id, fb) => ($(id) ? Boolean($(id).checked) : fb);
  return {
    ...base,
    tex_engine: 'ultratex',
    mode: 'full',
    remove_background: chk('ut_remove_background', false),
    ultratex_resolution: num('ut_ultratex_resolution', 1536),
    uv_resolution: num('ut_uv_resolution', 4096),
    ultratex_upscale_2x: chk('ut_ultratex_upscale_2x', false),
    seed: num('ut_seed', 42),
    num_inference_steps: num('ut_num_inference_steps', 22),
    mr_inference_steps: num('ut_mr_inference_steps', 16),
    ultratex_second_pass_45: chk('ut_second_pass_45', true),
    ultratex_second_pass_denoise: num('ut_second_pass_denoise', 0.60),
    ultratex_second_pass_elevation: num('ut_second_pass_elevation', 15.0),
    ultratex_hybrid_4k: chk('ut_hybrid_4k', true),
    bottom_cure: chk('ut_bottom_cure', true),
    source_color_match: chk('ut_source_color_match', false),
    source_color_strength: num('ut_source_color_strength', 0.90),
    ultratex_pbr_mr: chk('ut_pbr_mr', true),
    bake_normal_from_highpoly: chk('ut_bake_normal_from_highpoly', true),
    bake_ao_cavity: true,
    export_highpoly_pbr: chk('ut_export_highpoly_pbr', false),
    ultratex_lora_strength: num('ut_lora_strength', 1.0),
    ultratex_image_cfg: num('ut_image_cfg', 1.0),
    white_rim_px: num('ut_white_rim_px', 12.0),
    hybrid_first_wins: num('ut_hybrid_first_wins', 2.0),
    hybrid_group_sharpness: num('ut_hybrid_group_sharpness', 7.0),
    ultratex_front_own: num('ut_ultratex_front_own', 0.22),
    uv_method: $('ut_uv_method')?.value || 'auto',
  };
}

function selectGeoPreset(key, showToast = false) {
  const preset = state.bootstrap?.presets_geo?.[key];
  if (!preset) return;
  $('geoPreset').value = key;
  document.querySelectorAll('[data-geotile]').forEach(b => b.classList.toggle('active', b.dataset.geotile === key));
  applyGeoParams({ ...state.bootstrap.defaults_geo, ...preset.params });
  const est = preset.est_time || preset.estimated_time_rtx4090 || '';
  const vram = preset.est_vram || (preset.peak_vram_gb ? `~${preset.peak_vram_gb} GB` : '');
  $('geoEstBadge').textContent = [est, vram].filter(Boolean).join(' · ');
  $('geoPresetCard').textContent = preset.description || preset.label || '';
  if (showToast) toast(`Пресет геометрии: ${preset.label}`);
}

function selectTexPreset(key, showToast = false) {
  const preset = state.bootstrap?.presets_tex?.[key];
  if (!preset) return;
  $('texPreset').value = key;
  if (!['tex_rediffuse', 'tex_rebake_def'].includes(key)) {
    state.lastFullTexPreset = key;
  }
  document.querySelectorAll('[data-textile]').forEach(b => b.classList.toggle('active', b.dataset.textile === key));
  const curMode = $('tex_mode').value;
  const merged = { ...state.bootstrap.defaults_tex, ...preset.params };
  // Keep user's selected mode if clicking a style tile while in full/rediffuse
  if (!['tex_rediffuse', 'tex_rebake_def'].includes(key) && curMode === 'full') {
    merged.mode = 'full';
  }
  applyTexParams(merged);
  syncTexModeButtons($('tex_mode').value);
  const est = preset.est_time || preset.estimated_time_rtx4090 || '';
  const vram = preset.est_vram || (preset.peak_vram_gb ? `~${preset.peak_vram_gb} GB` : '');
  $('texEstBadge').textContent = [est, vram].filter(Boolean).join(' · ');
  $('texPresetCard').textContent = preset.description || preset.label || '';
  if (showToast) toast(`Пресет PBR: ${preset.label}`);
}

function syncTexModeButtons(mode) {
  document.querySelectorAll('#texModeSeg [data-texmode]').forEach(b => {
    b.classList.toggle('active', b.dataset.texmode === mode);
  });
}

function buildBatchPresetChecks(geoMap) {
  const defaultOn = new Set(['draft_fast', 'balanced', 'for_texture_100k', 'hard_surface_armor']);
  $('batchPresetChecks').innerHTML = Object.entries(geoMap || {}).map(([k, v]) =>
    `<label title="${escHtml(v.description || '')}"><input type="checkbox" class="batch-preset-cb" value="${escHtml(k)}" ${defaultOn.has(k) ? 'checked' : ''} /> <span>${escHtml(v.tier || 'Geo')}: ${escHtml(v.target_faces || k)}</span></label>`
  ).join('');
}

function buildSixViewInputs(containerId, prefix, defaults, step, min, max) {
  const wrap = $(containerId);
  wrap.innerHTML = '';
  VIEW_NAMES.forEach((name, idx) => {
    const div = document.createElement('div');
    div.className = 'field';
    div.innerHTML = `<div class="field-label" style="font-size:10px">${name}</div>
      <input type="number" id="${prefix}_${idx}" value="${defaults[idx]}" step="${step}" min="${min}" max="${max}" />`;
    wrap.appendChild(div);
  });
}

function populateBlenders(list, current) {
  const sel = $('set_blender_path');
  sel.innerHTML = '<option value="">Автопоиск (.local/blender → PATH)</option>';
  for (const b of list || []) {
    const opt = document.createElement('option');
    opt.value = b.path;
    opt.textContent = `${b.label} — ${b.path}`;
    sel.appendChild(opt);
  }
  sel.value = current || '';
}

function renderGeoTestStrip() {
  const wrap = $('geoTestStrip');
  if (!state.testInputs.length) { wrap.innerHTML = '<span class="hint">—</span>'; return; }
  wrap.innerHTML = state.testInputs.map(t => {
    const h = t.hero;
    if (!h) return '';
    return `<button type="button" class="sample-chip" data-pick-test="${escHtml(t.slug)}" title="${escHtml(t.title || t.slug)}">
      <img src="${escHtml(h.url)}" alt="${escHtml(t.slug)}" />
      <span>${escHtml(shortSampleLabel(t.title, t.slug))}</span>
    </button>`;
  }).join('');
  wrap.querySelectorAll('[data-pick-test]').forEach(el => {
    el.addEventListener('click', () => loadTestInputIntoGeo(el.dataset.pickTest));
  });
}

function loadTestInputIntoGeo(slug) {
  const t = state.testInputs.find(x => x.slug === slug);
  if (!t || !t.hero) return;
  state.geoImagePath = t.hero.path;
  state.geoImageUrl = t.hero.url;
  showDropPreview('geoImgPreview', 'geoDropHint', 'geoImgMeta', t.hero.url, t.hero.name, 0);
  $('btnClearGeoImg').classList.remove('hidden');
  $('geo_project').value = t.project || t.slug;
  $('geo_title').value = shortSampleLabel(t.title, t.slug);
  $('geo_remove_background').checked = !t.hero.name.toLowerCase().includes('rgba');
  if (t.recommended_presets?.length) {
    const best = t.recommended_presets[t.recommended_presets.length - 1];
    if (state.bootstrap?.presets_geo?.[best]) selectGeoPreset(best, false);
  }
  switchStage('create');
  toast(`Выбран пример: ${t.title}`, 'ok');
}

function renderLibTestInputs() {
  const wrap = $('libTestInputsGrid');
  if (!wrap) return;
  if (!state.testInputs.length) {
    wrap.innerHTML = '<div class="hint">Нет тестовых референсов.</div>';
    return;
  }
  wrap.innerHTML = state.testInputs.map(t => {
    const h = t.hero;
    const tr = t.turnaround;
    return `<div class="test-asset-card">
      <img src="${escHtml(h?.url || '')}" alt="${escHtml(t.title)}" onclick="window.open('${escHtml(h?.url || '')}','_blank')" />
      <div style="display:flex;flex-direction:column;gap:5px;min-width:0">
        <div style="font-weight:700;font-size:12px">${escHtml(t.title)}</div>
        <div class="hint">${escHtml(t.description || '')}</div>
        <div style="display:flex;flex-wrap:wrap;gap:5px;margin-top:auto">
          <button class="btn btn-xs btn-primary" data-use-geo="${escHtml(t.slug)}">✦ В генератор</button>
          ${tr ? `<a class="btn btn-xs" href="${escHtml(tr.url)}" target="_blank" style="text-decoration:none">2×2 Лист ↗</a>` : ''}
          ${h ? `<a class="btn btn-xs" href="${escHtml(h.url)}" target="_blank" style="text-decoration:none">RGBA ↗</a>` : ''}
        </div>
      </div>
    </div>`;
  }).join('');
  wrap.querySelectorAll('[data-use-geo]').forEach(b => b.addEventListener('click', () => loadTestInputIntoGeo(b.dataset.useGeo)));
}

// ==================== PARAMS READ / APPLY ====================
function applyGeoParams(p) {
  const setVal = (id, val) => {
    const el = $(id);
    if (!el || val === undefined) return;
    if (el.type === 'checkbox') el.checked = !!val;
    else el.value = val;
  };
  for (const k of Object.keys(p || {})) {
    setVal(`geo_${k}`, p[k]);
    const ro = $(`val_geo_${k}`);
    if (ro) ro.textContent = p[k];
  }
  document.querySelectorAll('.geo-fmt').forEach(cb => {
    cb.checked = (p.export_formats || ['glb']).includes(cb.value);
  });
  toggleGeoConditionals();
}

function readGeoParams() {
  const d = state.bootstrap.defaults_geo;
  const p = {};
  for (const k of Object.keys(d)) {
    const el = $(`geo_${k}`);
    if (!el) { p[k] = d[k]; continue; }
    if (el.type === 'checkbox') p[k] = el.checked;
    else if (typeof d[k] === 'number') p[k] = Number(el.value);
    else p[k] = el.value;
  }
  p.export_formats = Array.from(document.querySelectorAll('.geo-fmt:checked')).map(c => c.value);
  if (!p.export_formats.length) p.export_formats = ['glb'];
  return p;
}

function applyTexParams(p) {
  const setVal = (id, val) => {
    const el = $(id);
    if (!el || val === undefined) return;
    if (el.type === 'checkbox') el.checked = !!val;
    else el.value = val;
  };
  for (const k of Object.keys(p || {})) {
    if (['view_weights', 'owner_factors', 'cosine_thresholds'].includes(k)) continue;
    setVal(`tex_${k}`, p[k]);
    const ro = $(`val_tex_${k}`);
    if (ro) ro.textContent = p[k];
  }
  if (Array.isArray(p.view_weights)) p.view_weights.forEach((v, i) => { if ($(`vw_${i}`)) $(`vw_${i}`).value = v; });
  if (Array.isArray(p.owner_factors)) p.owner_factors.forEach((v, i) => { if ($(`of_${i}`)) $(`of_${i}`).value = v; });
  if (Array.isArray(p.cosine_thresholds)) p.cosine_thresholds.forEach((v, i) => { if ($(`ct_${i}`)) $(`ct_${i}`).value = v; });
  toggleTexConditionals();
}

function readTexParams() {
  const presetParams = state.bootstrap?.presets_tex?.[$('texPreset')?.value]?.params || {};
  const d = { ...(state.bootstrap?.defaults_tex || {}), ...presetParams };
  const p = {};
  for (const k of Object.keys(d)) {
    if (['view_weights', 'owner_factors', 'cosine_thresholds', 'side_image_paths'].includes(k)) continue;
    const el = $(`tex_${k}`);
    if (!el) { p[k] = d[k]; continue; }
    if (el.type === 'checkbox') p[k] = el.checked;
    else if (typeof d[k] === 'number') p[k] = Number(el.value);
    else p[k] = el.value;
  }
  p.tex_engine = 'kandinsky';
  p.side_image_paths = [];
  p.view_weights = [0, 1, 2, 3, 4, 5].map(i => Number($(`vw_${i}`).value));
  p.owner_factors = [0, 1, 2, 3, 4, 5].map(i => Number($(`of_${i}`).value));
  p.cosine_thresholds = [0, 1, 2, 3, 4, 5].map(i => Number($(`ct_${i}`).value));
  return p;
}

function applySettingsUI(s) {
  for (const [k, v] of Object.entries(s || {})) {
    const el = $(`set_${k}`);
    if (!el) continue;
    if (el.type === 'checkbox') el.checked = !!v;
    else el.value = v ?? '';
  }
}

function readSettingsUI() {
  const keys = [
    'models_dir', 'geo_model', 'tex_model', 'dino_model', 'rmbg_model', 'blender_path',
    'geo_offload', 'tex_offload', 'dit_backend', 'vae_backend', 'allocator',
    'fast_fmc_decode', 'geo_dtype', 'tex_dtype',
    'librepair_disable_prebuilt', 'libmesh_ptxas_verbose',
    'flex_gemm_autotune_cache', 'keep_model_warm', 'local_files_only',
  ];
  const out = {};
  for (const k of keys) {
    const el = $(`set_${k}`);
    if (!el) continue;
    out[k] = el.type === 'checkbox' ? el.checked : el.value;
  }
  return out;
}

function toggleGeoConditionals() {
  const m = $('geo_mode').value;
  $('geoSourceJobWrap').classList.toggle('hidden', !['detail_from_coarse', 'detail_from_coarse_latents', 'redecode'].includes(m));
  $('geoIndSeedsWrap').classList.toggle('hidden', !$('geo_use_independent_seeds').checked);
}

function toggleTexConditionals() {
  const m = $('tex_mode').value;
  $('texSourceJobWrap').classList.toggle('hidden', !['rediffuse_tex', 'rebake_def'].includes(m));
}

// ==================== CONTEXTUAL SYNC: ACTIVE MODEL -> RETOPO, TEXTURE & EXPORT ====================
function findBestLatentJob(model, job, needDetail = true) {
  const seen = new Set();
  const candidates = [];
  for (const v of [...(job ? [job] : []), ...(model?.versions || [])]) {
    if (!v || seen.has(v.job_id)) continue;
    seen.add(v.job_id);
    candidates.push(v);
  }
  return candidates.find(v => (needDetail ? v.has_detail_latents : v.has_coarse_latents)) || null;
}

function findDetailLatentForChosenMesh(chosenMesh, model, job) {
  if (chosenMesh?.has_detail_latents) {
    const direct = findJobById(chosenMesh.job_id);
    if (direct) return direct;
  }
  const chosenJob = chosenMesh?.job_id ? findJobById(chosenMesh.job_id) : null;
  if (chosenJob?.parent_job_id) {
    const parent = findJobById(chosenJob.parent_job_id);
    if (parent?.has_detail_latents) return parent;
  }
  return findBestLatentJob(model, job, true);
}

function findBestMeshVersionsForTex(model, job) {
  const list = [];
  const seen = new Set();
  const versions = [...(model?.versions || []), ...(job ? [job] : [])];
  for (const v of versions) {
    if (!v || seen.has(v.job_id)) continue;
    seen.add(v.job_id);
    if (v.kind === 'geo' && (v.artifacts?.detail_glb || v.artifacts?.coarse_glb)) {
      const faces = v.mesh_stats?.detail?.faces || v.mesh_stats?.coarse?.faces || 0;
      list.push({
        job_id: v.job_id,
        path: v.artifacts.detail_glb || v.artifacts.coarse_glb,
        faces,
        mode: v.mode,
        preset: v.preset,
        has_detail_latents: v.has_detail_latents,
        image_path: v.image_path,
        input_url: v.urls?.input_image || '',
      });
    }
  }
  // Keep full Detail sculpt selected when viewing a full/high-poly mesh (>=250k); otherwise rank 100k Retopo first
  const preferFullSculpt = Boolean(
    state.activeSlot === 'detail'
    || (job?.kind === 'geo' && (job.mesh_stats?.detail?.faces || 0) >= 250000)
    || (job?.kind === 'tex' && (job.mesh_stats?.textured?.faces || 0) >= 250000)
  );
  function texMeshRank(c) {
    const f = c.faces || 999999;
    if (preferFullSculpt) {
      if (f >= 250000 && c.mode !== 'redecode') return [0, -f];
      if (f >= 250000) return [1, -f];
      return [2, Math.abs(100000 - f)];
    }
    const isTexPreset = c.mode === 'redecode' || ['for_texture_100k', 'redecode_for_tex_100k'].includes(c.preset);
    if (f >= 68000 && f <= 165000 && isTexPreset) return [0, Math.abs(f - 100000)];
    if (f >= 65000 && f <= 180000) return [1, Math.abs(f - 100000)];
    if (f > 0 && f < 65000) return [2, Math.abs(100000 - f)];
    return [3, f];
  }
  list.sort((a, b) => {
    const [ta, da] = texMeshRank(a);
    const [tb, db] = texMeshRank(b);
    return ta !== tb ? ta - tb : da - db;
  });
  if (!list.length && job?.kind === 'tex') {
    const srcId = job.source_mesh_job_id || job.source_job_id || '';
    const srcJob = srcId ? findJobById(srcId) : null;
    const meshP = job.mesh_path || srcJob?.artifacts?.detail_glb || srcJob?.artifacts?.coarse_glb || '';
    if (meshP) {
      list.push({
        job_id: srcJob?.job_id || srcId || job.job_id,
        path: meshP,
        faces: srcJob?.mesh_stats?.detail?.faces || job.mesh_stats?.textured?.faces || 0,
        mode: srcJob?.mode || 'external',
        preset: srcJob?.preset || '',
        has_detail_latents: Boolean(srcJob?.has_detail_latents),
        image_path: job.image_path || srcJob?.image_path || '',
        input_url: job.urls?.input_image || srcJob?.urls?.input_image || '',
      });
    }
  }
  return list;
}

function syncContextualStagesWithActiveModel() {
  const job = state.currentJob;
  const model = state.currentModel || (job ? findModelForJob(job.job_id) : null);
  const modelKey = model?.model_id || job?.job_id || '';

  // Astra P0 fix: prevent stale mesh/reference carryover when switching between models
  if (modelKey !== state.lastSyncedModelKey) {
    state.lastSyncedModelKey = modelKey;
    if (!state.texCustomMeshUploaded) {
      state.texMeshPath = '';
      state.texSourceJobId = '';
      if ($('tex_mesh_path')) $('tex_mesh_path').value = '';
    }
    if (!state.texCustomImgUploaded) {
      state.texImagePath = '';
      state.texImageUrl = '';
      $('texImgPreview')?.classList.add('hidden');
      $('texImgMeta')?.classList.add('hidden');
      $('texDropHint')?.classList.remove('hidden');
    }
    if ($('tex_source_job_id')) $('tex_source_job_id').value = '';
    if (!state.utCustomMeshUploaded) {
      state.utMeshPath = '';
      state.utSourceJobId = '';
    }
    if (!state.utCustomImgUploaded) {
      state.utFrontPath = '';
      state.utFrontUrl = '';
      $('utImgPreviewFront')?.classList.add('hidden');
      $('utImgMetaFront')?.classList.add('hidden');
      $('utDropHintFront')?.classList.remove('hidden');
    }
  }

  // 1. Sync Refine stage
  const refCard = $('refineActiveCard');
  const latJob = findBestLatentJob(model, job, state.refineMode === 'redecode');
  if (!job && !model) {
    $('refineLatentBadge').textContent = 'Нет модели';
    $('refineLatentBadge').className = 'badge badge-muted';
    refCard.innerHTML = '<div class="hint">Сначала выберите модель справа или создайте новую во вкладке «Создать».</div>';
  } else {
    const thumb = model?.thumb_url || job?.urls?.thumb || job?.urls?.input_image || '';
    const hasLat = Boolean(latJob);
    $('refineLatentBadge').textContent = hasLat ? 'Латенты готовы ✓' : 'Нет .pt латентов';
    $('refineLatentBadge').className = `badge ${hasLat ? 'badge-ok' : 'badge-err'}`;
    const curFaces = job?.mesh_stats?.detail?.faces || job?.mesh_stats?.textured?.faces || job?.mesh_stats?.coarse?.faces || 0;
    refCard.innerHTML = `
      ${thumb ? `<img class="tmc-thumb" src="${escHtml(thumb)}" alt="thumb" />` : '<div class="tmc-thumb"></div>'}
      <div class="tmc-body">
        <div class="tmc-title">${escHtml(model?.title || job?.title || job?.job_id)}</div>
        <div class="tmc-meta">📁 ${escHtml(model?.project || job?.project || 'default')} · Сейчас: <b>${fmtFaces(curFaces)} △</b></div>
        <div class="tmc-meta">${hasLat ? `Источник: <code>${escHtml(latJob.job_id.slice(-10))}</code>` : 'У этой модели не сохранены .pt латенты'}</div>
      </div>`;
  }

  // 2. Sync Texture stage (unless user manually uploaded an external custom mesh)
  const texCard = $('texActiveMeshCard');
  const meshChoices = findBestMeshVersionsForTex(model, job);
  const latestTexJob = (model?.versions || []).find(v => v.kind === 'tex' && (v.has_tex_cache || v.has_sheets))
    || (job?.kind === 'tex' ? job : null);

  if (!state.texCustomMeshUploaded) {
    if (meshChoices.length) {
      const chosen = meshChoices.find(c => c.job_id === state.texSourceJobId) || meshChoices[0];
      state.texMeshPath = chosen.path;
      state.texSourceJobId = chosen.job_id;
      $('tex_mesh_path').value = chosen.path;
      $('tex_project').value = model?.project || job?.project || 'default';

      const thumb = model?.thumb_url || job?.urls?.thumb || chosen.input_url || '';
      const selectHtml = meshChoices.length > 1 ? `
        <select id="texTargetVersionSelect" class="tmc-mesh-select">
          ${meshChoices.map(c => `<option value="${escHtml(c.job_id)}" ${c.job_id === chosen.job_id ? 'selected' : ''}>${c.mode === 'redecode' ? 'Ретопо' : 'Detail'} · ${fmtFaces(c.faces)} △ (${escHtml(c.preset || c.mode)})</option>`).join('')}
        </select>` : `<div class="tmc-meta">Сетка: <b>${fmtFaces(chosen.faces)} △</b> (${escHtml(chosen.preset || chosen.mode)})</div>`;

      texCard.innerHTML = `
        ${thumb ? `<img class="tmc-thumb" src="${escHtml(thumb)}" alt="mesh" />` : '<div class="tmc-thumb"></div>'}
        <div class="tmc-body">
          <div class="tmc-title">${escHtml(model?.title || job?.title || chosen.job_id)}</div>
          ${selectHtml}
        </div>`;

      $('texTargetVersionSelect')?.addEventListener('change', (e) => {
        const picked = meshChoices.find(c => c.job_id === e.target.value);
        if (picked) {
          state.texSourceJobId = picked.job_id;
          state.texMeshPath = picked.path;
          $('tex_mesh_path').value = picked.path;
          updateHighPolyGuard(picked, model, job);
          updateSceneVsTargetHint(picked, job);
        }
      });

      updateHighPolyGuard(chosen, model, job);
      updateSceneVsTargetHint(chosen, job);

      // Auto-populate reference image from model if user hasn't manually overridden it
      if (!state.texCustomImgUploaded) {
        const refJob = (model?.versions || []).find(v => v.image_path && v.urls?.input_image) || job;
        const imgPath = chosen.image_path || refJob?.image_path || '';
        const imgUrl = chosen.input_url || refJob?.urls?.input_image || '';
        if (imgPath && imgUrl) {
          state.texImagePath = imgPath;
          state.texImageUrl = imgUrl;
          showDropPreview('texImgPreview', 'texDropHint', 'texImgMeta', imgUrl, 'Авто-референс модели', 0);
          const geoUsedRmbg = (model?.versions || []).some(v => v.kind === 'geo' && v.params?.remove_background === true)
            || Boolean(refJob?.params?.remove_background);
          if ($('tex_remove_background')) {
            $('tex_remove_background').checked = geoUsedRmbg;
          }
        }
      }
    } else if (!state.texMeshPath) {
      texCard.innerHTML = '<div class="hint">Выберите 3D-модель справа или загрузите свой <code>.glb / .obj</code>.</div>';
      $('texHighPolyGuard').classList.add('hidden');
      $('texSceneVsTargetHint')?.classList.add('hidden');
    }
  } else {
    $('texSceneVsTargetHint')?.classList.add('hidden');
  }

  if (latestTexJob && $('tex_source_job_id')) {
    $('tex_source_job_id').value = latestTexJob.job_id;
  }

  // 2B. Sync Standalone UltraTex FLUX.2 stage (#stage-ultratex)
  const utCard = $('utActiveMeshCard');
  function syncUtFrontFromModel(preferredChoice = null) {
    if (state.utCustomImgUploaded) return;
    const refJob = (model?.versions || []).find(v => v.image_path && v.urls?.input_image) || job;
    const imgPath = preferredChoice?.image_path || refJob?.image_path || '';
    const imgUrl = preferredChoice?.input_url || refJob?.urls?.input_image || '';
    if (imgPath && imgUrl) {
      state.utFrontPath = imgPath;
      state.utFrontUrl = imgUrl;
      showDropPreview('utImgPreviewFront', 'utDropHintFront', 'utImgMetaFront', imgUrl, 'Front (0°) · Авто из модели', 0);
      const geoUsedRmbg = (model?.versions || []).some(v => v.kind === 'geo' && v.params?.remove_background === true)
        || Boolean(refJob?.params?.remove_background);
      if ($('ut_remove_background')) $('ut_remove_background').checked = geoUsedRmbg;
    }
  }

  if (utCard && !state.utCustomMeshUploaded) {
    if (meshChoices.length) {
      const utChosen = meshChoices.find(c => c.job_id === state.utSourceJobId) || meshChoices[0];
      state.utMeshPath = utChosen.path;
      state.utSourceJobId = utChosen.job_id;
      if ($('ut_project')) $('ut_project').value = model?.project || job?.project || 'default';

      const thumb = model?.thumb_url || job?.urls?.thumb || utChosen.input_url || '';
      const utSelectHtml = meshChoices.length > 1 ? `
        <select id="utTargetVersionSelect" class="tmc-mesh-select">
          ${meshChoices.map(c => `<option value="${escHtml(c.job_id)}" ${c.job_id === utChosen.job_id ? 'selected' : ''}>${c.mode === 'redecode' ? 'Ретопо' : 'Detail'} · ${fmtFaces(c.faces)} △ (${escHtml(c.preset || c.mode)})</option>`).join('')}
        </select>` : `<div class="tmc-meta">Сетка: <b>${fmtFaces(utChosen.faces)} △</b> (${escHtml(utChosen.preset || utChosen.mode)})</div>`;

      utCard.innerHTML = `
        ${thumb ? `<img class="tmc-thumb" src="${escHtml(thumb)}" alt="mesh" />` : '<div class="tmc-thumb"></div>'}
        <div class="tmc-body">
          <div class="tmc-title">${escHtml(model?.title || job?.title || utChosen.job_id)}</div>
          ${utSelectHtml}
        </div>`;

      $('utTargetVersionSelect')?.addEventListener('change', (e) => {
        const picked = meshChoices.find(c => c.job_id === e.target.value);
        if (picked) {
          state.utSourceJobId = picked.job_id;
          state.utMeshPath = picked.path;
          const utHi = (picked.faces || 0) > 180000 && Boolean(findDetailLatentForChosenMesh(picked, model, job));
          $('utHighPolyGuard')?.classList.toggle('hidden', !utHi);
          syncUtFrontFromModel(picked);
        }
      });

      const utHi = (utChosen.faces || 0) > 180000 && Boolean(findDetailLatentForChosenMesh(utChosen, model, job));
      $('utHighPolyGuard')?.classList.toggle('hidden', !utHi);
      syncUtFrontFromModel(utChosen);
    } else if (!state.utMeshPath) {
      utCard.innerHTML = '<div class="hint">Выберите 3D-модель справа или загрузите свой <code>.glb / .obj</code>.</div>';
      $('utHighPolyGuard')?.classList.add('hidden');
    }
  } else if (utCard && state.utCustomMeshUploaded) {
    syncUtFrontFromModel(null);
  }

  // Show 1-click "Enhance Existing PBR with 4K Normal + 1.5M UV" button when model has both PBR & High-Poly (>180k)
  const enhBtn = $('btnEnhanceExistingPbr');
  if (enhBtn) {
    const texJobForEnh = state.meshSlots.textured?.job || (job?.kind === 'tex' ? job : null);
    const hasHighPoly = (model?.versions || []).some(v => v.kind === 'geo' && (v.mesh_stats?.detail?.faces || 0) > 180000);
    const canEnhance = Boolean(texJobForEnh && hasHighPoly);
    enhBtn.classList.toggle('hidden', !canEnhance);
    if (canEnhance) {
      const hasBoth = Boolean(texJobForEnh.urls?.textured_normal_glb && texJobForEnh.urls?.highpoly_textured_glb);
      enhBtn.textContent = hasBoth
        ? '↻ Пересобрать 4K Normal + 1.5M PBR'
        : '⚡ Собрать 4K Normal + 1.5M PBR (~18с)';
      enhBtn.dataset.texJobId = texJobForEnh.job_id;
    }
  }

  // Show optional Unbake 4K Normal -> 3D relief controls when baked_normal is available (default: keep sharp original!)
  const texJobForUnbakeBtn = state.meshSlots.textured?.job || (job?.kind === 'tex' ? job : null);
  const canUnbake = Boolean(texJobForUnbakeBtn?.urls?.baked_normal);
  [
    ['unbakeWrap', 'unbakePresetSelect', 'unbakePresetHint', 'btnUnbakeRelief'],
    ['utUnbakeWrap', 'utUnbakePresetSelect', 'utUnbakePresetHint', 'btnUtUnbakeRelief'],
  ].forEach(([wrapId, selId, hintId, btnId]) => {
    const wrap = $(wrapId);
    if (wrap) wrap.classList.toggle('hidden', !canUnbake);
    const ub = $(btnId);
    if (ub && canUnbake) ub.dataset.texJobId = texJobForUnbakeBtn.job_id;
    syncUnbakePresetUI(selId, hintId, btnId);
  });

  const ppBtn = $('btnRunCuMeshPost');
  if (ppBtn) {
    const hasMesh = Boolean(job?.job_id && (
      job.urls?.detail_glb || job.urls?.coarse_glb || job.urls?.textured_glb || job.urls?.unbaked_relief_glb
    ));
    ppBtn.disabled = !hasMesh;
    ppBtn.title = hasMesh
      ? `Запустить CuMesh GPU для ${job.job_id}`
      : 'Выберите 3D-модель справа';
  }

  // 3. Sync Export stage
  renderExportStage(model, job);

  // 4. Sync Quick Next Stage CTA in bottom HUD
  const quickBtn = $('btnQuickNextStage');
  if (quickBtn) {
    if (!state.meshSlots.textured && (state.meshSlots.redecode || state.meshSlots.detail)) {
      quickBtn.textContent = '🎨 Затекстурить';
      quickBtn.onclick = () => switchStage('texture');
      quickBtn.classList.remove('hidden');
    } else if (state.meshSlots.textured) {
      quickBtn.textContent = '⬇ Экспорт & Карты';
      quickBtn.onclick = () => switchStage('export');
      quickBtn.classList.remove('hidden');
    } else {
      quickBtn.classList.add('hidden');
    }
  }
}

function updateHighPolyGuard(chosenMesh, model, job) {
  const highPoly = (chosenMesh?.faces || 0) > 180000;
  const latJob = findDetailLatentForChosenMesh(chosenMesh, model, job);
  const showGuard = highPoly && Boolean(latJob) && $('tex_mode').value === 'full';
  $('texHighPolyGuard').classList.toggle('hidden', !showGuard);
}

function updateSceneVsTargetHint(chosenMesh, currentJob) {
  const box = $('texSceneVsTargetHint');
  if (!box) return;
  const activeSlotObj = state.meshSlots?.[state.activeSlot];
  const sceneJobId = activeSlotObj?.job?.job_id || currentJob?.job_id || '';
  const sameJob = Boolean(chosenMesh && sceneJobId && chosenMesh.job_id === sceneJobId);
  const sameStage = state.activeSlot !== 'coarse' && state.activeSlot !== 'textured';
  if (!chosenMesh || !sceneJobId || (sameJob && sameStage)) {
    box.classList.add('hidden');
    return;
  }
  const sceneFaces = activeSlotObj?.stats?.faces
    || state.lastViewerStats?.faces
    || currentJob?.mesh_stats?.textured?.faces
    || currentJob?.mesh_stats?.detail?.faces
    || currentJob?.mesh_stats?.coarse?.faces
    || 0;
  box.innerHTML = `
    <span>На сцене: <b>${fmtFaces(sceneFaces)} △</b> · Для PBR: <b>${fmtFaces(chosenMesh.faces)} △</b></span>
    <button type="button" class="btn-link" id="btnShowTargetTexMesh">Показать сетку ↗</button>`;
  box.classList.remove('hidden');
  $('btnShowTargetTexMesh')?.addEventListener('click', () => {
    const j = findJobById(chosenMesh.job_id);
    if (j) openJob(j, state.currentModel);
  });
}

function renderExportStage(model, job) {
  const card = $('exportActiveCard');
  const filesWrap = $('exportFilesList');
  const mapsWrap = $('exportMapsList');
  if (!job && !model) {
    card.innerHTML = '<div class="hint">Нет выбранной модели.</div>';
    filesWrap.innerHTML = '<div class="hint">—</div>';
    mapsWrap.innerHTML = '<div class="hint">—</div>';
    return;
  }

  const thumb = model?.thumb_url || job?.urls?.thumb || '';
  card.innerHTML = `
    ${thumb ? `<img class="tmc-thumb" src="${escHtml(thumb)}" alt="thumb" />` : '<div class="tmc-thumb"></div>'}
    <div class="tmc-body">
      <div class="tmc-title">${escHtml(model?.title || job?.title || job?.job_id)}</div>
      <div class="tmc-meta">📁 ${escHtml(model?.project || job?.project || 'default')} · ${pluralRu(model?.version_count || (model?.versions || [1]).length, 'версия', 'версии', 'версий')}</div>
    </div>`;

  const rows = [];
  const slots = state.meshSlots;
  if (slots.pbr_normal?.url) {
    rows.push({ name: '★ Метод 1 · 4K PBR + 4K Normal Map (.GLB)', sub: `${fmtFaces(slots.pbr_normal.stats?.faces)} △ · Рекомендуется (игры / WebGL / Blender)`, url: slots.pbr_normal.url, dl: true });
  }
  if (slots.pbr_highpoly?.url) {
    rows.push({ name: '💎 Метод 2 · High-Poly 1.5M + 4K PBR (.GLB)', sub: `${fmtFaces(slots.pbr_highpoly.stats?.faces)} △ · Полная геометрия скульпта (кино / макро)`, url: slots.pbr_highpoly.url, dl: true });
  }
  if (slots.textured?.url) {
    rows.push({ name: '🎨 Базовая PBR Модель без Normal Map (.GLB)', sub: `${fmtFaces(slots.textured.stats?.faces)} △ · Стандартный glTF 2.0 PBR`, url: slots.textured.url, dl: true });
  }
  const texJobForUnbake = slots.textured?.job || (job?.kind === 'tex' ? job : null);
  if (texJobForUnbake?.urls?.unbaked_relief_glb) {
    rows.push({
      name: '🗿 CuMesh Unbake · 3D-рельеф из 4K Normal (.GLB)',
      sub: 'Настоящая выдавленная геометрия (Gauss-Newton)',
      url: texJobForUnbake.urls.unbaked_relief_glb,
      dl: true,
    });
  }
  if (slots.redecode?.url) {
    rows.push({ name: '◇ Ретопо сетка (.GLB)', sub: `${fmtFaces(slots.redecode.stats?.faces)} △ · Чистый манифолд`, url: slots.redecode.url, dl: true });
  }
  if (slots.detail?.url) {
    rows.push({ name: '🗿 High-Poly Detail (.GLB)', sub: `${fmtFaces(slots.detail.stats?.faces)} △ · Полная детализация`, url: slots.detail.url, dl: true });
  }
  if (slots.coarse?.url) {
    rows.push({ name: '⬡ Базовый Coarse (.GLB)', sub: `${fmtFaces(slots.coarse.stats?.faces)} △ · Прокси 512³`, url: slots.coarse.url, dl: true });
  }
  // Extra formats (.obj, .ply, .stl) on currentJob
  for (const fmt of ['obj', 'ply', 'stl']) {
    const u = job?.urls?.[`detail_${fmt}`];
    if (u) rows.push({ name: `📐 Detail геометрия (.${fmt.toUpperCase()})`, sub: job.job_id, url: u, dl: true });
  }
  if (job?.job_id) {
    rows.push({ name: '📦 Полный архив активной версии (.ZIP)', sub: `${job.job_id} (меш + карты + metadata.json)`, url: `/api/library/items/${encodeURIComponent(job.job_id)}/zip`, dl: false });
  }

  filesWrap.innerHTML = rows.map(r => `
    <a class="export-file-row" href="${escHtml(r.url)}" ${r.dl ? 'download' : ''}>
      <div class="ef-left">
        <span class="ef-name">${escHtml(r.name)}</span>
        <span class="ef-sub">${escHtml(r.sub)}</span>
      </div>
      <span class="badge badge-info">Скачать</span>
    </a>`).join('') + `
    <button type="button" class="btn btn-sm" id="btnExportOpenFolder" style="margin-top:4px">📂 Открыть папку модели в Проводнике</button>`;

  $('btnExportOpenFolder')?.addEventListener('click', () => {
    const p = job?.folder_path || '';
    api('/api/open_folder', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: p }) });
  });

  // Collect PBR maps from textured slot job or current job
  const texJob = slots.textured?.job || (job?.kind === 'tex' ? job : null);
  const tu = texJob?.urls || job?.urls || {};
  const mapPairs = [
    ['🔍 360° Осмотр (12 камер)', tu.inspection_sheet],
    ['2×3 Сравнение методов', tu.macro_comparison_sheet],
    ['4K Tangent Normal Map', tu.baked_normal],
    ['4K Ambient Occlusion', tu.baked_ao],
    ['4K Curvature Cavity', tu.baked_cavity],
    ['4K glTF ORM (AO+R+M)', tu.baked_orm],
    ['UV Albedo (BaseColor)', tu.baked_albedo],
    ['UV Metallic-Roughness', tu.baked_mr],
    ['Roughness Map', tu.baked_roughness],
    ['Metallic Map', tu.baked_metallic],
    ['SuperTex 4× Albedo Sheet', tu.albedo_sheet_supertex],
    ['6-View Albedo Sheet', tu.albedo_sheet],
    ['6-View Material Sheet', tu.material_sheet],
    ['4-View PBR Render', tu.pbr_sheet],
    ['🗿 CuMesh Unbake Clay Sheet', tu.unbaked_clay_sheet],
    ['4-View Clay Render', job?.urls?.clay_sheet || slots.detail?.job?.urls?.clay_sheet],
  ].filter(([, url]) => Boolean(url));

  mapsWrap.innerHTML = mapPairs.length
    ? mapPairs.map(([lbl, url]) => `
      <a class="export-map-card" href="${escHtml(url)}" target="_blank" title="Открыть / сохранить ${escHtml(lbl)}">
        <img src="${escHtml(url)}" alt="${escHtml(lbl)}" />
        <span>${escHtml(lbl)}</span>
      </a>`).join('')
    : '<div class="hint" style="grid-column:1/-1">Запустите PBR-текстурирование, чтобы получить UV-карты Albedo, Roughness и Metallic.</div>';
}

// ==================== RIGHT PERSISTENT "MY ASSETS" RAIL ====================
function renderRightAssetRail() {
  const projSel = $('railProjectSelect');
  const prevProj = state.railProject;
  projSel.innerHTML = '<option value="__all__">Все проекты</option>' +
    state.projects.filter(p => p.count > 0 || p.slug !== 'default').map(p =>
      `<option value="${escHtml(p.slug)}">${escHtml(p.slug)} (${p.count})</option>`
    ).join('');
  if ([...projSel.options].some(o => o.value === prevProj)) projSel.value = prevProj;

  const wrap = $('railCardsList');
  const q = (state.railSearch || '').trim().toLowerCase();

  if (state.railMode === 'inputs') {
    $('railCountBadge').textContent = String(state.testInputs.length);
    wrap.innerHTML = state.testInputs.map(t => `
      <div class="rail-card" data-rail-test="${escHtml(t.slug)}">
        <div class="rc-media">
          <img src="${escHtml(t.hero?.url || '')}" alt="${escHtml(t.title)}" />
          <span class="rc-badge">RGBA Референс</span>
        </div>
        <div class="rc-body">
          <div class="rc-title">${escHtml(t.title)}</div>
          <div class="rc-sub"><span>Готовый тестовый вход</span><span style="color:var(--accent)">✦ Создать →</span></div>
        </div>
      </div>`).join('');
    wrap.querySelectorAll('[data-rail-test]').forEach(el => {
      el.addEventListener('click', () => loadTestInputIntoGeo(el.dataset.railTest));
    });
    return;
  }

  if (state.railMode === 'runs') {
    const runs = state.jobs.filter(j => {
      if (state.railProject !== '__all__' && j.project !== state.railProject) return false;
      if (state.railFavOnly && !j.favorite) return false;
      if (q && !`${j.title} ${j.project} ${j.preset} ${j.job_id}`.toLowerCase().includes(q)) return false;
      return true;
    });
    $('railCountBadge').textContent = String(runs.length);
    wrap.innerHTML = runs.length ? runs.map(j => {
      const thumb = j.urls?.thumb || j.urls?.canvas_preview || j.urls?.input_image || '';
      const ms = j.mesh_stats?.textured || j.mesh_stats?.detail || j.mesh_stats?.coarse || {};
      const isAct = state.currentJob?.job_id === j.job_id;
      const runVariantChips = [];
      const jEng = (j.params?.tex_engine || '').toLowerCase();
      const jIsSuper = j.kind === 'tex' && jEng !== 'ultratex' && (
        j.params?.supertex_upscale_4x || j.params?.supertex_hybrid_bake || j.params?.bottom_cure || j.params?.source_color_match || Number(j.params?.white_rim_px || 0) > 0
      );
      const jBadgeTag = j.kind === 'tex'
        ? (jEng === 'ultratex' ? '⚡ ULTRATEX' : (jIsSuper ? '👑 SUPERTEX' : 'PBR'))
        : 'GEO';
      if (j.urls?.textured_normal_glb) {
        const aoSuffix = j.urls?.baked_ao ? '/AO' : '';
        runVariantChips.push(`<button type="button" class="slot-chip has-norm" data-rail-job-slot="${escHtml(j.job_id)}:pbr_normal" title="Открыть Метод 1: PBR + 4K Normal${aoSuffix}">★ +4K Norm${aoSuffix}</button>`);
      }
      if (j.urls?.highpoly_textured_glb) {
        const hfc = j.highpoly_pbr_stats?.high_faces ? ` ${fmtFaces(j.highpoly_pbr_stats.high_faces)}` : ' 1.5M';
        runVariantChips.push(`<button type="button" class="slot-chip has-hp" data-rail-job-slot="${escHtml(j.job_id)}:pbr_highpoly" title="Открыть Метод 2: Честная High-Poly сетка + 4K PBR">💎 PBR${hfc}</button>`);
      }
      return `<div class="rail-card ${isAct ? 'active' : ''}" data-rail-job="${escHtml(j.job_id)}">
        <div class="rc-media">
          ${thumb ? `<img src="${escHtml(thumb)}" alt="${escHtml(j.title)}" />` : ''}
          <span class="rc-badge">${jBadgeTag} · ${escHtml(j.preset || j.mode)}</span>
          <div class="rc-actions-overlay">
            <button type="button" class="rc-icon-btn" data-rail-job-ab="${escHtml(j.job_id)}" title="Сравнить в окне B">A/B</button>
          </div>
        </div>
        <div class="rc-body">
          <div class="rc-title">${escHtml(j.title || j.job_id)}</div>
          <div class="rc-sub"><span>📁 ${escHtml(j.project)}</span><span>${fmtFaces(ms.faces)} △${j.timings?.total ? ` · ${Math.round(j.timings.total)}с` : ''}</span></div>
          ${runVariantChips.length ? `<div class="rc-slots">${runVariantChips.join('')}</div>` : ''}
        </div>
      </div>`;
    }).join('') : '<div class="hint" style="text-align:center;padding:24px 8px">Запуски не найдены</div>';

    wrap.querySelectorAll('[data-rail-job]').forEach(el => {
      el.addEventListener('click', (e) => {
        if (e.target.closest('button')) return;
        const j = findJobById(el.dataset.railJob);
        if (j) openJob(j, findModelForJob(j.job_id));
      });
    });
    wrap.querySelectorAll('[data-rail-job-slot]').forEach(btn => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const [jid, slot] = btn.dataset.railJobSlot.split(':');
        const j = findJobById(jid);
        if (j) await openJob(j, findModelForJob(jid), slot);
      });
    });
    wrap.querySelectorAll('[data-rail-job-ab]').forEach(btn => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const j = findJobById(btn.dataset.railJobAb);
        const url = j?.urls?.textured_glb || j?.urls?.detail_glb || j?.urls?.coarse_glb;
        if (!url) return toast('У запуска нет GLB', 'err');
        state.compareB = { url, label: j.title || j.job_id };
        if (!state.splitEnabled) await toggleSplitCompare();
        else await loadSecondaryComparison();
        toast(`Окно B: ${state.compareB.label}`, 'ok');
      });
    });
    return;
  }

  // Default: Unified Models stream!
  const models = state.models.filter(m => {
    if (state.railProject !== '__all__' && m.project !== state.railProject) return false;
    if (state.railFavOnly && !m.favorite) return false;
    if (q) {
      const hay = `${m.title} ${m.project} ${(m.tags || []).join(' ')} ${(m.versions || []).map(v => `${v.preset} ${v.title}`).join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  $('railCountBadge').textContent = String(models.length);
  if (!models.length) {
    wrap.innerHTML = '<div class="hint" style="text-align:center;padding:28px 10px">Моделей пока нет — выберите пример слева и нажмите «Создать 3D-модель»!</div>';
    return;
  }

  wrap.innerHTML = models.map(m => {
    const isAct = state.currentModel?.model_id === m.model_id;
    const slots = m.slots || {};
    const pv = m.pbr_variants || {};
    const texEngines = m.tex_engines || {};
    const texVer = (m.versions || []).find(v => v.job_id === slots.textured?.job_id) || (m.versions || []).find(v => v.kind === 'tex' && v.status === 'done');
    const hasNorm = Boolean(pv.normal_4k?.url || texVer?.urls?.textured_normal_glb);
    const hasAo = Boolean(texVer?.urls?.baked_ao || slots.textured?.has_ao);
    const hasHp = Boolean(pv.highpoly_4k?.url || texVer?.urls?.highpoly_textured_glb);
    const hpFaces = pv.highpoly_4k?.faces || texVer?.highpoly_pbr_stats?.high_faces || slots.detail?.faces || 0;
    const pbrEng = slots.textured?.tex_engine || 'kandinsky';
    const pbrLbl = pbrEng === 'ultratex' ? '⚡ UltraTex' : (pbrEng === 'supertex' ? '👑 SuperTex' : 'PBR');
    const pbrCls = pbrEng === 'ultratex' ? 'has-ultratex' : (pbrEng === 'supertex' ? 'has-supertex' : 'has-pbr');

    const baseChips = [
      ['detail', 'Detail', 'has-geo'],
      ['redecode', 'Ретопо', 'has-geo'],
      ['textured', pbrLbl, pbrCls],
    ].filter(([k]) => slots[k]?.url).map(([k, lbl, cls]) => {
      const fc = slots[k].faces ? ` ${fmtFaces(slots[k].faces)}` : '';
      return `<button type="button" class="slot-chip ${cls}" data-rail-slot="${escHtml(m.model_id)}:${k}">${lbl}${fc}</button>`;
    });
    // If model has BOTH SuperTex/Kandinsky AND UltraTex versions, show quick switch chip for the secondary engine too!
    for (const [eKey, eSlot] of Object.entries(texEngines)) {
      if (eKey !== pbrEng && eSlot?.job_id) {
        const altLbl = eKey === 'ultratex' ? '⚡ UltraTex' : (eKey === 'supertex' ? '👑 SuperTex' : '🎨 PBR');
        const altCls = eKey === 'ultratex' ? 'has-ultratex' : (eKey === 'supertex' ? 'has-supertex' : 'has-pbr');
        baseChips.push(`<button type="button" class="slot-chip ${altCls}" data-rail-slot="${escHtml(m.model_id)}:${escHtml(eSlot.job_id)}" title="Открыть версию движка ${altLbl}">${altLbl}</button>`);
      }
    }
    if (hasNorm) {
      const aoTxt = hasAo ? '/AO' : '';
      baseChips.push(`<button type="button" class="slot-chip has-norm" data-rail-slot="${escHtml(m.model_id)}:pbr_normal" title="Метод 1: Оптимизированная сетка + 4K Normal${aoTxt} с High-Poly">★ +4K Norm${aoTxt}</button>`);
    }
    if (hasHp) {
      baseChips.push(`<button type="button" class="slot-chip has-hp" data-rail-slot="${escHtml(m.model_id)}:pbr_highpoly" title="Метод 2: Честная High-Poly геометрия + 4K PBR">💎 PBR ${fmtFaces(hpFaces) || '1.5M'}</button>`);
    }
    const chips = baseChips.join('');
    const vCount = m.version_count || (m.versions || []).length;

    return `<div class="rail-card ${isAct ? 'active' : ''}" data-rail-model="${escHtml(m.model_id)}">
      <div class="rc-media">
        ${m.thumb_url ? `<img src="${escHtml(m.thumb_url)}" alt="${escHtml(m.title)}" />` : '<span class="hint">3D</span>'}
        <span class="rc-badge">${escHtml(thumbBadgeLabel(m.thumb_source))}</span>
        <div class="rc-actions-overlay">
          <button type="button" class="rc-icon-btn" data-rail-ab="${escHtml(m.model_id)}" title="Сравнить A/B">A/B</button>
          <button type="button" class="rc-icon-btn" data-rail-insp="${escHtml(m.model_id)}" title="Все версии и параметры">⋯</button>
          <button type="button" class="rc-icon-btn ${m.favorite ? 'fav-on' : ''}" data-rail-fav="${escHtml(m.model_id)}:${m.favorite ? 0 : 1}" title="В избранное">${m.favorite ? '★' : '☆'}</button>
        </div>
      </div>
      <div class="rc-body">
        <div class="rc-title" title="${escHtml(m.title)}">${escHtml(m.title)}</div>
        <div class="rc-sub">
          <span>📁 ${escHtml(m.project)}</span>
          <span>${pluralRu(vCount, 'версия', 'версии', 'версий')} · ${m.total_size_mb || 0} MB</span>
        </div>
        <div class="rc-slots">${chips}</div>
      </div>
    </div>`;
  }).join('');

  wrap.querySelectorAll('[data-rail-model]').forEach(card => {
    card.addEventListener('click', async (e) => {
      if (e.target.closest('button')) return;
      const m = state.models.find(x => x.model_id === card.dataset.railModel);
      if (m) await openUnifiedModel(m);
    });
  });
  wrap.querySelectorAll('[data-rail-slot]').forEach(btn => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const [mid, slot] = btn.dataset.railSlot.split(':');
      const m = state.models.find(x => x.model_id === mid);
      if (m) await openUnifiedModel(m, slot);
    });
  });
  wrap.querySelectorAll('[data-rail-ab]').forEach(btn => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const m = state.models.find(x => x.model_id === btn.dataset.railAb);
      if (!m) return;
      const cov = (m.versions || []).find(v => v.job_id === m.cover_job_id) || m.versions?.[0];
      const url = cov?.urls?.textured_glb || cov?.urls?.detail_glb || cov?.urls?.coarse_glb;
      if (!url) return;
      state.compareB = { url, label: m.title };
      if (!state.splitEnabled) await toggleSplitCompare();
      else await loadSecondaryComparison();
      toast(`Окно B: ${m.title}`, 'ok');
    });
  });
  wrap.querySelectorAll('[data-rail-insp]').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const m = state.models.find(x => x.model_id === btn.dataset.railInsp);
      if (m) openModelInspector(m);
    });
  });
  wrap.querySelectorAll('[data-rail-fav]').forEach(btn => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const [mid, v] = btn.dataset.railFav.split(':');
      await patchModelMeta(mid, { favorite: v === '1' });
      await refreshModelsData();
      renderRightAssetRail();
    });
  });
}

// ==================== BINDINGS ====================
function bindUI() {
  // Top workspace switcher
  document.querySelectorAll('#mainNav [data-workspace]').forEach(btn => {
    btn.addEventListener('click', () => switchWorkspace(btn.dataset.workspace));
  });

  // Left vertical workflow rail
  document.querySelectorAll('.stage-rail [data-stage]').forEach(btn => {
    btn.addEventListener('click', () => switchStage(btn.dataset.stage));
  });
  $('railBtnBatch').addEventListener('click', () => switchStage('batch'));
  $('railBtnProToggle').addEventListener('click', () => setUiMode(state.uiMode === 'simple' ? 'pro' : 'simple'));

  // Simple / Pro toggle
  document.querySelectorAll('#uiModeToggle [data-uimode]').forEach(btn => {
    btn.addEventListener('click', () => setUiMode(btn.dataset.uimode));
  });

  // Right dock tabs (Assets vs Lighting & Shaders)
  function setRightDockTab(tabKey) {
    const isLight = tabKey === 'lighting';
    document.querySelectorAll('#rightDockTabs [data-righttab]').forEach(b => {
      b.classList.toggle('active', b.dataset.righttab === tabKey);
    });
    $('rightPaneAssets').classList.toggle('hidden', isLight);
    $('rightPaneLighting').classList.toggle('hidden', !isLight);
    $('btnLightPopover').classList.toggle('active-pill', isLight && !$('studioWorkspace').classList.contains('right-collapsed'));
  }

  document.querySelectorAll('#rightDockTabs [data-righttab]').forEach(b => {
    b.addEventListener('click', () => setRightDockTab(b.dataset.righttab));
  });

  // Right rail collapse toggle
  $('btnToggleRightRail').addEventListener('click', () => {
    const collapsed = $('studioWorkspace').classList.toggle('right-collapsed');
    $('btnToggleRightRail').classList.toggle('active-pill', !collapsed);
    const lightTabActive = !$('rightPaneLighting').classList.contains('hidden');
    $('btnLightPopover').classList.toggle('active-pill', !collapsed && lightTabActive);
    requestAnimationFrame(() => state.viewer?.resize());
  });
  $('btnExpandFullLibrary').addEventListener('click', () => switchWorkspace('library'));

  // Right rail filters
  $('railProjectSelect').addEventListener('change', (e) => {
    state.railProject = e.target.value;
    renderRightAssetRail();
  });
  $('railSearch').addEventListener('input', (e) => {
    state.railSearch = e.target.value;
    renderRightAssetRail();
  });
  $('btnRailFavOnly').addEventListener('click', () => {
    state.railFavOnly = !state.railFavOnly;
    $('btnRailFavOnly').textContent = state.railFavOnly ? '★' : '☆';
    $('btnRailFavOnly').classList.toggle('active-pill', state.railFavOnly);
    renderRightAssetRail();
  });
  document.querySelectorAll('#railModeSeg [data-railmode]').forEach(b => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#railModeSeg [data-railmode]').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      state.railMode = b.dataset.railmode;
      renderRightAssetRail();
    });
  });

  // Collapsible bottom drawer
  document.querySelectorAll('#drawerTabs .drawer-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      const wasActive = btn.classList.contains('active');
      if (state.drawerExpanded && wasActive) {
        setDrawerExpanded(false);
      } else {
        setDrawerExpanded(true, btn.dataset.dtab);
      }
    });
  });
  $('btnToggleDrawer').addEventListener('click', () => setDrawerExpanded(!state.drawerExpanded));

  // Range readouts
  const degSliders = new Set(['lightAzimuthSlider', 'keyElevationSlider', 'fovSlider']);
  document.querySelectorAll('input[type="range"]').forEach(r => {
    r.addEventListener('input', () => {
      const ro = $(`val_${r.id}`);
      if (ro) ro.textContent = degSliders.has(r.id) ? `${r.value}°` : r.value;
    });
  });

  // Presets & modes
  $('geoPreset').addEventListener('change', () => selectGeoPreset($('geoPreset').value, true));
  $('texPreset').addEventListener('change', () => selectTexPreset($('texPreset').value, true));
  $('geo_mode').addEventListener('change', toggleGeoConditionals);
  $('geo_use_independent_seeds').addEventListener('change', toggleGeoConditionals);
  function syncResolutionFromCachedTexJob(sourceJobId) {
    const src = findJobById(sourceJobId);
    const p = src?.params || {};
    if (p.uv_resolution && $('tex_uv_resolution')) {
      $('tex_uv_resolution').value = String(p.uv_resolution);
    }
    if (p.render_resolution && $('tex_render_resolution')) {
      $('tex_render_resolution').value = String(p.render_resolution);
    }
  }

  $('tex_mode').addEventListener('change', () => {
    const mode = $('tex_mode').value;
    syncTexModeButtons(mode);
    toggleTexConditionals();
    syncContextualStagesWithActiveModel();
    if (['rebake_def', 'rediffuse_tex'].includes(mode)) {
      syncResolutionFromCachedTexJob($('tex_source_job_id')?.value);
    }
  });
  $('tex_source_job_id')?.addEventListener('change', (e) => {
    if (['rebake_def', 'rediffuse_tex'].includes($('tex_mode').value)) {
      syncResolutionFromCachedTexJob(e.target.value);
    }
  });
  document.querySelectorAll('#texModeSeg [data-texmode]').forEach(b => {
    b.addEventListener('click', () => {
      const mode = b.dataset.texmode;
      $('tex_mode').value = mode;
      syncTexModeButtons(mode);
      if (mode === 'rebake_def' && state.bootstrap?.presets_tex?.tex_rebake_def) {
        selectTexPreset('tex_rebake_def', false);
        $('tex_mode').value = 'rebake_def';
      } else if (mode === 'rediffuse_tex' && state.bootstrap?.presets_tex?.tex_rediffuse) {
        selectTexPreset('tex_rediffuse', false);
        $('tex_mode').value = 'rediffuse_tex';
      } else if (mode === 'full') {
        const restoreKey = state.lastFullTexPreset || 'tex_balanced_2k';
        if (state.bootstrap?.presets_tex?.[restoreKey]) {
          selectTexPreset(restoreKey, false);
        }
        $('tex_mode').value = 'full';
      }
      toggleTexConditionals();
      syncContextualStagesWithActiveModel();
      if (['rebake_def', 'rediffuse_tex'].includes(mode)) {
        syncResolutionFromCachedTexJob($('tex_source_job_id')?.value);
      }
    });
  });

  $('camInspectSelect')?.addEventListener('change', (e) => {
    const val = e.target.value;
    if (val) {
      state.activeCamPreset = val;
      state.viewer.setCameraPreset(val);
      e.target.value = '';
    }
  });

  // Lightbox controls
  $('lightboxClose')?.addEventListener('click', closeImgLightbox);
  $('imgLightboxModal')?.addEventListener('click', (e) => {
    if (e.target === $('imgLightboxModal')) closeImgLightbox();
  });
  $('lightboxPrev')?.addEventListener('click', () => stepImgLightbox(-1));
  $('lightboxNext')?.addEventListener('click', () => stepImgLightbox(1));
  $('lightboxZoomBtn')?.addEventListener('click', toggleImgLightboxZoom);
  $('lightboxImg')?.addEventListener('click', toggleImgLightboxZoom);
  window.addEventListener('keydown', (e) => {
    if ($('imgLightboxModal')?.classList.contains('hidden')) return;
    if (e.key === 'Escape') closeImgLightbox();
    else if (e.key === 'ArrowLeft') stepImgLightbox(-1);
    else if (e.key === 'ArrowRight') stepImgLightbox(1);
  });

  // Refine stage controls
  document.querySelectorAll('#refineModeCards [data-refinemode]').forEach(b => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#refineModeCards [data-refinemode]').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      state.refineMode = b.dataset.refinemode;
      syncContextualStagesWithActiveModel();
    });
  });
  document.querySelectorAll('#refinePolyPills [data-poly]').forEach(b => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#refinePolyPills [data-poly]').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      if (b.dataset.poly === 'raw') {
        state.refineRawFmc = true;
      } else {
        state.refineRawFmc = false;
        $('refineCustomFaces').value = Number(b.dataset.poly);
      }
    });
  });
  $('refineCustomFaces').addEventListener('input', () => {
    state.refineRawFmc = false;
    document.querySelectorAll('#refinePolyPills [data-poly]').forEach(x => {
      x.classList.toggle('active', x.dataset.poly === $('refineCustomFaces').value);
    });
  });

  // Seeds
  $('geoRandSeed').addEventListener('click', () => {
    const s = Math.floor(Math.random() * 2147483647);
    $('geo_seed').value = s;
    $('geo_coarse_seed').value = s;
    $('geo_detail_seed').value = s;
  });
  $('texRandSeed').addEventListener('click', () => {
    $('tex_seed').value = Math.floor(Math.random() * 2147483647);
  });

  // Dropzones
  setupImageDropzone('geoDropzone', 'geoFileInput', 'geoImgPreview', 'geoDropHint', 'geoImgMeta', (info) => {
    state.geoImagePath = info.path;
    state.geoImageUrl = info.url;
    $('btnClearGeoImg').classList.remove('hidden');
    const needRmbg = (info.has_transparency === false)
      ? true
      : (info.has_alpha === false ? true : !info.filename.toLowerCase().includes('rgba'));
    $('geo_remove_background').checked = needRmbg;
  });
  $('btnClearGeoImg').addEventListener('click', (e) => {
    e.stopPropagation();
    state.geoImagePath = '';
    state.geoImageUrl = '';
    $('geoImgPreview').classList.add('hidden');
    $('geoImgMeta').classList.add('hidden');
    $('geoDropHint').classList.remove('hidden');
    $('btnClearGeoImg').classList.add('hidden');
  });

  setupImageDropzone('texDropzone', 'texFileInput', 'texImgPreview', 'texDropHint', 'texImgMeta', (info) => {
    state.texImagePath = info.path;
    state.texImageUrl = info.url;
    state.texCustomImgUploaded = true;
    const needRmbg = (info.has_transparency === false)
      ? true
      : (info.has_alpha === false ? true : !info.filename.toLowerCase().includes('rgba'));
    if ($('tex_remove_background')) $('tex_remove_background').checked = needRmbg;
  });

  // UltraTex FLUX.2 Dropzones (Front + 3 optional Turnaround sides) & controls
  setupImageDropzone('utDropzoneFront', 'utFileInputFront', 'utImgPreviewFront', 'utDropHintFront', 'utImgMetaFront', (info) => {
    state.utFrontPath = info.path;
    state.utFrontUrl = info.url;
    state.utCustomImgUploaded = true;
    const needRmbg = (info.has_transparency === false)
      ? true
      : (info.has_alpha === false ? true : !info.filename.toLowerCase().includes('rgba'));
    if ($('ut_remove_background')) $('ut_remove_background').checked = needRmbg;
  });

  [
    ['utDzRight', 'utInputRight', 'utPrevRight', 'utHintRight', 0],
    ['utDzBack', 'utInputBack', 'utPrevBack', 'utHintBack', 1],
    ['utDzLeft', 'utInputLeft', 'utPrevLeft', 'utHintLeft', 2],
  ].forEach(([dzId, inId, imgId, hintId, sideIdx]) => {
    const dz = $(dzId);
    const inp = $(inId);
    if (!dz || !inp) return;
    dz.addEventListener('click', () => inp.click());
    const onFile = async (f) => {
      if (!f) return;
      try {
        const info = await uploadOne(f);
        state.utSidePaths[sideIdx] = info.path;
        $(imgId).src = info.url;
        $(imgId).classList.remove('hidden');
        $(hintId).classList.add('hidden');
      } catch (e) { toast(e.message, 'err'); }
    };
    inp.addEventListener('change', () => onFile(inp.files?.[0]));
    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', (e) => { e.preventDefault(); dz.classList.remove('dragover'); onFile(e.dataTransfer?.files?.[0]); });
  });

  document.querySelectorAll('#utSidesSeg [data-utsides]').forEach(b => {
    b.addEventListener('click', () => {
      state.utSides = Number(b.dataset.utsides) || 1;
      document.querySelectorAll('#utSidesSeg [data-utsides]').forEach(x => x.classList.toggle('active', x === b));
      $('utTurnaroundGrid')?.classList.toggle('hidden', state.utSides !== 4);
    });
  });

  $('utRandSeed')?.addEventListener('click', () => {
    $('ut_seed').value = Math.floor(Math.random() * 2147483647);
  });
  $('btnUtUseModelImg')?.addEventListener('click', () => {
    state.utCustomImgUploaded = false;
    syncContextualStagesWithActiveModel();
    toast('Подставлен референс активной модели в UltraTex', 'ok');
  });
  $('btnUtPickMesh')?.addEventListener('click', () => $('utMeshInput')?.click());
  $('utMeshInput')?.addEventListener('change', async () => {
    const f = $('utMeshInput').files?.[0];
    if (!f) return;
    const info = await uploadOne(f);
    state.utMeshPath = info.path;
    state.utSourceJobId = '';
    state.utCustomMeshUploaded = true;
    $('utActiveMeshCard').innerHTML = `
      <div class="tmc-body">
        <div class="tmc-title">📄 ${escHtml(info.filename)}</div>
        <div class="tmc-meta">Внешний 3D-меш · <button type="button" class="btn-link" id="btnResetUtMesh">Вернуть авто-меш</button></div>
      </div>`;
    $('btnResetUtMesh')?.addEventListener('click', () => {
      state.utCustomMeshUploaded = false;
      syncContextualStagesWithActiveModel();
    });
    $('utHighPolyGuard')?.classList.add('hidden');
    toast(`Загружен свой меш для UltraTex: ${info.filename}`, 'ok');
  });

  window.addEventListener('paste', async (e) => {
    const item = Array.from(e.clipboardData?.items || []).find(x => x.type.startsWith('image/'));
    if (!item) return;
    const file = item.getAsFile();
    if (!file) return;
    const info = await uploadOne(file);
    const needRmbg = (info.has_transparency === false)
      ? true
      : (info.has_alpha === false ? true : !info.filename.toLowerCase().includes('rgba'));
    if (state.stage === 'ultratex') {
      state.utFrontPath = info.path;
      state.utFrontUrl = info.url;
      state.utCustomImgUploaded = true;
      if ($('ut_remove_background')) $('ut_remove_background').checked = needRmbg;
      showDropPreview('utImgPreviewFront', 'utDropHintFront', 'utImgMetaFront', info.url, info.filename, info.size);
    } else if (state.stage === 'texture') {
      state.texImagePath = info.path;
      state.texImageUrl = info.url;
      state.texCustomImgUploaded = true;
      if ($('tex_remove_background')) $('tex_remove_background').checked = needRmbg;
      showDropPreview('texImgPreview', 'texDropHint', 'texImgMeta', info.url, info.filename, info.size);
    } else {
      state.geoImagePath = info.path;
      state.geoImageUrl = info.url;
      $('geo_remove_background').checked = needRmbg;
      $('btnClearGeoImg').classList.remove('hidden');
      showDropPreview('geoImgPreview', 'geoDropHint', 'geoImgMeta', info.url, info.filename, info.size);
      switchStage('create');
    }
    toast('Изображение вставлено из буфера', 'ok');
  });

  const vWrap = document.querySelector('.viewer-wrap');
  vWrap.addEventListener('dragover', (e) => e.preventDefault());
  vWrap.addEventListener('drop', async (e) => {
    e.preventDefault();
    const file = e.dataTransfer?.files?.[0];
    if (file && /\.(glb|gltf|obj|ply)$/i.test(file.name)) {
      const blobUrl = URL.createObjectURL(file);
      await loadPrimaryMesh(blobUrl, file.name, null, file.name);
      toast(`Открыт локальный файл: ${file.name}`, 'ok');
    }
  });

  $('btnTexPickMesh').addEventListener('click', () => $('texMeshInput').click());
  $('texMeshInput').addEventListener('change', async () => {
    const f = $('texMeshInput').files?.[0];
    if (!f) return;
    const info = await uploadOne(f);
    state.texMeshPath = info.path;
    state.texSourceJobId = '';
    state.texCustomMeshUploaded = true;
    $('tex_mesh_path').value = info.path;
    $('texSceneVsTargetHint')?.classList.add('hidden');
    $('texActiveMeshCard').innerHTML = `
      <div class="tmc-body">
        <div class="tmc-title">📄 ${escHtml(info.filename)}</div>
        <div class="tmc-meta">Внешний 3D-меш · <button type="button" class="btn-link" id="btnResetCustomMesh">Вернуть авто-меш</button></div>
      </div>`;
    $('btnResetCustomMesh')?.addEventListener('click', () => {
      state.texCustomMeshUploaded = false;
      syncContextualStagesWithActiveModel();
    });
    $('texHighPolyGuard').classList.add('hidden');
    toast(`Загружен свой меш: ${info.filename}`, 'ok');
  });

  $('btnTexUseLastGeoImg').addEventListener('click', () => {
    state.texCustomImgUploaded = false;
    syncContextualStagesWithActiveModel();
    toast('Подставлен референс активной модели', 'ok');
  });
  $('btnTexUseLastGeoMesh').addEventListener('click', () => {
    state.texCustomMeshUploaded = false;
    syncContextualStagesWithActiveModel();
    toast('Подставлен меш активной модели', 'ok');
  });

  // Sync Stage 1 Create -> Texture / UltraTex quick jump & High-Poly checkboxes
  $('btnGoTextureStage')?.addEventListener('click', () => switchStage('texture'));
  $('btnGoUltraTexStage')?.addEventListener('click', () => switchStage('ultratex'));
  $('geoChainMethod1Normal')?.addEventListener('change', (e) => {
    if ($('tex_bake_normal_from_highpoly')) $('tex_bake_normal_from_highpoly').checked = e.target.checked;
  });
  $('geoChainMethod2Highpoly')?.addEventListener('change', (e) => {
    if ($('tex_export_highpoly_pbr')) $('tex_export_highpoly_pbr').checked = e.target.checked;
  });
  $('tex_bake_normal_from_highpoly')?.addEventListener('change', (e) => {
    if ($('geoChainMethod1Normal')) $('geoChainMethod1Normal').checked = e.target.checked;
  });
  $('tex_export_highpoly_pbr')?.addEventListener('change', (e) => {
    if ($('geoChainMethod2Highpoly')) $('geoChainMethod2Highpoly').checked = e.target.checked;
  });

  // Primary Run CTAs
  $('btnRunGeo').addEventListener('click', runGeo);
  $('btnRunRefine').addEventListener('click', runRefineStage);
  $('btnRunTex').addEventListener('click', runTex);
  $('btnRunUltraTex')?.addEventListener('click', runUltraTex);
  $('ut_uv_resolution')?.addEventListener('change', syncUltraTexCtaLabel);
  $('btnRunBatch').addEventListener('click', runBatchPresets);
  $('btnEnhanceExistingPbr')?.addEventListener('click', async () => {
    const jid = $('btnEnhanceExistingPbr')?.dataset?.texJobId;
    if (!jid) return;
    const wantNorm = $('tex_bake_normal_from_highpoly')?.checked ?? true;
    const wantHp = $('tex_export_highpoly_pbr')?.checked ?? true;
    try {
      setBusyUI(true, 'Запекание 4K Normal + High-Poly PBR...');
      await api('/api/tex/enhance_highpoly', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          job_id: jid,
          bake_normal: wantNorm || !wantHp,
          transfer_highpoly: wantHp || (!wantNorm && !wantHp),
        }),
      });
      toast('Запущено восстановление High-Poly деталей!', 'info');
    } catch (e) {
      setBusyUI(false, 'Ошибка');
      toast(e.message, 'err');
    }
  });
  $('unbakePresetSelect')?.addEventListener('change', () => syncUnbakePresetUI('unbakePresetSelect', 'unbakePresetHint', 'btnUnbakeRelief'));
  $('utUnbakePresetSelect')?.addEventListener('change', () => syncUnbakePresetUI('utUnbakePresetSelect', 'utUnbakePresetHint', 'btnUtUnbakeRelief'));
  $('btnUnbakeRelief')?.addEventListener('click', (e) => runUnbakeRelief(e.currentTarget?.dataset?.texJobId, $('unbakePresetSelect')?.value));
  $('btnUtUnbakeRelief')?.addEventListener('click', (e) => runUnbakeRelief(e.currentTarget?.dataset?.texJobId, $('utUnbakePresetSelect')?.value));
  $('cumeshPostPreset')?.addEventListener('change', (e) => applyPostprocessPreset(e.target.value));
  $('cumeshPostMode')?.addEventListener('change', (e) => {
    const m = e.target.value;
    $('cumeshTaubinWrap')?.classList.toggle('hidden', m !== 'repair');
    $('cumeshDcWrap')?.classList.toggle('hidden', m !== 'remesh_dc');
  });
  $('btnRunCuMeshPost')?.addEventListener('click', runCuMeshPostprocess);
  if ($('cumeshPostPreset')) applyPostprocessPreset($('cumeshPostPreset').value);

  $('btnUnload').addEventListener('click', async () => {
    try { await api('/api/worker/unload', { method: 'POST' }); toast('VRAM очищена', 'ok'); }
    catch (e) { toast(e.message, 'err'); }
  });
  $('btnStop').addEventListener('click', async () => {
    state.chainedNextAction = null;
    try { await api('/api/worker/stop', { method: 'POST' }); setBusyUI(false, 'Остановлено'); toast('Воркер остановлен', 'info'); }
    catch (e) { toast(e.message, 'err'); }
  });

  // Viewer HUD controls
  document.querySelectorAll('[data-viewmode]').forEach(b => {
    b.addEventListener('click', () => {
      document.querySelectorAll('[data-viewmode]').forEach(x => x.classList.remove('active-pill'));
      b.classList.add('active-pill');
      const mode = b.dataset.viewmode;
      state.activeViewMode = mode;
      $('matcapVariant').classList.toggle('hidden', mode !== 'matcap');
      state.viewer.setMode(mode);
      updateUVWarningHUD();
    });
  });
  $('matcapVariant').addEventListener('change', (e) => state.viewer.setMatcap(e.target.value));
  function syncSlider(id, val, suffix = '') {
    const el = $(id);
    if (!el || val === undefined || val === null) return;
    el.value = val;
    const ro = $(`val_${id}`);
    if (ro) ro.textContent = `${el.value}${suffix}`;
  }

  document.querySelectorAll('[data-cam]').forEach(b => {
    b.addEventListener('click', () => {
      const camKey = b.dataset.cam;
      state.activeCamPreset = camKey;
      state.viewer.setCameraPreset(camKey);
      // Compensate key-light azimuth for opposite-side sculptural portrait bust framing
      if (state.activeLookKey === 'sculpt_ref') {
        const az = camKey === 'portrait' ? 285 : 0;
        state.viewer.setLightAzimuth(az);
        syncSlider('lightAzimuthSlider', az, '°');
      }
    });
  });
  $('btnResetCam').addEventListener('click', () => {
    state.activeCamPreset = '3/4';
    state.viewer.resetCamera();
    if (state.activeLookKey === 'sculpt_ref') {
      state.viewer.setLightAzimuth(0);
      syncSlider('lightAzimuthSlider', 0, '°');
    }
  });
  $('btnToggleGrid').addEventListener('click', () => {
    $('btnToggleGrid').classList.toggle('active-pill', state.viewer.toggleGrid());
  });
  $('btnToggleRotate').addEventListener('click', () => {
    $('btnToggleRotate').classList.toggle('active-pill', state.viewer.toggleRotate());
  });
  $('chkDoubleSide').addEventListener('change', (e) => state.viewer.setDoubleSide(e.target.checked));
  const LIGHT_SCHEME_SLIDERS = {
    studio:     { env: 'softbox',   el: 42, key: 2.42, fill: 0.74, rim: 0.98 },
    sculpt_ref: { env: 'softbox',   el: 38, key: 2.80, fill: 0.24, rim: 0.48 },
    rim:        { env: 'rim_drama', el: 40, key: 1.95, fill: 0.38, rim: 2.85 },
    warm:       { env: 'atelier',   el: 42, key: 2.35, fill: 0.75, rim: 1.30 },
    neutral:    { env: 'neutral',   el: 45, key: 1.20, fill: 0.95, rim: 0.40 },
    flat:       { env: 'neutral',   el: 45, key: 0.40, fill: 0.40, rim: 0.15 },
  };
  $('lightPreset').addEventListener('change', (e) => {
    const scheme = e.target.value;
    state.viewer.setLighting(scheme);
    const s = LIGHT_SCHEME_SLIDERS[scheme];
    if (s) {
      if ($('envMapSelect')) $('envMapSelect').value = s.env;
      syncSlider('keyElevationSlider', s.el, '°');
      syncSlider('keyIntensitySlider', s.key);
      syncSlider('fillIntensitySlider', s.fill);
      syncSlider('rimIntensitySlider', s.rim);
    }
  });
  $('envMapSelect').addEventListener('change', (e) => state.viewer.setEnvMap(e.target.value));
  $('bgPreset').addEventListener('change', (e) => state.viewer.setBackground(e.target.value));
  $('toneMappingSelect').addEventListener('change', (e) => state.viewer.setToneMapping(e.target.value));
  $('btnLightPopover').addEventListener('click', () => {
    const ws = $('studioWorkspace');
    const isCollapsed = ws.classList.contains('right-collapsed');
    const isLightOpen = !$('rightPaneLighting').classList.contains('hidden');
    if (isCollapsed) {
      ws.classList.remove('right-collapsed');
      $('btnToggleRightRail').classList.add('active-pill');
      setRightDockTab('lighting');
      requestAnimationFrame(() => state.viewer?.resize());
    } else if (!isLightOpen) {
      setRightDockTab('lighting');
    } else {
      setRightDockTab('assets');
    }
  });
  $('exposureSlider').addEventListener('input', (e) => state.viewer.setExposure(e.target.value));
  $('envIntensitySlider').addEventListener('input', (e) => state.viewer.setEnvIntensity(e.target.value));
  $('lightAzimuthSlider').addEventListener('input', (e) => state.viewer.setLightAzimuth(e.target.value));
  $('keyElevationSlider').addEventListener('input', (e) => state.viewer.setKeyElevation(e.target.value));
  $('keyIntensitySlider').addEventListener('input', (e) => state.viewer.setKeyIntensity(e.target.value));
  $('fillIntensitySlider').addEventListener('input', (e) => state.viewer.setFillIntensity(e.target.value));
  $('rimIntensitySlider').addEventListener('input', (e) => state.viewer.setRimIntensity(e.target.value));
  $('chkShadows').addEventListener('change', (e) => state.viewer.setShadowsEnabled(e.target.checked));
  $('shadowSoftnessSlider').addEventListener('input', (e) => state.viewer.setShadowSoftness(e.target.value));
  $('chkAOEnabled').addEventListener('change', (e) => state.viewer.setAOEnabled(e.target.checked));
  $('aoIntensitySlider').addEventListener('input', (e) => state.viewer.setAOIntensity(e.target.value));
  $('aoRadiusSlider').addEventListener('input', (e) => state.viewer.setAORadius(e.target.value));
  $('cavitySlider').addEventListener('input', (e) => state.viewer.setCavity(e.target.value));
  $('clayPresetSelect').addEventListener('change', (e) => {
    const presetKey = e.target.value;
    state.viewer.setClayPreset(presetKey);
    const cp = CLAY_PRESETS[presetKey];
    if (cp) {
      $('clayColorPicker').value = cp.color;
      syncSlider('clayRoughnessSlider', cp.roughness);
      syncSlider('claySheenSlider', cp.sheen);
    }
  });
  $('clayColorPicker').addEventListener('input', (e) => state.viewer.setClayColor(e.target.value));
  $('clayRoughnessSlider').addEventListener('input', (e) => state.viewer.setClayRoughness(e.target.value));
  $('claySheenSlider').addEventListener('input', (e) => state.viewer.setClaySheen(e.target.value));
  $('fovSlider').addEventListener('input', (e) => state.viewer.setFov(e.target.value));

  function activateLookPresetUI(lookKey) {
    const look = state.viewer.applyStudioLook(lookKey);
    state.activeLookKey = lookKey;
    document.querySelectorAll('#studioLookPills [data-look]').forEach(b => b.classList.toggle('active', b.dataset.look === lookKey));
    const newMode = state.viewer.mode;
    state.activeViewMode = newMode;
    document.querySelectorAll('[data-viewmode]').forEach(x => x.classList.toggle('active-pill', x.dataset.viewmode === newMode));
    $('matcapVariant').classList.toggle('hidden', newMode !== 'matcap');
    $('btnLookSculptRef').classList.toggle('active-pill', lookKey === 'sculpt_ref');

    // Sync every control & numeric readout in "Свет & Шейдер" 1:1 with WebGL state!
    if ($('bgPreset') && look.background) $('bgPreset').value = look.background;
    if ($('lightPreset') && look.lighting) $('lightPreset').value = look.lighting;
    if ($('envMapSelect') && look.envMap) $('envMapSelect').value = look.envMap;
    if ($('toneMappingSelect') && look.toneMapping) $('toneMappingSelect').value = look.toneMapping;
    if (look.clayPreset && CLAY_PRESETS[look.clayPreset]) {
      const cp = CLAY_PRESETS[look.clayPreset];
      if ($('clayPresetSelect')) $('clayPresetSelect').value = look.clayPreset;
      if ($('clayColorPicker')) $('clayColorPicker').value = cp.color;
      syncSlider('clayRoughnessSlider', cp.roughness);
      syncSlider('claySheenSlider', cp.sheen);
    }
    const effectiveAz = (lookKey === 'sculpt_ref' && state.activeCamPreset === 'portrait') ? 285 : (look.lightAzimuth ?? 0);
    if (effectiveAz !== (look.lightAzimuth ?? 0)) {
      state.viewer.setLightAzimuth(effectiveAz);
    }
    syncSlider('lightAzimuthSlider', effectiveAz, '°');
    syncSlider('keyElevationSlider', look.keyElevation, '°');
    syncSlider('keyIntensitySlider', look.keyIntensity);
    syncSlider('fillIntensitySlider', look.fillIntensity);
    syncSlider('rimIntensitySlider', look.rimIntensity);
    syncSlider('shadowSoftnessSlider', look.shadowSoftness);
    syncSlider('envIntensitySlider', look.envIntensity);
    syncSlider('exposureSlider', look.exposure);
    syncSlider('aoIntensitySlider', look.aoIntensity);
    syncSlider('aoRadiusSlider', look.aoRadius);
    syncSlider('cavitySlider', look.cavity);
    if ($('chkAOEnabled')) $('chkAOEnabled').checked = Boolean(look.aoEnabled);
    if ($('chkShadows')) $('chkShadows').checked = Boolean(look.shadowsEnabled);
    updateUVWarningHUD();
  }
  $('btnLookSculptRef').addEventListener('click', () => {
    const isRef = $('btnLookSculptRef').classList.contains('active-pill');
    activateLookPresetUI(isRef ? 'tripo_pbr' : 'sculpt_ref');
  });
  document.querySelectorAll('#studioLookPills [data-look]').forEach(b => {
    b.addEventListener('click', () => activateLookPresetUI(b.dataset.look));
  });

  // Stage Pipeline Dock slots
  document.querySelectorAll('#meshSlotSwitch [data-slot]').forEach(b => {
    b.addEventListener('click', () => switchMeshSlot(b.dataset.slot));
  });
  $('vbarVersionSelect').addEventListener('change', (e) => {
    const val = e.target.value;
    if (val.startsWith('slot:')) {
      switchMeshSlot(val.slice(5));
      return;
    }
    const j = findJobById(val);
    if (j) openJob(j, state.currentModel, null);
  });
  $('btnOpenActiveInspector').addEventListener('click', () => {
    if (state.currentModel) openModelInspector(state.currentModel, state.currentJob?.job_id);
    else toast('Сначала выберите модель', 'info');
  });
  $('vbarCompareBSelect').addEventListener('change', async (e) => {
    const val = e.target.value;
    if (!val) {
      state.compareB = null;
      await loadSecondaryComparison();
      return;
    }
    if (val.startsWith('url:')) {
      const directUrl = val.slice(4);
      const labelTxt = e.target.selectedOptions?.[0]?.textContent || 'Сравнение';
      state.compareB = { url: directUrl, label: labelTxt };
      await loadSecondaryComparison();
      return;
    }
    const j = findJobById(val);
    const url = j?.urls?.textured_normal_glb || j?.urls?.textured_glb || j?.urls?.detail_glb || j?.urls?.coarse_glb || j?.urls?.primary_mesh;
    if (url) {
      state.compareB = { url, label: `${j.title || j.job_id}` };
      await loadSecondaryComparison();
    }
  });
  $('btnSplitCompare').addEventListener('click', toggleSplitCompare);
  $('btnSave3DPreview').addEventListener('click', saveCurrent3DPreview);
  $('btnOpenJobFolder').addEventListener('click', async () => {
    const p = state.currentJob ? (state.currentJob.folder_path || '') : '';
    await api('/api/open_folder', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: p }) });
  });

  $('btnClearLog').addEventListener('click', () => { $('dtab-logs').innerHTML = ''; });
  $('btnClearSysLog').addEventListener('click', () => { $('sysLogBox').textContent = ''; });
  $('btnRefreshJobs').addEventListener('click', async () => {
    await Promise.all([refreshJobs(), refreshModelsData()]);
    renderRightAssetRail();
  });
  $('btnCopyRepro').addEventListener('click', async () => {
    await navigator.clipboard.writeText($('reproBox').textContent);
    toast('Код скопирован', 'ok');
  });

  // Full Library Page controls
  $('btnLibOpenRoot').addEventListener('click', () => api('/api/open_folder', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) }));
  $('btnLibCreateProject').addEventListener('click', async () => {
    const name = $('libNewProjectName').value.trim();
    if (!name) return;
    const res = await api('/api/library/projects', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) });
    $('libNewProjectName').value = '';
    state.projects = res.projects;
    state.libProject = res.project.slug;
    renderProjectsList();
    renderRightAssetRail();
    refreshLibrary();
    toast(`Папка проекта создана: ${res.project.slug}`, 'ok');
  });
  $('btnLibReindex').addEventListener('click', async () => {
    const r = await api('/api/library/reindex', { method: 'POST' });
    toast(`Переиндексировано: ${r.index?.total_items ?? 0} запусков`, 'ok');
    await Promise.all([refreshLibrary(), refreshModelsData()]);
    renderRightAssetRail();
  });
  $('btnLibRenderMissingThumbs').addEventListener('click', async () => {
    try {
      const r = await api('/api/library/render_missing_thumbs', { method: 'POST' });
      toast((r.started || (r.queued ?? 0) > 0) ? `Рендер превью запущен (${r.queued})...` : 'Все 3D-превью уже готовы!', 'ok');
      setTimeout(async () => { await refreshModelsData(); renderRightAssetRail(); refreshLibrary(); }, 4000);
    } catch (e) { toast(e.message, 'err'); }
  });
  document.querySelectorAll('#libViewToggle [data-libview]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#libViewToggle [data-libview]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.libViewMode = btn.dataset.libview;
      refreshLibrary();
    });
  });
  ['libSearch', 'libFilterKind', 'libFilterPreset', 'libSort', 'libFavOnly'].forEach(id => {
    $(id).addEventListener(id === 'libSearch' ? 'input' : 'change', refreshLibrary);
  });

  // Modals
  $('btnEditCancel').addEventListener('click', () => $('libEditModal').classList.add('hidden'));
  $('btnEditSave').addEventListener('click', async () => {
    const id = $('editJobId').value;
    await api(`/api/library/items/${id}`, {
      method: 'PATCH', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title: $('editTitle').value,
        project: $('editProject').value,
        tags: $('editTags').value,
        notes: $('editNotes').value,
      }),
    });
    $('libEditModal').classList.add('hidden');
    toast('Сохранено', 'ok');
    await Promise.all([refreshLibrary(), refreshJobs(), refreshModelsData()]);
    renderRightAssetRail();
  });

  $('inspCloseBtn').addEventListener('click', () => $('modelInspectorModal').classList.add('hidden'));
  $('modelInspectorModal').addEventListener('click', (e) => {
    if (e.target === $('modelInspectorModal')) $('modelInspectorModal').classList.add('hidden');
  });
  $('inspOpenBest3D').addEventListener('click', () => {
    if (!state.inspectorModel) return;
    $('modelInspectorModal').classList.add('hidden');
    switchWorkspace('studio');
    openUnifiedModel(state.inspectorModel);
  });

  $('btnAgentModal').addEventListener('click', async () => {
    await loadAgentInfo();
    $('agentApiModal').classList.remove('hidden');
  });
  $('agentModalClose').addEventListener('click', () => $('agentApiModal').classList.add('hidden'));
  $('agentApiModal').addEventListener('click', (e) => {
    if (e.target === $('agentApiModal')) $('agentApiModal').classList.add('hidden');
  });

  // System & Audit
  $('btnSaveSettings').addEventListener('click', saveSettings);
  $('btnSaveModelsDir').addEventListener('click', saveSettings);
  $('btnCheckEnv').addEventListener('click', async () => {
    try { await api('/api/tools/check_env', { method: 'POST' }); toast('Проверка окружения запущена'); }
    catch (e) { toast(e.message, 'err'); }
  });
  $('btnBenchAttn').addEventListener('click', async () => {
    try { await api('/api/tools/benchmark', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ save: true }) }); toast('Бенчмарк запущен (~15-30с)'); }
    catch (e) { toast(e.message, 'err'); }
  });
  $('btnApplyFlashSet').addEventListener('click', async () => {
    const dit = $('quickSetDit').value;
    const vae = $('quickSetVae').value;
    try {
      await api('/api/tools/benchmark', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ set_backends: [dit, vae] }) });
      toast(`Профиль ${dit}/${vae} записывается...`, 'ok');
    } catch (e) { toast(e.message, 'err'); }
  });
  $('btnHfLogin').addEventListener('click', async () => {
    const tok = $('hfTokenInput').value.trim();
    if (!tok) return toast('Введите HF токен', 'err');
    try {
      await api('/api/hf/login', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ token: tok }) });
      $('hfTokenInput').value = '';
      updateHfBadge(true);
      toast('Hugging Face подключён', 'ok');
    } catch (e) { toast(e.message, 'err'); }
  });

  $('auditSearch').addEventListener('input', () => renderAuditTable(state.bootstrap.hidden_audit, $('auditSearch').value, $('auditStatusFilter').value));
  $('auditStatusFilter').addEventListener('change', () => renderAuditTable(state.bootstrap.hidden_audit, $('auditSearch').value, $('auditStatusFilter').value));
  $('btnLoadAgentsMd').addEventListener('click', async () => {
    $('agentsMdWrap').classList.remove('hidden');
    try {
      const res = await fetch('/api/agents.md');
      $('agentsMdBox').textContent = res.ok ? await res.text() : 'README_AGENTS.md недоступен.';
    } catch (e) { $('agentsMdBox').textContent = `Ошибка: ${e.message}`; }
  });
  $('btnCloseAgentsMd').addEventListener('click', () => $('agentsMdWrap').classList.add('hidden'));
  $('btnCopyAgentCurl').addEventListener('click', async () => {
    await navigator.clipboard.writeText(buildCurlSnippet());
    toast('curl скопирован', 'ok');
  });
  $('btnCopyAgentPy').addEventListener('click', async () => {
    await navigator.clipboard.writeText(buildPythonSnippet());
    toast('Python скопирован', 'ok');
  });

  setInterval(pollStatus, 3000);
}

async function uploadOne(file) {
  const fd = new FormData();
  fd.append('file', file);
  return api('/api/upload', { method: 'POST', body: fd });
}

function showDropPreview(imgId, hintId, metaId, url, name, size) {
  const img = $(imgId);
  img.src = url;
  img.classList.remove('hidden');
  $(hintId).classList.add('hidden');
  const meta = $(metaId);
  meta.textContent = size ? `${name} (${(size / 1024).toFixed(0)} KB)` : name;
  meta.classList.remove('hidden');
}

function setupImageDropzone(zoneId, inputId, imgId, hintId, metaId, onUploaded) {
  const zone = $(zoneId);
  const input = $(inputId);
  zone.addEventListener('click', () => input.click());
  const handle = async (file) => {
    if (!file) return;
    try {
      const info = await uploadOne(file);
      showDropPreview(imgId, hintId, metaId, info.url, info.filename, info.size);
      onUploaded(info);
    } catch (e) { toast(e.message, 'err'); }
  };
  input.addEventListener('change', () => handle(input.files?.[0]));
  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('dragover');
    handle(e.dataTransfer?.files?.[0]);
  });
}

// ==================== RUN ACTIONS (CREATE, RETOPO, PBR & AUTO-CHAIN!) ====================
async function runGeo() {
  const params = readGeoParams();
  if (!['redecode', 'detail_from_coarse', 'detail_from_coarse_latents'].includes(params.mode) && !state.geoImagePath) {
    return toast('Перетащите входное изображение или выберите пример!', 'err');
  }
  const proj = $('geo_project').value.trim() || 'default';
  const titleTxt = $('geo_title').value.trim();
  const autoPbr = Boolean($('geoAutoChainPbr')?.checked) && params.mode === 'full';

  if (autoPbr) {
    const texPresetKey = $('geoAutoTexPreset')?.value || 'tex_supertex_4k';
    const presetDefaults = state.bootstrap?.presets_tex?.[texPresetKey]?.params || {};
    const wantNorm = Boolean($('geoChainMethod1Normal')?.checked ?? true);
    const mergedTexParams = {
      ...(state.bootstrap?.defaults_tex || {}),
      ...presetDefaults,
      mode: 'full',
      remove_background: Boolean(params.remove_background),
      bake_normal_from_highpoly: wantNorm,
      bake_ao_cavity: wantNorm,
      export_highpoly_pbr: Boolean($('geoChainMethod2Highpoly')?.checked ?? false),
    };
    state.bufferedJobEvents = [];
    state.chainedNextAction = {
      type: 'auto_pbr_after_geo',
      awaitingPostResponse: true,
      expectedJobId: '',
      texParams: mergedTexParams,
      texPreset: texPresetKey,
      imagePath: state.geoImagePath,
      project: proj,
      title: titleTxt ? `${titleTxt} — PBR` : '',
    };
  }

  try {
    setBusyUI(true, autoPbr ? 'Шаг 1: Генерация 3D (далее авто-PBR)...' : 'Запуск генерации 3D...');
    const res = await api('/api/geo/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_path: state.geoImagePath,
        project: proj,
        title: titleTxt,
        preset: $('geoPreset').value,
        params,
      }),
    });
    if (autoPbr && state.chainedNextAction?.type === 'auto_pbr_after_geo') {
      state.chainedNextAction.expectedJobId = res.job_id || '';
      state.chainedNextAction.awaitingPostResponse = false;
      const queued = state.bufferedJobEvents.splice(0);
      for (const qEv of queued) handleEvent(qEv);
    }
  } catch (e) {
    if (state.chainedNextAction?.type === 'auto_pbr_after_geo') {
      state.chainedNextAction = null;
      const queued = state.bufferedJobEvents.splice(0);
      for (const qEv of queued) handleEvent(qEv);
    }
    setBusyUI(false, 'Ошибка');
    toast(e.message, 'err');
  }
}

async function runRefineStage() {
  const model = state.currentModel;
  const job = state.currentJob;
  const latJob = findBestLatentJob(model, job, state.refineMode === 'redecode');
  if (!latJob) {
    return toast('У выбранной модели нет сохранённых .pt латентов!', 'err');
  }
  const baseParams = readGeoParams();
  const nFaces = Number($('refineCustomFaces').value) || 100000;
  const params = {
    ...baseParams,
    mode: state.refineMode,
    source_job_id: latJob.job_id,
    n_faces: nFaces,
    return_orig_mesh: Boolean(state.refineRawFmc),
    detail_fmc_iso: Number($('refineIsoSlider').value),
    fix: $('refineFixMesh').checked,
    run_intersection_audit: $('refineAuditIntersections').checked,
  };
  const presetName = state.refineMode === 'redecode' && nFaces === 100000 ? 'redecode_for_tex_100k' : '';
  const proj = model?.project || latJob.project || 'default';
  const baseTitle = model?.title || latJob.title || proj;
  try {
    setBusyUI(true, state.refineMode === 'redecode' ? `Ретопо ${fmtFaces(nFaces)}...` : 'Re-anchor Detail...');
    await api('/api/geo/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project: proj,
        title: `${baseTitle} — ${state.refineRawFmc ? 'Raw FMC' : fmtFaces(nFaces)}`,
        source_job_id: latJob.job_id,
        preset: presetName,
        params,
      }),
    });
  } catch (e) {
    setBusyUI(false, 'Ошибка');
    toast(e.message, 'err');
  }
}

async function runUnbakeRelief(texJobId, presetKey = 'unbake_gn_smooth') {
  if (!texJobId) return toast('Нет PBR-запуска с 4K Normal Map', 'err');
  const presets = getUnbakePresets();
  const cfg = presets[presetKey] || {};
  if (presetKey === 'keep_original_sharp' || cfg.enabled === false) {
    return toast('Выбран режим «Не выдавливать» — выберите пресет Unbake в списке выше.', 'info');
  }
  try {
    setBusyUI(true, `Unbake (${presetKey}): выдавливание 4K Normal в 3D...`);
    const res = await api('/api/tex/unbake_relief', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        job_id: texJobId,
        preset: presetKey,
        solver: cfg.solver || 'gn',
        max_levels: cfg.max_levels ?? 2,
        normal_scale: cfg.normal_scale ?? 1.0,
        displacement_weight: cfg.displacement_weight ?? 12.0,
      }),
    });
    await Promise.all([refreshJobs(), refreshModelsData()]);
    if (res.item) {
      const m = findModelForJob(res.item.job_id);
      await openJob(res.item, m);
      const uUrl = res.item.urls?.unbaked_relief_glb;
      if (uUrl) {
        const ub = res.unbake_relief || {};
        await loadPrimaryMesh(uUrl, 'CuMesh Unbake 3D', {
          faces: ub.output_faces || 0,
          vertices: ub.output_vertices || 0,
        });
        state.activeViewMode = 'clay';
        document.querySelectorAll('[data-viewmode]').forEach(x => x.classList.toggle('active-pill', x.dataset.viewmode === 'clay'));
        state.viewer.setMode('clay');
      }
    }
    setBusyUI(false, 'Готово');
    toast(`3D-рельеф готов за ${res.unbake_relief?.total_s ?? '?'} с (${fmtFaces(res.unbake_relief?.output_faces)} △)`, 'ok');
  } catch (e) {
    setBusyUI(false, 'Ошибка');
    toast(e.message, 'err');
  }
}

async function runCuMeshPostprocess() {
  const jid = state.currentJob?.job_id;
  if (!jid) return toast('Выберите 3D-модель справа', 'err');
  const preset = $('cumeshPostPreset')?.value || '';
  const mode = $('cumeshPostMode')?.value || 'kandinsky_qem';
  const target_faces = Number($('cumeshTargetFaces')?.value || 0);
  const taubin_iters = Number($('cumeshTaubinIters')?.value || 0);
  const remesh_resolution = Number($('cumeshDcRes')?.value || 384);
  try {
    const label = mode === 'kandinsky_qem'
      ? 'Kandinsky резкий QEM...'
      : (mode === 'remesh_dc' ? `CuMesh Dual Contouring ${remesh_resolution}³...` : 'CuMesh ремонт и QEM...');
    setBusyUI(true, label);
    const res = await api('/api/mesh/postprocess', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        job_id: jid,
        preset,
        mode,
        target_faces,
        taubin_iters,
        remesh_resolution,
        render_preview: true,
      }),
    });
    await Promise.all([refreshJobs(), refreshModelsData()]);
    if (res.item) {
      const m = findModelForJob(res.item.job_id);
      await openJob(res.item, m);
    }
    setBusyUI(false, 'Готово');
    const pp = res.postprocess || {};
    toast(`Готово (${preset || mode}) за ${pp.total_s ?? '?'} с (${fmtFaces(pp.output?.faces)} △, NM: ${pp.output?.non_manifold_edges ?? 0})`, 'ok');
  } catch (e) {
    setBusyUI(false, 'Ошибка');
    toast(e.message, 'err');
  }
}

async function runTex() {
  const params = readTexParams();
  const model = state.currentModel;
  const job = state.currentJob;
  const proj = $('tex_project').value.trim() || model?.project || job?.project || 'default';
  const titleBase = $('tex_title').value.trim() || (model?.title ? `${model.title} — PBR` : '');

  // Check if Smart Auto-Retopo 100k -> PBR chain should run first!
  const guardVisible = !$('texHighPolyGuard').classList.contains('hidden');
  if (params.mode === 'full' && guardVisible && $('texAutoRetopo100k').checked && !state.texCustomMeshUploaded) {
    const chosenJob = state.texSourceJobId ? findJobById(state.texSourceJobId) : null;
    const latJob = findDetailLatentForChosenMesh(chosenJob, model, job);
    if (latJob) {
      const pendingAction = {
        type: 'tex_after_redecode',
        awaitingPostResponse: true,
        expectedJobId: '',
        texParams: params,
        texPreset: $('texPreset').value,
        imagePath: state.texImagePath,
        project: proj,
        title: titleBase,
      };
      state.bufferedJobEvents = [];
      state.chainedNextAction = pendingAction;
      try {
        setBusyUI(true, 'Шаг 1/2: Авто-ретопо 100k (~10с)...');
        const geoRes = await api('/api/geo/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            project: proj,
            title: `${model?.title || latJob.title} — 100k (под PBR)`,
            source_job_id: latJob.job_id,
            preset: 'redecode_for_tex_100k',
            params: { mode: 'redecode', source_job_id: latJob.job_id, n_faces: 100000 },
          }),
        });
        pendingAction.expectedJobId = geoRes.job_id || '';
        pendingAction.awaitingPostResponse = false;
        const queued = state.bufferedJobEvents.splice(0);
        for (const qEv of queued) handleEvent(qEv);
        toast('Авто-ретопо 100k запущено → далее автоматически стартует PBR!', 'info');
        return;
      } catch (e) {
        state.chainedNextAction = null;
        const queued = state.bufferedJobEvents.splice(0);
        for (const qEv of queued) handleEvent(qEv);
        setBusyUI(false, 'Ошибка');
        return toast(e.message, 'err');
      }
    }
  }

  const meshPath = $('tex_mesh_path').value.trim() || state.texMeshPath;
  if (params.mode === 'full' && !meshPath && !state.texSourceJobId) {
    return toast('Выберите 3D-модель справа или загрузите свой меш!', 'err');
  }
  if (params.mode === 'full' && !state.texImagePath && !state.texSourceJobId) {
    return toast('Загрузите референс цвета!', 'err');
  }
  // Astra fix: for mode === 'full', never let hidden #tex_source_job_id (cached tex job) hijack source_job_id!
  const effectiveSourceJobId = ['rediffuse_tex', 'rebake_def'].includes(params.mode)
    ? (params.source_job_id || $('tex_source_job_id')?.value || '')
    : (state.texSourceJobId || '');
  const cleanParams = { ...params, source_job_id: effectiveSourceJobId };

  if (['rediffuse_tex', 'rebake_def'].includes(params.mode) && !effectiveSourceJobId) {
    return toast('У этой модели ещё нет готового PBR-запуска с кэшем UV!', 'err');
  }

  try {
    setBusyUI(true, params.mode === 'rebake_def' ? 'Перепекание DEF (~10с)...' : 'Генерация PBR-текстуры...');
    await api('/api/tex/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_path: state.texImagePath,
        mesh_path: meshPath,
        source_job_id: effectiveSourceJobId,
        project: proj,
        title: titleBase,
        preset: $('texPreset').value,
        params: cleanParams,
      }),
    });
  } catch (e) {
    setBusyUI(false, 'Ошибка');
    toast(e.message, 'err');
  }
}

async function runUltraTex() {
  const params = readUltraTexParams();
  const model = state.currentModel;
  const job = state.currentJob;
  const proj = $('ut_project')?.value.trim() || model?.project || job?.project || 'default';
  const titleBase = $('ut_title')?.value.trim() || (model?.title ? `${model.title} — UltraTex 4K` : '');

  if (!state.utMeshPath && !state.utSourceJobId) {
    return toast('Выберите 3D-модель справа или загрузите свой меш!', 'err');
  }
  if (!state.utFrontPath && !state.utSourceJobId) {
    return toast('Загрузите Front-референс для UltraTex!', 'err');
  }
  const sidePaths = state.utSides === 4 ? state.utSidePaths.filter(Boolean) : [];
  if (state.utSides === 4 && sidePaths.length < 3) {
    return toast('В режиме Turnaround (4 стороны) загрузите все 4 ракурса: Front, Right, Back, Left!', 'err');
  }

  // Smart Auto-Retopo 100k before UltraTex if High-Poly > 180k guard is checked
  const utGuardVisible = !$('utHighPolyGuard')?.classList.contains('hidden');
  if (utGuardVisible && $('utAutoRetopo100k')?.checked && !state.utCustomMeshUploaded) {
    const chosenJob = state.utSourceJobId ? findJobById(state.utSourceJobId) : null;
    const latJob = findDetailLatentForChosenMesh(chosenJob, model, job);
    if (latJob) {
      const pendingAction = {
        type: 'tex_after_redecode',
        awaitingPostResponse: true,
        expectedJobId: '',
        texParams: { ...params, side_image_paths: sidePaths },
        texPreset: state.utPreset,
        imagePath: state.utFrontPath,
        sideImagePaths: sidePaths,
        project: proj,
        title: titleBase,
      };
      state.bufferedJobEvents = [];
      state.chainedNextAction = pendingAction;
      try {
        setBusyUI(true, 'Шаг 1/2: Авто-ретопо 100k (~10с)...');
        const geoRes = await api('/api/geo/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            project: proj,
            title: `${model?.title || latJob.title} — 100k (под PBR)`,
            source_job_id: latJob.job_id,
            preset: 'redecode_for_tex_100k',
            params: { mode: 'redecode', source_job_id: latJob.job_id, n_faces: 100000 },
          }),
        });
        pendingAction.expectedJobId = geoRes.job_id || '';
        pendingAction.awaitingPostResponse = false;
        const queued = state.bufferedJobEvents.splice(0);
        for (const qEv of queued) handleEvent(qEv);
        toast('Авто-ретопо 100k запущено → далее автоматически стартует UltraTex FLUX.2!', 'info');
        return;
      } catch (e) {
        state.chainedNextAction = null;
        const queued = state.bufferedJobEvents.splice(0);
        for (const qEv of queued) handleEvent(qEv);
        setBusyUI(false, 'Ошибка');
        return toast(e.message, 'err');
      }
    }
  }

  try {
    setBusyUI(true, `UltraTex FLUX.2 (${params.ultratex_resolution}px → 4K UV)...`);
    await api('/api/ultratex/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_path: state.utFrontPath,
        side_image_paths: sidePaths,
        mesh_path: state.utMeshPath,
        source_job_id: state.utSourceJobId,
        project: proj,
        title: titleBase,
        preset: state.utPreset,
        params: { ...params, source_job_id: state.utSourceJobId, side_image_paths: sidePaths },
      }),
    });
  } catch (e) {
    setBusyUI(false, 'Ошибка');
    toast(e.message, 'err');
  }
}

async function runBatchPresets() {
  if (!state.geoImagePath) return toast('Сначала выберите референс во вкладке «Создать»!', 'err');
  const presets = Array.from(document.querySelectorAll('.batch-preset-cb:checked')).map(c => c.value);
  if (!presets.length) return toast('Отметьте хотя бы один пресет.', 'err');
  try {
    setBusyUI(true, `Тест-матрица (${presets.length})...`);
    await api('/api/geo/batch_presets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_path: state.geoImagePath,
        project: $('geo_project').value.trim() || 'benchmark',
        presets,
        params: readGeoParams(),
      }),
    });
    toast(`Запущена матрица из ${presets.length} пресетов`, 'ok');
  } catch (e) {
    setBusyUI(false, 'Ошибка');
    toast(e.message, 'err');
  }
}

const STAGE_PROGRESS_PCT = {
  worker_start: 3,
  rmbg: 8,
  load_geo: 12,
  uv_blender: 14,
  uv_unwrap: 12,
  ultratex_prep: 16,
  load_tex: 18,
  load_ultratex: 20,
  rebake_def: 35,
  ultratex_mr: 62,
  ultratex_pass2: 74,
  supertex_upscale: 84,
  ultratex_bake: 88,
  def_bake: 88,
  source_color: 91,
  normal_bake_4k: 94,
  highpoly_uv_transfer: 96,
  macro_compare_render: 97,
  preview_render: 98,
};

function updateBusyStageLabel() {
  if (!state.busyBaseStageText) return;
  const elapsed = state.busyStartedAt ? Math.max(0, Math.floor((Date.now() - state.busyStartedAt) / 1000)) : 0;
  $('progStage').textContent = elapsed > 0 ? `${state.busyBaseStageText} (${elapsed}с)` : state.busyBaseStageText;
}

function setBusyUI(busy, stageText) {
  ['btnRunGeo', 'btnRunRefine', 'btnRunTex', 'btnRunUltraTex', 'btnRunBatch'].forEach(id => {
    if ($(id)) $(id).disabled = busy;
  });
  if (state.busyTimerHandle) {
    clearInterval(state.busyTimerHandle);
    state.busyTimerHandle = null;
  }
  if (busy) {
    state.busyStartedAt = Date.now();
    state.busyProgressPct = 4;
    state.busyBaseStageText = stageText || 'Выполнение...';
    $('progPct').textContent = '0%';
    $('progBar').style.width = '4%';
    updateBusyStageLabel();
    state.busyTimerHandle = setInterval(updateBusyStageLabel, 1000);
  } else {
    state.busyStartedAt = 0;
    state.busyBaseStageText = '';
    state.busyProgressPct = 100;
    if (stageText) $('progStage').textContent = stageText;
    $('progBar').style.width = '100%';
  }
}

// ==================== SSE EVENTS ====================
function connectSSE() {
  const es = new EventSource('/api/events');
  es.onmessage = (e) => { try { handleEvent(JSON.parse(e.data)); } catch {} };
  es.onerror = () => { es.close(); setTimeout(connectSSE, 3000); };
}

function handleEvent(ev) {
  if (ev.type === 'stage') {
    state.busyBaseStageText = ev.message || ev.stage;
    updateBusyStageLabel();
    const mapped = STAGE_PROGRESS_PCT[ev.stage];
    if (mapped !== undefined) {
      const overall = Math.max(state.busyProgressPct || 0, mapped);
      state.busyProgressPct = overall;
      $('progPct').textContent = `${overall}%`;
      $('progBar').style.width = `${overall}%`;
    }
    appendLog('dtab-logs', `[STAGE] ${ev.message || ev.stage}`, 'log-stage');
  } else if (ev.type === 'progress') {
    const pct = Math.round((ev.step / Math.max(ev.total, 1)) * 100);
    let overall = pct;
    let stageLabel = 'Detail';
    if (ev.stage === 'coarse') { overall = Math.round(pct * 0.45); stageLabel = 'Coarse'; }
    else if (ev.stage === 'detail') { overall = Math.round(45 + pct * 0.45); stageLabel = 'Detail'; }
    else if (ev.stage === 'tex') { overall = Math.round(18 + pct * 0.66); stageLabel = 'CogView4 DiT'; }
    else if (ev.stage === 'ultratex_albedo') { overall = Math.round(22 + pct * 0.38); stageLabel = 'FLUX.2 Albedo'; }
    else if (ev.stage === 'ultratex_mr') { overall = Math.round(60 + pct * 0.14); stageLabel = 'FLUX.2 MR'; }
    else if (ev.stage === 'ultratex_pass2') { overall = Math.round(74 + pct * 0.14); stageLabel = 'FLUX.2 +45°'; }
    state.busyProgressPct = Math.max(state.busyProgressPct || 0, overall);
    state.busyBaseStageText = `${stageLabel} ${ev.step}/${ev.total}`;
    updateBusyStageLabel();
    $('progPct').textContent = `${state.busyProgressPct}%`;
    $('progBar').style.width = `${state.busyProgressPct}%`;
  } else if (ev.type === 'log') {
    appendLog('dtab-logs', ev.text, ev.stream === 'stderr' ? 'log-err' : '');
  } else if (ev.type === 'tool_output') {
    const box = $('sysLogBox');
    if (box.textContent.startsWith('Нажмите')) box.textContent = '';
    box.textContent += ev.text + '\n';
    box.scrollTop = box.scrollHeight;
    if (ev.done) {
      toast(ev.rc === 0 ? `Готово: ${ev.tool}` : `Ошибка: ${ev.tool}`, ev.rc === 0 ? 'ok' : 'err');
      pollStatus();
      api('/api/bootstrap').then(b => { $('k3dJsonBox').textContent = JSON.stringify(b.kandinsky3d_json || {}, null, 2); }).catch(() => {});
    }
  } else if (ev.type === 'job_done') {
    const next = state.chainedNextAction;
    if (next?.awaitingPostResponse) {
      state.bufferedJobEvents.push(ev);
      return;
    }
    // Check if Stage 1 Create -> Auto-PBR chain is pending!
    if (
      next?.type === 'auto_pbr_after_geo' &&
      Boolean(next.expectedJobId) &&
      next.expectedJobId === ev.job?.job_id &&
      ev.job?.kind === 'geo'
    ) {
      const geoFaces = ev.job?.mesh_stats?.detail?.faces || 0;
      if (geoFaces > 180000 && ev.job?.has_detail_latents) {
        // High-poly Geo (>180k): insert fast ~12s 100k Retopo before PBR, then bake Method 1/2 from 1.5M!
        const retopoChain = {
          type: 'tex_after_redecode',
          awaitingPostResponse: true,
          expectedJobId: '',
          texParams: next.texParams,
          texPreset: next.texPreset,
          imagePath: next.imagePath,
          project: next.project,
          title: next.title,
        };
        state.bufferedJobEvents = [];
        state.chainedNextAction = retopoChain;
        setBusyUI(true, 'Шаг 2/3: Авто-ретопо 100k перед PBR (~12с)...');
        api('/api/geo/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            project: next.project,
            title: `${ev.job.title || next.project} — 100k (под PBR)`,
            source_job_id: ev.job.job_id,
            preset: 'redecode_for_tex_100k',
            params: { mode: 'redecode', source_job_id: ev.job.job_id, n_faces: 100000 },
          }),
        }).then(r => {
          retopoChain.expectedJobId = r.job_id || '';
          retopoChain.awaitingPostResponse = false;
          const q = state.bufferedJobEvents.splice(0);
          for (const qEv of q) handleEvent(qEv);
        }).catch(err => {
          state.chainedNextAction = null;
          setBusyUI(false, 'Ошибка');
          toast(err.message, 'err');
        });
        return;
      }
      // Already <=180k: proceed straight to PBR!
      state.chainedNextAction = null;
      const isUtChain = next.texParams?.tex_engine === 'ultratex';
      setBusyUI(true, isUtChain ? 'Шаг 2/2: UltraTex FLUX.2 4K...' : 'Шаг 2/2: Генерация PBR-текстуры...');
      api(isUtChain ? '/api/ultratex/run' : '/api/tex/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_path: next.imagePath,
          side_image_paths: next.sideImagePaths || [],
          source_job_id: ev.job.job_id,
          source_mesh_job_id: ev.job.job_id,
          project: next.project,
          title: next.title,
          preset: next.texPreset,
          params: { ...next.texParams, mode: 'full', source_job_id: ev.job.job_id },
        }),
      }).catch(err => {
        setBusyUI(false, 'Ошибка');
        toast(err.message, 'err');
      });
      return;
    }

    // Check if chained Step 2 (PBR after 100k Auto-Retopo) is pending for this exact job_id!
    if (
      next?.type === 'tex_after_redecode' &&
      Boolean(next.expectedJobId) &&
      next.expectedJobId === ev.job?.job_id &&
      ev.job?.kind === 'geo'
    ) {
      state.chainedNextAction = null;
      const isUtChain = next.texParams?.tex_engine === 'ultratex';
      setBusyUI(true, isUtChain ? 'Шаг 2/2: UltraTex FLUX.2 4K...' : 'Шаг 2/2: Генерация PBR-текстуры...');
      api(isUtChain ? '/api/ultratex/run' : '/api/tex/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_path: next.imagePath,
          side_image_paths: next.sideImagePaths || [],
          source_job_id: ev.job.job_id,
          source_mesh_job_id: ev.job.job_id,
          project: next.project,
          title: next.title,
          preset: next.texPreset,
          params: { ...next.texParams, mode: 'full', source_job_id: ev.job.job_id },
        }),
      }).catch(err => {
        setBusyUI(false, 'Ошибка');
        toast(err.message, 'err');
      });
      return;
    }

    setBusyUI(false, `Готово (${ev.job.timings?.total ?? '?'}с)`);
    $('progPct').textContent = '100%';
    appendLog('dtab-logs', `=== ГОТОВО ${ev.job.job_id} за ${ev.job.timings?.total ?? '?'}с ===`, 'log-ok');
    toast(`Готово: ${ev.job.title || ev.job.job_id}`, 'ok');
    Promise.all([refreshJobs(), refreshModelsData()]).then(async () => {
      renderRightAssetRail();
      const m = findModelForJob(ev.job.job_id);
      await openJob(ev.job, m);
      if (state.workspace === 'library') refreshLibrary();
    });
  } else if (ev.type === 'job_error') {
    if (state.chainedNextAction?.awaitingPostResponse) {
      state.bufferedJobEvents.push(ev);
      return;
    }
    if (state.chainedNextAction?.expectedJobId && ev.job_id === state.chainedNextAction.expectedJobId) {
      state.chainedNextAction = null;
    }
    setBusyUI(false, 'Ошибка');
    appendLog('dtab-logs', `[ERROR] ${ev.error}\n${ev.traceback || ''}`, 'log-err');
    toast(`Ошибка: ${ev.error}`, 'err');
    refreshJobs();
  }
}

// ==================== VIEWER, STAGE PIPELINE DOCK & SNAPSHOT ====================
function findJobById(jobId) {
  if (!jobId) return null;
  const direct = state.jobs.find(j => j.job_id === jobId);
  if (direct) return direct;
  for (const m of state.models) {
    const v = (m.versions || []).find(x => x.job_id === jobId);
    if (v) return v;
  }
  return null;
}

function findModelForJob(jobId) {
  if (!jobId) return null;
  return state.models.find(m =>
    m.cover_job_id === jobId ||
    (m.versions || []).some(v => v.job_id === jobId)
  ) || null;
}

function updateUVWarningHUD() {
  const stats = state.lastViewerStats;
  const show = state.activeViewMode === 'uv' && stats && stats.hasUV === false;
  $('uvWarningHud').classList.toggle('hidden', !show);
}

async function loadPrimaryMesh(url, label, statsObj, filename = '') {
  const seq = ++state.meshLoadSeq;
  try {
    const info = await state.viewer.primary.loadUrl(url, filename);
    if (seq !== state.meshLoadSeq) {
      if (typeof url === 'string' && url.startsWith('blob:')) {
        try { URL.revokeObjectURL(url); } catch {}
      }
      return false;
    }
    if (state.activeBlobUrl && state.activeBlobUrl !== url) {
      try { URL.revokeObjectURL(state.activeBlobUrl); } catch {}
      state.activeBlobUrl = '';
    }
    if (typeof url === 'string' && url.startsWith('blob:')) {
      state.activeBlobUrl = url;
    }
    $('viewerEmpty').classList.add('hidden');
    $('lblPrimary').textContent = `A · ${label}`;
    $('lblPrimary').classList.toggle('hidden', !state.splitEnabled);
    $('btnDownloadGlb').href = url;
    $('btnDownloadGlb').style.display = 'inline-flex';
    state.lastViewerStats = info;
    renderMeshStats(statsObj ? { ...info, ...statsObj } : info);
    updateUVWarningHUD();
    return true;
  } catch (e) {
    if (typeof url === 'string' && url.startsWith('blob:')) {
      try { URL.revokeObjectURL(url); } catch {}
    }
    if (seq === state.meshLoadSeq) {
      toast(`Ошибка загрузки 3D: ${e.message}`, 'err');
    }
    return false;
  }
}

function renderMeshStats(s) {
  const wrap = $('viewerStats');
  if (!s) { wrap.innerHTML = ''; return; }
  const chips = [];
  if (s.faces !== undefined) chips.push(`<span class="stat-chip"><b>${Number(s.faces).toLocaleString()}</b> △</span>`);
  if (s.vertices !== undefined) chips.push(`<span class="stat-chip"><b>${Number(s.vertices).toLocaleString()}</b> V</span>`);
  if (s.hasUV !== undefined) chips.push(`<span class="stat-chip ${s.hasUV ? 'ok' : 'warn'}">UV <b>${s.hasUV ? '✓' : '—'}</b></span>`);
  if (s.watertight !== null && s.watertight !== undefined) {
    chips.push(`<span class="stat-chip ${s.watertight ? 'ok' : ''}"><b>${s.watertight ? 'Watertight' : 'UV Seams'}</b></span>`);
  }
  wrap.innerHTML = chips.join('');
}

function updateVersionSwitcherBar(job, model) {
  const m = model || findModelForJob(job?.job_id);
  state.currentModel = m;

  $('vbarProjectBadge').textContent = m?.project || job?.project || 'default';
  $('vbarModelTitle').textContent = m?.title || job?.title || job?.job_id || 'Модель';
  $('btnSave3DPreview').disabled = !job;

  const vSel = $('vbarVersionSelect');
  vSel.innerHTML = '';
  const versions = m?.versions?.length ? m.versions : (job ? [job] : []);
  const pbrVarsTop = m?.pbr_variants || {};
  const texVerTop = versions.find(v => v.kind === 'tex');
  if (pbrVarsTop.normal_4k?.url || texVerTop?.urls?.textured_normal_glb) {
    const opt = document.createElement('option');
    opt.value = 'slot:pbr_normal';
    const fc = pbrVarsTop.normal_4k?.faces || texVerTop?.mesh_stats?.textured?.faces || 0;
    opt.textContent = `★ Метод 1: PBR + 4K Normal · ${fmtFaces(fc)}`;
    vSel.appendChild(opt);
  }
  if (pbrVarsTop.highpoly_4k?.url || texVerTop?.urls?.highpoly_textured_glb) {
    const opt = document.createElement('option');
    opt.value = 'slot:pbr_highpoly';
    const fc = pbrVarsTop.highpoly_4k?.faces || texVerTop?.highpoly_pbr_stats?.high_faces || 0;
    opt.textContent = `💎 Метод 2: PBR High-Poly · ${fmtFaces(fc) || '1.5M'}`;
    vSel.appendChild(opt);
  }
  for (const v of versions) {
    const opt = document.createElement('option');
    opt.value = v.job_id;
    const ms = v.mesh_stats?.textured || v.mesh_stats?.detail || v.mesh_stats?.coarse || {};
    const vEng = (v.params?.tex_engine || '').toLowerCase();
    const vSuper = v.kind === 'tex' && vEng !== 'ultratex' && (
      v.params?.supertex_upscale_4x || v.params?.supertex_hybrid_bake || v.params?.bottom_cure || v.params?.source_color_match || Number(v.params?.white_rim_px || 0) > 0
    );
    const lbl = v.kind === 'tex'
      ? (vEng === 'ultratex' ? '⚡ UltraTex FLUX.2' : (vSuper ? '👑 SuperTex 4K' : ((ms.faces || 0) >= 500000 ? 'PBR High-Poly' : 'PBR (База)')))
      : roleLabel(v.stage_role || v.mode);
    opt.textContent = `${lbl} · ${fmtFaces(ms.faces)}`;
    vSel.appendChild(opt);
  }
  if (state.activeSlot === 'pbr_normal' && [...vSel.options].some(o => o.value === 'slot:pbr_normal')) {
    vSel.value = 'slot:pbr_normal';
  } else if (state.activeSlot === 'pbr_highpoly' && [...vSel.options].some(o => o.value === 'slot:pbr_highpoly')) {
    vSel.value = 'slot:pbr_highpoly';
  } else if (job?.job_id) {
    vSel.value = job.job_id;
  }

  const cmpSel = $('vbarCompareBSelect');
  cmpSel.innerHTML = '<option value="">Окно B (авто)</option>';
  // Direct A/B comparison of PBR engines & methods on the active model (matching active variant: normal_4k vs standard)!
  const pbrVars = m?.pbr_variants || {};
  const texEnginesCmp = m?.tex_engines || {};
  const wantVarKey = state.activeSlot === 'pbr_highpoly' ? 'highpoly_4k' : (state.activeSlot === 'pbr_normal' ? 'normal_4k' : 'standard');
  for (const [eKey, eSlot] of Object.entries(texEnginesCmp)) {
    const matchedVar = eSlot?.variants?.[wantVarKey] || eSlot?.variants?.normal_4k || eSlot?.variants?.standard || eSlot;
    if (matchedVar?.url) {
      const o = document.createElement('option');
      o.value = `url:${matchedVar.url}`;
      const eTitle = eKey === 'ultratex' ? '⚡ UltraTex FLUX.2 4K' : (eKey === 'supertex' ? '👑 SuperTex 4K' : '🎨 База Kandinsky PBR');
      const vTag = matchedVar.variant === 'normal_4k' ? ' +4K Norm' : (matchedVar.variant === 'highpoly_4k' ? ' 1.5M' : '');
      o.textContent = `${eTitle}${vTag} (${fmtFaces(matchedVar.faces)})`;
      cmpSel.appendChild(o);
    }
  }
  if (pbrVars.standard?.url) {
    const o = document.createElement('option');
    o.value = `url:${pbrVars.standard.url}`;
    const fc = pbrVars.standard.faces || 0;
    o.textContent = fc >= 500000
      ? `PBR High-Poly (${fmtFaces(fc)})`
      : `База PBR (${fmtFaces(fc)} без Normal)`;
    cmpSel.appendChild(o);
  }
  if (pbrVars.normal_4k?.url) {
    const o = document.createElement('option');
    o.value = `url:${pbrVars.normal_4k.url}`;
    o.textContent = `Метод 1: PBR + 4K Normal (${fmtFaces(pbrVars.normal_4k.faces)})`;
    cmpSel.appendChild(o);
  }
  if (pbrVars.highpoly_4k?.url) {
    const o = document.createElement('option');
    o.value = `url:${pbrVars.highpoly_4k.url}`;
    o.textContent = `Метод 2: High-Poly PBR (${fmtFaces(pbrVars.highpoly_4k.faces)})`;
    cmpSel.appendChild(o);
  }
  for (const v of versions) {
    const u = v.urls?.textured_glb || v.urls?.detail_glb || v.urls?.coarse_glb || v.urls?.primary_mesh;
    if (!u) continue;
    const opt = document.createElement('option');
    opt.value = v.job_id;
    opt.textContent = `Версия: ${roleLabel(v.stage_role || v.mode)} (${v.preset || v.job_id.slice(-6)})`;
    cmpSel.appendChild(opt);
  }
  for (const om of state.models) {
    if (m && om.model_id === m.model_id) continue;
    const cov = (om.versions || []).find(v => v.job_id === om.cover_job_id) || om.versions?.[0];
    if (!cov) continue;
    const opt = document.createElement('option');
    opt.value = cov.job_id;
    opt.textContent = `${om.title}`;
    cmpSel.appendChild(opt);
  }
}

function buildSlotsFromModelAndJob(job, model) {
  const slots = { coarse: null, detail: null, redecode: null, textured: null, pbr_normal: null, pbr_highpoly: null };
  if (model?.slots) {
    for (const key of ['coarse', 'detail', 'redecode', 'textured']) {
      const s = model.slots[key];
      if (s?.url) {
        const vj = findJobById(s.job_id) || (model.versions || []).find(v => v.job_id === s.job_id);
        const ms = vj?.mesh_stats?.[key === 'redecode' ? 'detail' : key] || vj?.mesh_stats?.detail || vj?.mesh_stats?.coarse || { faces: s.faces };
        slots[key] = { url: s.url, stats: ms, job: vj || job, label: `${roleLabel(key)}` };
      }
    }
  }
  const pv = model?.pbr_variants || {};
  // When user explicitly opens a specific `tex` job (e.g. SuperTex vs UltraTex), clear model-level tex slots first
  // so an older or un-enhanced tex job never inherits another job's GLB (Astra P1 #4 fix)!
  const explicitTexJob = job?.kind === 'tex' ? job : null;
  if (explicitTexJob) {
    slots.textured = null;
    slots.pbr_normal = null;
    slots.pbr_highpoly = null;
    if (explicitTexJob.urls?.textured_glb) {
      slots.textured = {
        url: explicitTexJob.urls.textured_glb,
        stats: explicitTexJob.mesh_stats?.textured,
        job: explicitTexJob,
        label: 'PBR',
      };
    }
    if (explicitTexJob.urls?.textured_normal_glb) {
      slots.pbr_normal = {
        url: explicitTexJob.urls.textured_normal_glb,
        stats: explicitTexJob.mesh_stats?.textured,
        job: explicitTexJob,
        label: 'PBR + 4K Normal',
      };
    }
    if (explicitTexJob.urls?.highpoly_textured_glb) {
      slots.pbr_highpoly = {
        url: explicitTexJob.urls.highpoly_textured_glb,
        stats: { faces: explicitTexJob.highpoly_pbr_stats?.high_faces || slots.detail?.stats?.faces },
        job: explicitTexJob,
        label: 'PBR 1.5M High-Poly',
      };
    }
  } else {
    const texJob = slots.textured?.job || null;
    if (pv.normal_4k?.url) {
      slots.pbr_normal = {
        url: pv.normal_4k.url,
        stats: { ...(slots.textured?.stats || {}), faces: pv.normal_4k.faces },
        job: texJob || job,
        label: 'PBR + 4K Normal',
      };
    } else if (texJob?.urls?.textured_normal_glb) {
      slots.pbr_normal = {
        url: texJob.urls.textured_normal_glb,
        stats: slots.textured?.stats || texJob.mesh_stats?.textured,
        job: texJob,
        label: 'PBR + 4K Normal',
      };
    }
    if (pv.highpoly_4k?.url) {
      slots.pbr_highpoly = {
        url: pv.highpoly_4k.url,
        stats: { faces: pv.highpoly_4k.faces || slots.detail?.stats?.faces },
        job: texJob || job,
        label: 'PBR 1.5M High-Poly',
      };
    } else if (texJob?.urls?.highpoly_textured_glb) {
      slots.pbr_highpoly = {
        url: texJob.urls.highpoly_textured_glb,
        stats: { faces: texJob.highpoly_pbr_stats?.high_faces || slots.detail?.stats?.faces },
        job: texJob,
        label: 'PBR 1.5M High-Poly',
      };
    }
  }

  const u = job?.urls || {};
  if (!slots.coarse && u.coarse_glb) slots.coarse = { url: u.coarse_glb, stats: job.mesh_stats?.coarse, job, label: 'Coarse' };
  if (!slots.detail && u.detail_glb && job?.mode !== 'redecode') slots.detail = { url: u.detail_glb, stats: job.mesh_stats?.detail, job, label: 'Detail' };
  if (!slots.redecode && u.detail_glb && job?.mode === 'redecode') slots.redecode = { url: u.detail_glb, stats: job.mesh_stats?.detail, job, label: 'Ретопо' };
  if (!slots.textured && u.textured_glb) slots.textured = { url: u.textured_glb, stats: job.mesh_stats?.textured, job, label: 'PBR' };
  return slots;
}

function updateStageDockButtons() {
  for (const key of ['coarse', 'detail', 'redecode', 'textured']) {
    const slot = state.meshSlots[key];
    const btn = document.querySelector(`#meshSlotSwitch [data-slot="${key}"]`);
    const meta = $(`slotMeta_${key}`);
    if (btn) btn.disabled = !slot;
    if (meta) {
      if (!slot) meta.textContent = '—';
      else if (key === 'textured') meta.textContent = `${fmtFaces(slot.stats?.faces)} ✓`;
      else meta.textContent = fmtFaces(slot.stats?.faces);
    }
  }
  for (const vKey of ['pbr_normal', 'pbr_highpoly']) {
    const slot = state.meshSlots[vKey];
    const btn = $(`slotBtn_${vKey}`);
    const meta = $(`slotMeta_${vKey}`);
    if (btn) {
      btn.classList.toggle('hidden', !slot);
      btn.disabled = !slot;
    }
    if (meta && slot) {
      meta.textContent = vKey === 'pbr_normal' ? `${fmtFaces(slot.stats?.faces)} ★` : fmtFaces(slot.stats?.faces);
    }
  }
}

async function openUnifiedModel(model, preferSlotOrJobId = null) {
  if (!model) return;
  state.texCustomMeshUploaded = false;
  state.texCustomImgUploaded = false;
  let targetJob = null;
  let preferSlot = null;

  if (preferSlotOrJobId && ['coarse', 'detail', 'redecode', 'textured', 'pbr_normal', 'pbr_highpoly'].includes(preferSlotOrJobId)) {
    preferSlot = preferSlotOrJobId;
    const baseSlotKey = ['pbr_normal', 'pbr_highpoly'].includes(preferSlot) ? 'textured' : preferSlot;
    const slotInfo = model.slots?.[baseSlotKey];
    if (slotInfo?.job_id) targetJob = findJobById(slotInfo.job_id);
  } else if (preferSlotOrJobId) {
    targetJob = findJobById(preferSlotOrJobId);
  }
  if (!targetJob) targetJob = findJobById(model.cover_job_id) || model.versions?.[0];
  if (targetJob) await openJob(targetJob, model, preferSlot);
}

async function openJob(job, model = null, preferSlot = null) {
  if (!job) return;
  state.currentJob = job;
  const resolvedModel = model || findModelForJob(job.job_id);
  updateVersionSwitcherBar(job, resolvedModel);

  const u = job.urls || {};
  state.meshSlots = buildSlotsFromModelAndJob(job, resolvedModel);
  updateStageDockButtons();

  let targetSlot = preferSlot;
  if (!targetSlot) {
    if (job.kind === 'tex' && state.meshSlots.pbr_normal) targetSlot = 'pbr_normal';
    else if (job.kind === 'tex' && u.textured_glb) targetSlot = 'textured';
    else if (job.mode === 'redecode' && u.detail_glb) targetSlot = 'redecode';
    else if (job.mode === 'coarse_only' && u.coarse_glb) targetSlot = 'coarse';
    else if (u.detail_glb) targetSlot = 'detail';
    else if (u.coarse_glb) targetSlot = 'coarse';
    else targetSlot = ['pbr_normal', 'textured', 'redecode', 'detail', 'coarse'].find(k => state.meshSlots[k]);
  }

  if (targetSlot && state.meshSlots[targetSlot]) {
    let jobUrl = state.meshSlots[targetSlot].url;
    let jobStats = state.meshSlots[targetSlot].stats;
    if (targetSlot === 'textured') {
      jobUrl = u.textured_glb || jobUrl;
      jobStats = job.mesh_stats?.textured || jobStats;
    } else if (targetSlot === 'coarse') {
      jobUrl = u.coarse_glb || jobUrl;
      jobStats = job.mesh_stats?.coarse || jobStats;
    } else if (targetSlot === 'redecode') {
      jobUrl = (job.mode === 'redecode' ? u.detail_glb : null) || jobUrl;
      jobStats = (job.mode === 'redecode' ? job.mesh_stats?.detail : null) || jobStats;
    } else if (targetSlot === 'detail') {
      jobUrl = (job.mode !== 'redecode' ? u.detail_glb : null) || jobUrl;
      jobStats = (job.mode !== 'redecode' ? job.mesh_stats?.detail : null) || jobStats;
    }

    state.activeSlot = targetSlot;
    syncTopVersionSelectSlot(job?.job_id);
    document.querySelectorAll('#meshSlotSwitch [data-slot]').forEach(b => b.classList.toggle('active-pill', b.dataset.slot === targetSlot));
    await loadPrimaryMesh(jobUrl, `${roleLabel(targetSlot)}`, jobStats);
    if (state.splitEnabled) await loadSecondaryComparison();
  }

  if (job.repro) $('reproBox').textContent = job.repro;
  renderDrawerPreviews(job);
  renderDrawerParams(job);
  syncContextualStagesWithActiveModel();
  renderRightAssetRail();
}

function openImgLightbox(items, startIdx = 0) {
  if (!items?.length) return;
  state.lightboxItems = items;
  state.lightboxIndex = Math.max(0, Math.min(startIdx, items.length - 1));
  $('lightboxBody')?.classList.remove('zoomed');
  if ($('lightboxZoomBtn')) $('lightboxZoomBtn').textContent = '🔍 200%';
  renderImgLightboxFrame();
  $('imgLightboxModal')?.classList.remove('hidden');
}

function renderImgLightboxFrame() {
  const it = state.lightboxItems[state.lightboxIndex];
  if (!it) return;
  $('lightboxTitle').textContent = it.label || 'Просмотр';
  $('lightboxCounter').textContent = `${state.lightboxIndex + 1} / ${state.lightboxItems.length}`;
  $('lightboxImg').src = it.url;
  $('lightboxOpenRaw').href = it.url;
  $('lightboxPrev').disabled = state.lightboxItems.length <= 1;
  $('lightboxNext').disabled = state.lightboxItems.length <= 1;
}

function stepImgLightbox(delta) {
  if (!state.lightboxItems.length) return;
  state.lightboxIndex = (state.lightboxIndex + delta + state.lightboxItems.length) % state.lightboxItems.length;
  renderImgLightboxFrame();
}

function toggleImgLightboxZoom() {
  const zoomed = $('lightboxBody')?.classList.toggle('zoomed');
  if ($('lightboxZoomBtn')) $('lightboxZoomBtn').textContent = zoomed ? '🔍 100%' : '🔍 200%';
}

function closeImgLightbox() {
  $('imgLightboxModal')?.classList.add('hidden');
  $('lightboxBody')?.classList.remove('zoomed');
}

function renderDrawerPreviews(job) {
  const u = job.urls || {};
  const pv = $('dtab-previews');
  pv.innerHTML = '';

  // Toolbar with 1-click 12-camera 360° + macro inspection renderer
  const toolbar = document.createElement('div');
  toolbar.className = 'preview-toolbar';
  const hasInsp = Boolean(u.inspection_sheet);
  toolbar.innerHTML = `
    <span class="hint">Кликните по любой карте для просмотра с 200% зумом</span>
    <div style="display:flex;gap:6px">
      <button type="button" class="btn btn-xs btn-primary" id="btnRenderInspection12">${hasInsp ? '↻ Обновить 12 камер' : '🔍 Снять 12 камер (360° + Макро)'}</button>
    </div>`;
  pv.appendChild(toolbar);
  toolbar.querySelector('#btnRenderInspection12')?.addEventListener('click', async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    btn.textContent = '⏳ Рендер 12 камер...';
    try {
      const res = await api(`/api/library/items/${encodeURIComponent(job.job_id)}/render_inspection`, { method: 'POST' });
      toast(`Осмотр 12 камер готов за ${res.elapsed_s}с!`, 'ok');
      await Promise.all([refreshJobs(), refreshModelsData()]);
      if (res.item) {
        state.currentJob = res.item;
        renderDrawerPreviews(res.item);
        const inspUrl = res.item.urls?.inspection_sheet;
        if (inspUrl) openImgLightbox([{ label: '🔍 360° Осмотр (12 камер)', url: inspUrl }], 0);
      }
    } catch (e) {
      toast(`Ошибка рендера 12 камер: ${e.message}`, 'err');
      btn.disabled = false;
      btn.textContent = hasInsp ? '↻ Обновить 12 камер' : '🔍 Снять 12 камер (360° + Макро)';
    }
  });

  const imgs = [
    ['🔍 360° Осмотр (12 камер)', u.inspection_sheet],
    ['2×3 Сравнение методов', u.macro_comparison_sheet],
    ['PBR 4 ракурса', u.pbr_sheet],
    ['Clay 4 ракурса', u.clay_sheet],
    ['3D Обложка', u.thumb],
    ['Референс', u.input_image],
    ['4K Normal Map', u.baked_normal],
    ['4K Ambient Occlusion', u.baked_ao],
    ['4K Cavity (Кривизна)', u.baked_cavity],
    ['4K glTF ORM', u.baked_orm],
    ['SuperTex 4× Albedo', u.albedo_sheet_supertex],
    ['6-view Albedo', u.albedo_sheet],
    ['6-view Material', u.material_sheet],
    ['UV Albedo', u.baked_albedo],
    ['UV Met/Rough', u.baked_mr],
    ['Roughness', u.baked_roughness],
    ['Metallic', u.baked_metallic],
    ['DEF Маска', u.def_observed_mask],
  ].filter(([, url]) => Boolean(url)).map(([label, url]) => ({ label, url }));

  imgs.forEach((entry, idx) => {
    const tile = document.createElement('div');
    tile.className = 'preview-tile';
    const im = document.createElement('img');
    im.src = entry.url;
    im.alt = entry.label;
    im.title = 'Открыть с 200% зумом';
    im.addEventListener('click', () => openImgLightbox(imgs, idx));
    const sp = document.createElement('span');
    sp.textContent = entry.label;
    tile.append(im, sp);
    pv.appendChild(tile);
  });
  if (!imgs.length) {
    const empty = document.createElement('div');
    empty.className = 'hint';
    empty.textContent = 'Для этой версии нет 2D-карт.';
    pv.appendChild(empty);
  }
}

function renderDrawerParams(job) {
  const el = $('dtab-params');
  if (!el) return;
  const p = job.params || {};
  const def = job.kind === 'tex' ? (state.bootstrap?.defaults_tex || {}) : (state.bootstrap?.defaults_geo || {});
  const entries = Object.entries(p).map(([k, v]) => {
    const valStr = typeof v === 'object' ? JSON.stringify(v) : String(v);
    const isDiff = def[k] !== undefined && JSON.stringify(def[k]) !== JSON.stringify(v);
    return `<div class="param-kv ${isDiff ? 'diff' : ''}"><div class="pk">${escHtml(k)}</div><div class="pv">${escHtml(valStr)}</div></div>`;
  }).join('');

  const texStatsHtml = job.tex_stats ? `
    <div style="margin-bottom:10px">
      <div style="font-weight:700;font-size:11.5px;margin-bottom:5px">UV &amp; DEF Диагностика</div>
      <div class="param-kv-grid">
        ${Object.entries(job.tex_stats).map(([k, v]) => `<div class="param-kv"><div class="pk">${escHtml(k)}</div><div class="pv">${escHtml(typeof v === 'object' ? JSON.stringify(v) : String(v))}</div></div>`).join('')}
      </div>
    </div>` : '';

  const peakVram = job.gpu?.peak_vram_gb ?? job.gpu?.peak_allocated_gb ?? job.gpu?.peak_reserved_gb;
  el.innerHTML = `
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px">
      <span class="badge badge-info">${escHtml(job.job_id)}</span>
      ${job.timings?.total ? `<span class="badge badge-ok">Время: ${job.timings.total}с</span>` : ''}
      ${peakVram !== undefined && peakVram !== null ? `<span class="badge badge-hidden">Пик VRAM: ${peakVram} GB</span>` : ''}
    </div>
    ${texStatsHtml}
    <div class="param-kv-grid">${entries}</div>`;
}

function syncTopVersionSelectSlot(fallbackJobId = '') {
  const vSel = $('vbarVersionSelect');
  if (!vSel) return;
  if (state.activeSlot === 'pbr_normal' && [...vSel.options].some(o => o.value === 'slot:pbr_normal')) {
    vSel.value = 'slot:pbr_normal';
  } else if (state.activeSlot === 'pbr_highpoly' && [...vSel.options].some(o => o.value === 'slot:pbr_highpoly')) {
    vSel.value = 'slot:pbr_highpoly';
  } else if (fallbackJobId && [...vSel.options].some(o => o.value === fallbackJobId)) {
    vSel.value = fallbackJobId;
  }
}

async function switchMeshSlot(slot) {
  const item = state.meshSlots[slot];
  if (!item) return;
  state.activeSlot = slot;
  document.querySelectorAll('#meshSlotSwitch [data-slot]').forEach(b => b.classList.toggle('active-pill', b.dataset.slot === slot));
  if (item.job && item.job.job_id !== state.currentJob?.job_id) {
    state.currentJob = item.job;
    updateVersionSwitcherBar(item.job, state.currentModel);
    renderDrawerPreviews(item.job);
    renderDrawerParams(item.job);
    if (item.job.repro) $('reproBox').textContent = item.job.repro;
  } else {
    syncTopVersionSelectSlot(state.currentJob?.job_id);
  }
  await loadPrimaryMesh(item.url, item.label || slot.toUpperCase(), item.stats);
  syncContextualStagesWithActiveModel();
  if (state.splitEnabled) await loadSecondaryComparison();
}

async function toggleSplitCompare() {
  state.splitEnabled = !state.splitEnabled;
  $('btnSplitCompare').classList.toggle('active-pill', state.splitEnabled);
  $('vbarCompareBSelect').classList.toggle('hidden', !state.splitEnabled);
  $('lblPrimary').classList.toggle('hidden', !state.splitEnabled);
  state.viewer.setSplit(state.splitEnabled);
  if (state.splitEnabled) await loadSecondaryComparison();
}

async function loadSecondaryComparison() {
  if (state.compareB) {
    $('lblSecondary').textContent = `B · ${state.compareB.label}`;
    await state.viewer.secondary.loadUrl(state.compareB.url);
    return;
  }
  const altOrder = state.activeSlot === 'textured' ? ['detail', 'redecode', 'coarse']
    : state.activeSlot === 'detail' ? ['textured', 'redecode', 'coarse']
    : state.activeSlot === 'redecode' ? ['textured', 'detail', 'coarse']
    : ['detail', 'textured', 'redecode'];
  const altKey = altOrder.find(k => state.meshSlots[k]);
  if (!altKey) {
    $('lblSecondary').textContent = 'B · Нет 2-й стадии';
    state.viewer.secondary.clearModel();
    return;
  }
  $('lblSecondary').textContent = `B · ${state.meshSlots[altKey].label}`;
  await state.viewer.secondary.loadUrl(state.meshSlots[altKey].url);
}

async function saveCurrent3DPreview() {
  const job = state.currentJob;
  if (!job) return toast('Сначала выберите модель', 'err');
  try {
    $('btnSave3DPreview').disabled = true;
    const blob = await state.viewer.captureSnapshot(512);
    const fd = new FormData();
    fd.append('file', blob, `${job.job_id}_preview.png`);
    const res = await api(`/api/library/items/${job.job_id}/thumbnail`, { method: 'POST', body: fd });
    if (res.item) state.currentJob = res.item;
    await Promise.all([refreshModelsData(), refreshJobs()]);
    renderRightAssetRail();
    if (state.workspace === 'library') await refreshLibrary();
    toast('Текущий 3D-ракурс сохранён как обложка модели!', 'ok');
  } catch (e) {
    toast(`Ошибка сохранения превью: ${e.message}`, 'err');
  } finally {
    $('btnSave3DPreview').disabled = false;
  }
}

// ==================== LIBRARY HELPERS & FULL GALLERY ====================
function roleLabel(role) {
  const map = {
    coarse: 'Coarse',
    detail: 'Detail',
    redecode: 'Ретопо',
    textured: 'PBR',
    rebake_def: 'Re-bake',
    full: 'Detail',
    coarse_only: 'Coarse',
    detail_from_coarse: 'Detail',
    detail_from_coarse_latents: 'Re-anchor',
    rediffuse_tex: 'Re-diffuse',
    geo: 'Geo',
    tex: 'PBR',
  };
  return map[role] || role || 'Run';
}

function thumbBadgeLabel(source) {
  if (source === 'viewer_snapshot') return '3D Снимок';
  if (source === 'pbr_sheet_34') return 'PBR 3D';
  if (source === 'clay_sheet_34') return 'Clay 3D';
  if (source === 'blender_render') return '3D Рендер';
  return '3D';
}

async function refreshModelsData() {
  const data = await api('/api/library/models');
  state.models = data.models || [];
  state.projects = data.projects || state.projects;
  state.testInputs = data.test_inputs || state.testInputs;
  return data;
}

async function refreshJobs() {
  try {
    const data = await api('/api/jobs');
    state.jobs = data.jobs || [];

    const geoLatSel = $('geo_source_job_id');
    const prevGeoVal = geoLatSel.value;
    geoLatSel.innerHTML = '<option value="">— выберите запуск —</option>';
    const texSrcSel = $('tex_source_job_id');
    const prevTexVal = texSrcSel.value;
    texSrcSel.innerHTML = '<option value="">— выберите запуск —</option>';

    for (const j of state.jobs) {
      if (j.has_coarse_latents || j.has_detail_latents) {
        const o = document.createElement('option');
        o.value = j.job_id;
        o.textContent = `${j.title || j.job_id} (${j.has_detail_latents ? 'Detail .pt' : 'Coarse .pt'})`;
        geoLatSel.appendChild(o);
      }
      if (j.kind === 'tex' && (j.has_sheets || j.has_tex_cache)) {
        const o = document.createElement('option');
        o.value = j.job_id;
        o.textContent = `${j.title || j.job_id}${j.has_tex_cache ? ' [UV кэш]' : ''}`;
        texSrcSel.appendChild(o);
      }
    }
    if (prevGeoVal) geoLatSel.value = prevGeoVal;
    if (prevTexVal) texSrcSel.value = prevTexVal;
  } catch {}
}

function renderProjectsList() {
  const dl = $('projectDatalist');
  dl.innerHTML = state.projects.map(p => `<option value="${escHtml(p.slug)}"></option>`).join('');

  const totalCount = state.projects.reduce((acc, p) => acc + p.count, 0);
  const rows = [
    `<div class="lib-proj-item ${state.libProject === '__all__' ? 'active' : ''}" data-proj="__all__"><span>Все проекты</span><span class="hint">${totalCount}</span></div>`,
    ...state.projects.map(p =>
      `<div class="lib-proj-item ${state.libProject === p.slug ? 'active' : ''}" data-proj="${escHtml(p.slug)}" title="${p.size_mb} MB"><span>📁 ${escHtml(p.slug)}</span><span class="hint">${p.count}</span></div>`
    ),
  ];
  $('libProjectList').innerHTML = rows.join('');
  $('libProjectList').querySelectorAll('[data-proj]').forEach(el => {
    el.addEventListener('click', () => {
      state.libProject = el.dataset.proj;
      renderProjectsList();
      refreshLibrary();
    });
  });
}

async function refreshLibrary() {
  const seq = ++state.libRefreshSeq;
  if (state.libViewMode === 'flat') await refreshFlatLibrary(seq);
  else await refreshUnifiedModelsLibrary(seq);
}

async function refreshUnifiedModelsLibrary(seq = ++state.libRefreshSeq) {
  const qs = new URLSearchParams({
    project: state.libProject === '__all__' ? '' : state.libProject,
    q: $('libSearch').value,
    kind: $('libFilterKind').value,
    preset: $('libFilterPreset').value,
    sort: $('libSort').value,
    favorite_only: $('libFavOnly').checked ? 'true' : 'false',
  });
  const data = await api(`/api/library/models?${qs}`);
  if (seq !== state.libRefreshSeq) return;
  const models = data.models || [];
  state.projects = data.projects || state.projects;
  renderProjectsList();
  renderLibTestInputs();

  const totalVersions = models.reduce((a, m) => a + (m.version_count || (m.versions || []).length), 0);
  $('libCountTxt').textContent = `${pluralRu(models.length, 'модель', 'модели', 'моделей')} (${pluralRu(totalVersions, 'версия', 'версии', 'версий')})`;

  const grid = $('libItemsGrid');
  if (!models.length) {
    grid.innerHTML = '<div class="lib-empty"><b>Модели по заданному фильтру не найдены</b></div>';
    return;
  }

  grid.innerHTML = models.map(m => {
    const thumb = m.thumb_url || '';
    const slots = m.slots || {};
    const pv = m.pbr_variants || {};
    const texVer = (m.versions || []).find(v => v.job_id === slots.textured?.job_id) || (m.versions || []).find(v => v.kind === 'tex' && v.status === 'done');
    const hasNorm = Boolean(pv.normal_4k?.url || texVer?.urls?.textured_normal_glb);
    const hasHp = Boolean(pv.highpoly_4k?.url || texVer?.urls?.highpoly_textured_glb);
    const hpFaces = pv.highpoly_4k?.faces || texVer?.highpoly_pbr_stats?.high_faces || slots.detail?.faces || 0;

    const pbrEng = slots.textured?.tex_engine || 'kandinsky';
    const pbrLbl = pbrEng === 'ultratex' ? '⚡ UltraTex' : (pbrEng === 'supertex' ? '👑 SuperTex' : 'PBR');
    const pbrCls = pbrEng === 'ultratex' ? 'has-ultratex' : (pbrEng === 'supertex' ? 'has-supertex' : 'has-pbr');
    const chipsArr = [
      ['coarse', 'Coarse', 'has-geo'],
      ['detail', 'Detail', 'has-geo'],
      ['redecode', 'Ретопо', 'has-geo'],
      ['textured', pbrLbl, pbrCls],
    ].filter(([k]) => slots[k]?.url).map(([k, lbl, cls]) => {
      const fc = slots[k].faces ? ` ${fmtFaces(slots[k].faces)}` : '';
      return `<button type="button" class="slot-chip ${cls}" data-model-slot="${escHtml(m.model_id)}:${k}">${lbl}${fc}</button>`;
    });
    for (const [eKey, eSlot] of Object.entries(m.tex_engines || {})) {
      if (eKey !== pbrEng && eSlot?.job_id) {
        const altLbl = eKey === 'ultratex' ? '⚡ UltraTex' : (eKey === 'supertex' ? '👑 SuperTex' : '🎨 PBR');
        const altCls = eKey === 'ultratex' ? 'has-ultratex' : (eKey === 'supertex' ? 'has-supertex' : 'has-pbr');
        chipsArr.push(`<button type="button" class="slot-chip ${altCls}" data-model-slot="${escHtml(m.model_id)}:${escHtml(eSlot.job_id)}">${altLbl}</button>`);
      }
    }
    if (hasNorm) {
      const aoTxt = (texVer?.urls?.baked_ao || slots.textured?.has_ao) ? '/AO' : '';
      chipsArr.push(`<button type="button" class="slot-chip has-norm" data-model-slot="${escHtml(m.model_id)}:pbr_normal" title="Метод 1: PBR + 4K Normal${aoTxt}">★ +4K Norm${aoTxt}</button>`);
    }
    if (hasHp) {
      chipsArr.push(`<button type="button" class="slot-chip has-hp" data-model-slot="${escHtml(m.model_id)}:pbr_highpoly" title="Метод 2: Честная High-Poly сетка + 4K PBR">💎 PBR ${fmtFaces(hpFaces) || '1.5M'}</button>`);
    }
    const slotButtons = chipsArr.join('');

    const stars = [1, 2, 3, 4, 5].map(n => `<span class="${(m.rating || 0) >= n ? 'on' : ''}" data-model-rate="${escHtml(m.model_id)}:${n}">★</span>`).join('');
    const vCount = m.version_count || (m.versions || []).length;

    return `<div class="lib-card">
      <div class="lib-card-media">
        ${thumb ? `<img src="${escHtml(thumb)}" alt="${escHtml(m.title)}" data-model-open="${escHtml(m.model_id)}" />` : '<span class="hint">нет превью</span>'}
        <span class="lib-card-thumb-badge">${escHtml(thumbBadgeLabel(m.thumb_source))}</span>
        <button class="lib-card-fav ${m.favorite ? 'on' : ''}" data-model-fav="${escHtml(m.model_id)}:${m.favorite ? 0 : 1}">${m.favorite ? '★' : '☆'}</button>
      </div>
      <div class="lib-card-body">
        <div class="lib-card-title" data-model-inspect="${escHtml(m.model_id)}" title="${escHtml(m.title)}">${escHtml(m.title)}</div>
        <div class="hint">📁 ${escHtml(m.project)} · ${pluralRu(vCount, 'версия', 'версии', 'версий')} · ${m.total_size_mb || 0} MB</div>
        <div class="lib-card-slots">${slotButtons}</div>
        <div class="lib-card-footer">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <div class="lib-stars">${stars}</div>
            <span class="hint">${escHtml((m.updated_at || '').slice(0, 16))}</span>
          </div>
          <div class="history-actions">
            <button class="btn btn-sm btn-primary" data-model-open="${escHtml(m.model_id)}">Открыть в 3D</button>
            <button class="btn btn-sm" data-model-ab="${escHtml(m.model_id)}">A/B</button>
            <button class="btn btn-sm" data-model-inspect="${escHtml(m.model_id)}">Версии (${vCount})</button>
          </div>
        </div>
      </div>
    </div>`;
  }).join('');

  grid.querySelectorAll('[data-model-open]').forEach(el => el.addEventListener('click', async () => {
    const m = models.find(x => x.model_id === el.dataset.modelOpen) || state.models.find(x => x.model_id === el.dataset.modelOpen);
    if (!m) return;
    switchWorkspace('studio');
    await openUnifiedModel(m);
  }));
  grid.querySelectorAll('[data-model-slot]').forEach(el => el.addEventListener('click', async () => {
    const [mid, slot] = el.dataset.modelSlot.split(':');
    const m = models.find(x => x.model_id === mid) || state.models.find(x => x.model_id === mid);
    if (!m) return;
    switchWorkspace('studio');
    await openUnifiedModel(m, slot);
  }));
  grid.querySelectorAll('[data-model-ab]').forEach(el => el.addEventListener('click', async () => {
    const m = models.find(x => x.model_id === el.dataset.modelAb) || state.models.find(x => x.model_id === el.dataset.modelAb);
    if (!m) return;
    const s = m.slots || {};
    const primarySlot = s.textured ? 'textured' : (s.redecode ? 'redecode' : (s.detail ? 'detail' : 'coarse'));
    const bSlot = ['detail', 'redecode', 'coarse', 'textured'].find(k => k !== primarySlot && s[k]?.url);
    state.compareB = bSlot ? { url: s[bSlot].url, label: `${m.title} · ${roleLabel(bSlot)}` } : null;
    switchWorkspace('studio');
    await openUnifiedModel(m, primarySlot);
    if (!state.splitEnabled) await toggleSplitCompare();
    else await loadSecondaryComparison();
  }));
  grid.querySelectorAll('[data-model-inspect]').forEach(el => el.addEventListener('click', () => {
    const m = models.find(x => x.model_id === el.dataset.modelInspect) || state.models.find(x => x.model_id === el.dataset.modelInspect);
    if (m) openModelInspector(m);
  }));
  grid.querySelectorAll('[data-model-fav]').forEach(el => el.addEventListener('click', async () => {
    const [mid, val] = el.dataset.modelFav.split(':');
    await patchModelMeta(mid, { favorite: val === '1' });
    await refreshModelsData();
    renderRightAssetRail();
    refreshLibrary();
  }));
  grid.querySelectorAll('[data-model-rate]').forEach(el => el.addEventListener('click', async () => {
    const [mid, r] = el.dataset.modelRate.split(':');
    await patchModelMeta(mid, { rating: Number(r) });
    await refreshModelsData();
    refreshLibrary();
  }));
}

async function patchModelMeta(modelId, updates) {
  await api(`/api/library/models/${encodeURIComponent(modelId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(updates),
  });
}

async function refreshFlatLibrary(seq = ++state.libRefreshSeq) {
  const qs = new URLSearchParams({
    project: state.libProject,
    q: $('libSearch').value,
    kind: $('libFilterKind').value,
    preset: $('libFilterPreset').value,
    sort: $('libSort').value,
    favorite_only: $('libFavOnly').checked ? 'true' : 'false',
  });
  const data = await api(`/api/library/items?${qs}`);
  if (seq !== state.libRefreshSeq) return;
  const items = data.items || [];
  $('libCountTxt').textContent = pluralRu(items.length, 'запуск', 'запуска', 'запусков');
  const grid = $('libItemsGrid');
  if (!items.length) {
    grid.innerHTML = '<div class="lib-empty"><b>Запуски не найдены</b></div>';
    return;
  }

  grid.innerHTML = items.map(j => {
    const thumb = j.urls?.thumb || j.urls?.canvas_preview || j.urls?.input_image || '';
    const ms = j.mesh_stats?.detail || j.mesh_stats?.textured || j.mesh_stats?.coarse || {};
    const stars = [1, 2, 3, 4, 5].map(n => `<span class="${(j.rating || 0) >= n ? 'on' : ''}" data-rate="${j.job_id}:${n}">★</span>`).join('');
    return `<div class="lib-card">
      <div class="lib-card-media">
        ${thumb ? `<img src="${escHtml(thumb)}" data-open="${escHtml(j.job_id)}" />` : ''}
        <span class="lib-card-thumb-badge">${escHtml(thumbBadgeLabel(j.thumb_source))}</span>
        <button class="lib-card-fav ${j.favorite ? 'on' : ''}" data-fav="${escHtml(j.job_id)}:${j.favorite ? 0 : 1}">${j.favorite ? '★' : '☆'}</button>
      </div>
      <div class="lib-card-body">
        <div class="lib-card-title" data-open="${escHtml(j.job_id)}">${escHtml(j.title || j.job_id)}</div>
        <div class="hint">📁 ${escHtml(j.project)} · ${escHtml(j.kind.toUpperCase())} · ${fmtFaces(ms.faces)} △${j.timings?.total ? ` · ${j.timings.total}с` : ''}</div>
        <div class="lib-card-footer">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <div class="lib-stars">${stars}</div>
            <span class="hint">${escHtml((j.created_at || '').slice(0, 16))}</span>
          </div>
          <div class="history-actions">
            <button class="btn btn-sm btn-primary" data-open="${escHtml(j.job_id)}">3D</button>
            <button class="btn btn-sm" data-cmp-b="${escHtml(j.job_id)}">A/B</button>
            <button class="btn btn-sm" data-edit="${escHtml(j.job_id)}">✎</button>
            <a class="btn btn-sm" href="/api/library/items/${escHtml(j.job_id)}/zip" style="text-decoration:none">ZIP</a>
            <button class="btn btn-sm" data-folder="${escHtml(j.job_id)}">📂</button>
            <button class="btn btn-sm btn-danger" data-del="${escHtml(j.job_id)}">✕</button>
          </div>
        </div>
      </div>
    </div>`;
  }).join('');

  grid.querySelectorAll('[data-open]').forEach(el => el.addEventListener('click', async () => {
    const j = items.find(x => x.job_id === el.dataset.open);
    if (!j) return;
    switchWorkspace('studio');
    await openJob(j, findModelForJob(j.job_id));
  }));
  grid.querySelectorAll('[data-cmp-b]').forEach(el => el.addEventListener('click', async () => {
    const j = items.find(x => x.job_id === el.dataset.cmpB);
    const url = j?.urls?.textured_glb || j?.urls?.detail_glb || j?.urls?.coarse_glb;
    if (!url) return toast('Нет GLB', 'err');
    state.compareB = { url, label: j.title || j.job_id };
    switchWorkspace('studio');
    if (!state.splitEnabled) await toggleSplitCompare();
    else await loadSecondaryComparison();
  }));
  grid.querySelectorAll('[data-fav]').forEach(el => el.addEventListener('click', async () => {
    const [id, v] = el.dataset.fav.split(':');
    await api(`/api/library/items/${id}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ favorite: v === '1' }) });
    refreshLibrary();
  }));
  grid.querySelectorAll('[data-rate]').forEach(el => el.addEventListener('click', async () => {
    const [id, r] = el.dataset.rate.split(':');
    await api(`/api/library/items/${id}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ rating: Number(r) }) });
    refreshLibrary();
  }));
  grid.querySelectorAll('[data-edit]').forEach(el => el.addEventListener('click', () => openEditModal(items.find(x => x.job_id === el.dataset.edit))));
  grid.querySelectorAll('[data-folder]').forEach(el => el.addEventListener('click', () => {
    const j = items.find(x => x.job_id === el.dataset.folder);
    api('/api/open_folder', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: j.folder_path }) });
  }));
  grid.querySelectorAll('[data-del]').forEach(el => el.addEventListener('click', async () => {
    await api(`/api/library/items/${el.dataset.del}`, { method: 'DELETE' });
    await Promise.all([refreshLibrary(), refreshJobs(), refreshModelsData()]);
    renderRightAssetRail();
  }));
}

function openEditModal(j) {
  if (!j) return;
  $('editJobId').value = j.job_id;
  $('editTitle').value = j.title || '';
  $('editProject').value = j.project || 'default';
  $('editTags').value = (j.tags || []).join(', ');
  $('editNotes').value = j.notes || '';
  $('libEditModal').classList.remove('hidden');
}

// ==================== MODEL INSPECTOR MODAL ====================
function openModelInspector(model, selectJobId = null) {
  state.inspectorModel = model;
  const versions = model.versions || [];
  const selected = versions.find(v => v.job_id === selectJobId)
    || versions.find(v => v.job_id === model.cover_job_id)
    || versions[0];
  state.inspectorJobId = selected?.job_id || null;

  $('inspProject').textContent = model.project || 'default';
  $('inspTitle').textContent = model.title || model.model_id;
  $('inspMetaSummary').textContent = `${pluralRu(versions.length, 'версия', 'версии', 'версий')} · ${model.total_size_mb || 0} MB`;

  const listEl = $('inspVersionList');
  listEl.innerHTML = versions.map(v => {
    const ms = v.mesh_stats?.textured || v.mesh_stats?.detail || v.mesh_stats?.coarse || {};
    const thumb = v.thumb_url || v.urls?.thumb || v.urls?.canvas_preview || v.urls?.input_image || '';
    const active = v.job_id === state.inspectorJobId;
    return `<div class="version-node ${active ? 'active' : ''}" data-insp-ver="${escHtml(v.job_id)}">
      ${thumb ? `<img src="${escHtml(thumb)}" alt="${escHtml(v.job_id)}" />` : '<div style="width:52px;height:52px;background:#080b12;border-radius:6px"></div>'}
      <div style="min-width:0;flex:1">
        <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap">
          <span class="badge ${v.kind === 'tex' ? 'badge-ok' : 'badge-info'}">${escHtml(roleLabel(v.stage_role || v.mode))}</span>
          ${v.preset ? `<span class="badge badge-muted">${escHtml(v.preset)}</span>` : ''}
        </div>
        <div style="font-weight:600;font-size:12px;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escHtml(v.title || v.job_id)}</div>
        <div class="hint">${fmtFaces(ms.faces)} △ · ${v.timings?.total ? `${v.timings.total}с · ` : ''}${escHtml((v.created_at || '').slice(0, 16))}</div>
      </div>
    </div>`;
  }).join('');

  listEl.querySelectorAll('[data-insp-ver]').forEach(el => {
    el.addEventListener('click', () => openModelInspector(model, el.dataset.inspVer));
  });

  renderInspectorVersionDetail(model, selected);
  $('modelInspectorModal').classList.remove('hidden');
}

function renderInspectorVersionDetail(model, v) {
  const detail = $('inspVersionDetail');
  if (!v) { detail.innerHTML = '<div class="hint">Нет данных.</div>'; return; }
  const fullJob = findJobById(v.job_id) || v;
  const u = fullJob.urls || v.urls || {};
  const glbUrl = u.textured_glb || u.detail_glb || u.coarse_glb || u.primary_mesh;
  const def = fullJob.kind === 'tex' ? (state.bootstrap?.defaults_tex || {}) : (state.bootstrap?.defaults_geo || {});
  const params = fullJob.params || {};
  const meshStats = fullJob.mesh_stats?.textured || fullJob.mesh_stats?.detail || fullJob.mesh_stats?.coarse || {};

  const paramEntries = Object.entries(params).map(([k, val]) => {
    const valStr = typeof val === 'object' ? JSON.stringify(val) : String(val);
    const isDiff = def[k] !== undefined && JSON.stringify(def[k]) !== JSON.stringify(val);
    return `<div class="param-kv ${isDiff ? 'diff' : ''}"><div class="pk">${escHtml(k)}</div><div class="pv">${escHtml(valStr)}</div></div>`;
  }).join('');

  detail.innerHTML = `
    <div class="studio-block" style="flex-direction:row;justify-content:space-between;align-items:center;flex-wrap:wrap">
      <div>
        <div style="font-weight:700;font-size:13px">${escHtml(fullJob.title || fullJob.job_id)}</div>
        <div class="hint" style="font-family:var(--mono)">${escHtml(fullJob.job_id)}</div>
      </div>
      <div class="history-actions">
        ${glbUrl ? `<button class="btn btn-sm btn-primary" id="ivLoad3D">На 3D-сцену</button>` : ''}
        ${glbUrl ? `<button class="btn btn-sm" id="ivSetB">В окно B</button>` : ''}
        ${glbUrl ? `<a class="btn btn-sm" href="${escHtml(glbUrl)}" download style="text-decoration:none">⬇ GLB</a>` : ''}
        <button class="btn btn-sm" id="ivEditMeta">✎ Имя/теги</button>
        <a class="btn btn-sm" href="/api/library/items/${escHtml(fullJob.job_id)}/zip" style="text-decoration:none">ZIP</a>
        <button class="btn btn-sm btn-danger" id="ivDelete">Удалить</button>
      </div>
    </div>
    <div class="param-kv-grid">
      ${fullJob.timings?.total !== undefined ? `<div class="param-kv"><div class="pk">Время</div><div class="pv">${fullJob.timings.total} с</div></div>` : ''}
      ${meshStats.faces !== undefined ? `<div class="param-kv"><div class="pk">Грани / Вершины</div><div class="pv">${Number(meshStats.faces).toLocaleString()} / ${Number(meshStats.vertices || 0).toLocaleString()}</div></div>` : ''}
      ${meshStats.watertight !== undefined ? `<div class="param-kv"><div class="pk">Watertight</div><div class="pv">${meshStats.watertight ? 'YES' : 'NO'}</div></div>` : ''}
    </div>
    <div>
      <div style="font-weight:700;font-size:11.5px;margin-bottom:6px">Параметры запуска (бирюзовым выделены отличия от базовых)</div>
      <div class="param-kv-grid" style="max-height:320px;overflow-y:auto">${paramEntries}</div>
    </div>`;

  $('ivLoad3D')?.addEventListener('click', async () => {
    $('modelInspectorModal').classList.add('hidden');
    switchWorkspace('studio');
    await openJob(fullJob, model);
  });
  $('ivSetB')?.addEventListener('click', async () => {
    state.compareB = { url: glbUrl, label: `${fullJob.title || fullJob.job_id}` };
    $('modelInspectorModal').classList.add('hidden');
    switchWorkspace('studio');
    if (!state.splitEnabled) await toggleSplitCompare();
    else await loadSecondaryComparison();
  });
  $('ivEditMeta')?.addEventListener('click', () => openEditModal(fullJob));
  $('ivDelete')?.addEventListener('click', async () => {
    await api(`/api/library/items/${fullJob.job_id}`, { method: 'DELETE' });
    toast(`Удалено: ${fullJob.job_id}`, 'info');
    await Promise.all([refreshLibrary(), refreshJobs(), refreshModelsData()]);
    renderRightAssetRail();
    const upd = state.models.find(x => x.model_id === model.model_id);
    if (upd && upd.versions?.length) openModelInspector(upd);
    else $('modelInspectorModal').classList.add('hidden');
  });
}

// ==================== SYSTEM, AUDIT & TELEMETRY ====================
async function saveSettings() {
  try {
    const res = await api('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(readSettingsUI()),
    });
    renderModelsStatus(res.models);
    toast('Настройки сохранены', 'ok');
  } catch (e) { toast(e.message, 'err'); }
}

function updateHfBadge(present) {
  const b = $('hfTokenBadge');
  b.textContent = present ? 'АВТОРИЗОВАН' : 'НЕТ ТОКЕНА';
  b.className = `badge ${present ? 'badge-ok' : 'badge-err'}`;
}

function renderDrives(drives) {
  $('driveBars').innerHTML = (drives || []).map(d => {
    const used = Math.max(0, d.total_gb - d.free_gb);
    const pct = d.total_gb ? Math.round((used / d.total_gb) * 100) : 0;
    const cls = d.free_gb < 20 ? 'err' : (d.free_gb < 45 ? 'warn' : '');
    return `<div class="drive-bar-row">
      <b>${escHtml(d.drive)}</b>
      <div class="meter-bar" style="width:100%"><div class="meter-fill ${cls}" style="width:${pct}%"></div></div>
      <span style="text-align:right;font-family:var(--mono);font-size:10.5px">${d.free_gb} GB своб.</span>
    </div>`;
  }).join('');
}

function renderModelsStatus(models) {
  const wrap = $('modelsList');
  wrap.innerHTML = '';
  for (const [key, m] of Object.entries(models || {})) {
    const row = document.createElement('div');
    row.className = 'model-row';
    const actionsHtml = m.local_only
      ? `<span class="badge badge-ok">ЛОКАЛЬНО В MODELS/</span>`
      : `<div style="display:flex;gap:5px">
          <a class="btn btn-xs" href="${escHtml(m.url)}" target="_blank" style="text-decoration:none">HF ↗</a>
          <button class="btn btn-xs btn-primary" data-dl="${escHtml(key)}">${m.downloaded ? 'Проверить' : 'Скачать'}</button>
        </div>`;
    row.innerHTML = `
      <div class="model-head">
        <div>
          <b>${escHtml(m.label)}</b>
          <span class="badge ${m.downloaded ? 'badge-ok' : 'badge-info'}">${m.downloaded ? `ГОТОВО (${m.local_size_gb} GiB)` : `${m.size_gb} GiB`}</span>
        </div>
        ${actionsHtml}
      </div>
      <div class="hint">${escHtml(m.description)}</div>
      <div class="hint" style="font-family:var(--mono)">${escHtml(m.local_dir)}</div>`;
    wrap.appendChild(row);
  }
  wrap.querySelectorAll('[data-dl]').forEach(b => b.addEventListener('click', async () => {
    try {
      const r = await api('/api/hf/download', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key: b.dataset.dl }) });
      toast(`Загрузка -> ${r.target_dir}`);
    } catch (e) { toast(e.message, 'err'); }
  }));
}

function renderAuditTable(items, query, statusFilter) {
  const q = (query || '').trim().toLowerCase();
  const st = (statusFilter || '').trim();
  const filtered = (items || []).filter(it => {
    if (st && (it.status || 'integrated') !== st) return false;
    if (q && !`${it.category} ${it.name} ${it.where} ${it.default} ${it.impact}`.toLowerCase().includes(q)) return false;
    return true;
  });
  $('auditTbody').innerHTML = filtered.map(it => {
    const s = it.status || 'integrated';
    const sCls = s === 'integrated' ? 'badge-ok' : (s === 'runtime_config' ? 'badge-info' : 'badge-muted');
    return `<tr>
      <td><span class="badge badge-muted">${escHtml(it.category)}</span></td>
      <td><code>${escHtml(it.name)}</code></td>
      <td><span class="badge ${sCls}">${escHtml(s)}</span></td>
      <td style="font-family:var(--mono);font-size:10.5px;color:var(--text-dim)">${escHtml(it.where)}</td>
      <td style="font-family:var(--mono);font-size:11px">${escHtml(it.default)}</td>
      <td>${escHtml(it.impact)}</td>
    </tr>`;
  }).join('');
}

function buildCurlSnippet() {
  return `# 1. Пресеты, возможности, CuMesh GPU и MCP
curl -s http://127.0.0.1:7868/api/capabilities
curl -s http://127.0.0.1:7868/api/presets

# 2. Генерация 3D геометрии (с опциональным CFG Rescale)
curl -s -X POST http://127.0.0.1:7868/api/geo/run -H "Content-Type: application/json" \\
  -d '{"preset":"for_texture_100k","test_input_slug":"space_orc_head","project":"space_orc_head"}'

# 3. CuMesh GPU: выдавить 4K Normal Map в 3D-рельеф (Gauss-Newton)
curl -s -X POST http://127.0.0.1:7868/api/tex/unbake_relief -H "Content-Type: application/json" \\
  -d '{"job_id":"<TEX_JOB_ID>","solver":"gn","max_levels":2}'

# 4. CuMesh GPU: ремонт/QEM или Dual Contouring водонепроницаемый ремеш
curl -s -X POST http://127.0.0.1:7868/api/mesh/postprocess -H "Content-Type: application/json" \\
  -d '{"job_id":"<JOB_ID>","mode":"repair","target_faces":0,"taubin_iters":2}'`;
}

function buildPythonSnippet() {
  return `import requests
BASE = "http://127.0.0.1:7868"
# Также доступен проектный MCP-сервер: tools/kandinsky3d_studio_mcp.py (11 инструментов)
ub = requests.post(f"{BASE}/api/tex/unbake_relief", json={
    "job_id": "<TEX_JOB_ID>",
    "solver": "gn",
    "max_levels": 2,
}).json()
pp = requests.post(f"{BASE}/api/mesh/postprocess", json={
    "job_id": "<JOB_ID>",
    "mode": "remesh_dc",
    "remesh_resolution": 384,
}).json()`;
}

async function loadAgentInfo() {
  try { state.capabilities = await api('/api/capabilities'); } catch { state.capabilities = {}; }
  try { state.presetsCatalog = await api('/api/presets'); } catch { state.presetsCatalog = {}; }
  const geoPresets = state.presetsCatalog.presets_geo || state.bootstrap?.presets_geo || {};
  const texPresets = state.presetsCatalog.presets_tex || state.bootstrap?.presets_tex || {};
  const ppPresets = state.presetsCatalog.presets_postprocess || getPostprocessPresets();
  const ubPresets = state.presetsCatalog.presets_unbake || getUnbakePresets();
  const targetUrl = state.capabilities?.service?.target_url || 'http://127.0.0.1:7868';
  const cm = state.capabilities?.cumesh || {};
  const cmBadge = cm.available
    ? `<span class="badge badge-ok">CuMesh ${escHtml(cm.version || '0.0.2')} GPU ✓</span>`
    : '<span class="badge badge-warn">CuMesh: перезапустите Studio</span>';
  const mcps = state.capabilities?.mcp_servers || [
    { name: 'kandinsky3d-studio', script: 'tools/kandinsky3d_studio_mcp.py' },
    { name: 'kandinsky3d-geo-funes', script: 'tools/funes_pro_mcp.py' },
  ];
  const mcpLine = mcps.map(m => `<code>${escHtml(m.name)}</code> (${escHtml(m.script)})`).join(' · ');

  $('agentCapabilitiesSummary').innerHTML = `
    <div><b>Адрес:</b> <code>${escHtml(targetUrl)}</code> · <b>Geo:</b> ${Object.keys(geoPresets).length} · <b>Tex:</b> ${Object.keys(texPresets).length} · <b>Postprocess:</b> ${Object.keys(ppPresets).length} · <b>Unbake:</b> ${Object.keys(ubPresets).length} · ${cmBadge}</div>
    <div style="margin-top:4px"><b>Дефолты Original vs CuMesh:</b> <code>Original</code> (<code>CFG Rescale=0.0</code>, <code>Unbake=off</code>, <code>mesh_simplifier="original"</code>, postprocess <code>original</code>) — макс. мелких деталей; <code>CuMesh</code> (<code>balanced_cumesh</code>, <code>for_texture_100k_cumesh</code>, <code>cumesh_taubin0/1/2</code>) — аккуратный меш и −64% UV-швов (чуть сглаживает)</div>
    <div style="margin-top:4px"><b>API:</b> <code>/api/capabilities</code> · <code>/api/presets</code> · <code>/api/tex/unbake_relief</code> · <code>/api/mesh/postprocess</code></div>
    <div style="margin-top:4px"><b>MCP (локально в проекте):</b> ${mcpLine}</div>`;

  $('agentPresetsSummary').innerHTML = [
    ...Object.entries(geoPresets).slice(0, 6).map(([k, v]) =>
      `<div class="param-kv"><div class="pk">geo:${escHtml(k)}</div><div class="pv">${escHtml(v.target_faces || '')} · ${escHtml(v.est_time || v.estimated_time_rtx4090 || '')}</div></div>`
    ),
    ...Object.entries(texPresets).slice(0, 4).map(([k, v]) =>
      `<div class="param-kv"><div class="pk">tex:${escHtml(k)}</div><div class="pv">${escHtml(v.uv_res ? `${v.uv_res} UV` : '')} · ${escHtml(v.est_time || v.estimated_time_rtx4090 || '')}</div></div>`
    ),
  ].join('');

  $('agentSnippetsBox').textContent = `${buildCurlSnippet()}\n\n# Python:\n${buildPythonSnippet()}`;
  $('agentModalBody').innerHTML = `
    <div class="hint">${$('agentCapabilitiesSummary').innerHTML}</div>
    <div class="param-kv-grid">${$('agentPresetsSummary').innerHTML}</div>
    <pre class="code-box">${escHtml($('agentSnippetsBox').textContent)}</pre>`;
}

async function pollStatus() {
  try {
    const s = await api('/api/status');
    if (s.gpu?.available) {
      const used = s.gpu.mem_used_mb / 1024;
      const tot = s.gpu.mem_total_mb / 1024;
      const pct = Math.round((used / Math.max(tot, 1)) * 100);
      $('vramTxt').textContent = `${used.toFixed(1)}/${tot.toFixed(0)}G`;
      const vb = $('vramBar');
      vb.style.width = `${pct}%`;
      vb.className = `meter-fill ${pct > 90 ? 'err' : pct > 75 ? 'warn' : ''}`;
    }
    if (s.ram) {
      $('ramTxt').textContent = `${s.ram.used_gb}/${s.ram.total_gb}G`;
      const rb = $('ramBar');
      rb.style.width = `${s.ram.pct}%`;
      rb.className = `meter-fill ${s.ram.pct > 90 ? 'err' : s.ram.pct > 75 ? 'warn' : ''}`;
    }
    const dot = $('workerDot');
    const txt = $('workerTxt');
    if (s.worker.busy) {
      dot.className = 'status-dot busy';
      txt.textContent = s.worker.current_job?.tex_engine === 'ultratex'
        ? 'UltraTex...'
        : (s.worker.current_job?.kind === 'tex' ? 'Texturing...' : 'Generating...');
    } else if (s.worker.alive) {
      dot.className = 'status-dot ok';
      txt.textContent = s.worker.models_loaded.geo
        ? 'Geo warm'
        : (s.worker.models_loaded.ultratex ? 'UltraTex warm' : (s.worker.models_loaded.tex ? 'Tex warm' : 'Ready'));
    } else {
      dot.className = 'status-dot';
      txt.textContent = 'Idle';
    }
    renderDrives(s.drives);
    updateHfBadge(s.hf_token_present);
  } catch {}
}

init().catch(e => {
  console.error(e);
  toast(`Ошибка запуска UI: ${e.message}`, 'err');
});
