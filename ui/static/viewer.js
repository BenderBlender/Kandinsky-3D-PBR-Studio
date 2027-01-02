import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ==================== PROCEDURAL STUDIO BACKDROPS (CYCLORAMA SWEEPS) ====================
const BACKDROP_SPECS = {
  cyclorama: { mode: 'sculpt_photo' }, // Calibrated to user reference (left ~195/255, right ~114/255, floor bounce ~148/255)
  charcoal:  { top: '#252b37', mid: '#171c26', bot: '#0b0e14', glow: 'rgba(148,163,184,0.12)' },
  tripo:     { top: '#162032', mid: '#0d1320', bot: '#06090f', glow: 'rgba(45,212,191,0.10)' },
  warm_gray: { top: '#a79f96', mid: '#847d75', bot: '#5c5751', glow: 'rgba(255,244,232,0.34)' },
  obsidian:  { top: '#090b10', mid: '#06070b', bot: '#030406', glow: 'rgba(255,255,255,0.03)' },
};

function createCycloramaBackdrop(key = 'cyclorama') {
  const spec = BACKDROP_SPECS[key] || BACKDROP_SPECS.charcoal;
  const w = 1024;
  const h = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');

  if (spec.mode === 'sculpt_photo') {
    // Diagonal-horizontal photographic cyclorama calibrated by GPT-6.3-Astra to match reference silhouette contrast:
    // brighter mid-left (~195/255) behind shadow-side ear, darker upper-right (~114/255) behind lit forehead,
    // and soft floor bounce lift at bottom-right (~148/255).
    const horiz = ctx.createLinearGradient(0, h * 0.35, w, h * 0.55);
    horiz.addColorStop(0.0, '#c4c6ca');
    horiz.addColorStop(0.36, '#b4b7bc');
    horiz.addColorStop(0.72, '#8b8e94');
    horiz.addColorStop(1.0, '#71747a');
    ctx.fillStyle = horiz;
    ctx.fillRect(0, 0, w, h);

    // Soft left studio wall fill glow
    const leftFill = ctx.createRadialGradient(w * 0.14, h * 0.46, w * 0.04, w * 0.18, h * 0.48, w * 0.62);
    leftFill.addColorStop(0.0, 'rgba(222, 225, 230, 0.42)');
    leftFill.addColorStop(1.0, 'rgba(222, 225, 230, 0.0)');
    ctx.fillStyle = leftFill;
    ctx.fillRect(0, 0, w, h);

    // Bottom-right cyclorama sweep floor bounce
    const floorLift = ctx.createRadialGradient(w * 0.84, h * 0.92, w * 0.03, w * 0.78, h * 0.88, w * 0.56);
    floorLift.addColorStop(0.0, 'rgba(176, 179, 184, 0.46)');
    floorLift.addColorStop(1.0, 'rgba(176, 179, 184, 0.0)');
    ctx.fillStyle = floorLift;
    ctx.fillRect(0, 0, w, h);

    // Upper-right subtle depth falloff
    const rightDepth = ctx.createRadialGradient(w * 0.92, h * 0.16, w * 0.05, w * 0.88, h * 0.22, w * 0.58);
    rightDepth.addColorStop(0.0, 'rgba(72, 75, 82, 0.34)');
    rightDepth.addColorStop(1.0, 'rgba(72, 75, 82, 0.0)');
    ctx.fillStyle = rightDepth;
    ctx.fillRect(0, 0, w, h);
  } else {
    const lin = ctx.createLinearGradient(0, 0, 0, h);
    lin.addColorStop(0.0, spec.top);
    lin.addColorStop(0.56, spec.mid);
    lin.addColorStop(1.0, spec.bot);
    ctx.fillStyle = lin;
    ctx.fillRect(0, 0, w, h);

    const rad = ctx.createRadialGradient(w * 0.64, h * 0.34, w * 0.04, w * 0.56, h * 0.44, w * 0.68);
    rad.addColorStop(0.0, spec.glow);
    rad.addColorStop(1.0, 'rgba(0,0,0,0)');
    ctx.fillStyle = rad;
    ctx.fillRect(0, 0, w, h);

    const vig = ctx.createRadialGradient(w * 0.5, h * 0.48, w * 0.28, w * 0.5, h * 0.5, w * 0.78);
    vig.addColorStop(0.0, 'rgba(0,0,0,0)');
    vig.addColorStop(1.0, 'rgba(0,0,0,0.28)');
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, w, h);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

// ==================== PROCEDURAL SOFTBOX HDRI ENVIRONMENTS (PMREM) ====================
function buildStudioEnvironment(pmrem, variant = 'softbox') {
  const envScene = new THREE.Scene();

  const configs = {
    softbox: {
      dome: 0x363a42,
      panels: [
        { pos: [4.5, 4.2, 4.0], rot: [-0.55, 0.65, 0], size: [6.0, 5.2], color: 0xfffcf8, intensity: 3.1 },
        { pos: [0.0, 6.5, 0.5], rot: [Math.PI / 2, 0, 0], size: [7.0, 7.0], color: 0xf1f5f9, intensity: 1.75 },
        { pos: [-5.2, 1.8, 2.2], rot: [0, Math.PI / 2.4, 0], size: [6.2, 5.0], color: 0xdbe4f0, intensity: 1.05 },
        { pos: [-3.2, 3.4, -4.8], rot: [0.45, -0.55, 0], size: [4.5, 3.5], color: 0xeef2ff, intensity: 1.8 },
        { pos: [0.0, -4.2, 0.0], rot: [-Math.PI / 2, 0, 0], size: [12, 12], color: 0x6b7078, intensity: 0.75 },
      ],
    },
    rim_drama: {
      dome: 0x121621,
      panels: [
        { pos: [4.8, 3.5, 3.2], rot: [-0.45, 0.8, 0], size: [4.5, 4.5], color: 0xfff1e0, intensity: 2.8 },
        { pos: [-3.6, 3.4, -4.6], rot: [0.45, -0.6, 0], size: [5.5, 4.5], color: 0x5eead4, intensity: 4.2 },
        { pos: [3.2, 2.6, -4.8], rot: [0.35, 0.55, 0], size: [4.0, 4.0], color: 0x60a5fa, intensity: 3.1 },
        { pos: [-4.8, 1.0, 2.0], rot: [0, Math.PI / 2.3, 0], size: [5.0, 4.0], color: 0x334155, intensity: 0.7 },
      ],
    },
    atelier: {
      dome: 0x414854,
      panels: [
        { pos: [5.4, 3.6, 2.5], rot: [-0.35, 1.05, 0], size: [6.5, 5.5], color: 0xf0f7ff, intensity: 3.3 },
        { pos: [0.0, 6.8, 0.0], rot: [Math.PI / 2, 0, 0], size: [8.0, 8.0], color: 0xdbeafe, intensity: 1.9 },
        { pos: [-5.0, 1.2, 1.5], rot: [0, Math.PI / 2.1, 0], size: [6.0, 5.0], color: 0xe7d8c9, intensity: 1.15 },
        { pos: [0.0, -4.0, 0.0], rot: [-Math.PI / 2, 0, 0], size: [12, 12], color: 0x857568, intensity: 0.9 },
      ],
    },
    neutral: {
      dome: 0x6e737b,
      panels: [
        { pos: [0.0, 6.2, 0.0], rot: [Math.PI / 2, 0, 0], size: [9.0, 9.0], color: 0xffffff, intensity: 1.65 },
        { pos: [5.0, 2.0, 4.0], rot: [-0.25, 0.75, 0], size: [7.0, 5.0], color: 0xf8fafc, intensity: 1.35 },
        { pos: [-5.0, 2.0, 4.0], rot: [-0.25, -0.75, 0], size: [7.0, 5.0], color: 0xf1f5f9, intensity: 1.25 },
        { pos: [0.0, 2.0, -5.5], rot: [0.2, 0, 0], size: [7.0, 5.0], color: 0xf1f5f9, intensity: 1.2 },
      ],
    },
  };

  const cfg = configs[variant] || configs.softbox;
  const dome = new THREE.Mesh(
    new THREE.SphereGeometry(14, 32, 24),
    new THREE.MeshBasicMaterial({ color: cfg.dome, side: THREE.BackSide }),
  );
  envScene.add(dome);

  for (const p of cfg.panels) {
    const col = new THREE.Color(p.color).multiplyScalar(p.intensity);
    const panel = new THREE.Mesh(
      new THREE.PlaneGeometry(p.size[0], p.size[1]),
      new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide }),
    );
    panel.position.set(p.pos[0], p.pos[1], p.pos[2]);
    panel.lookAt(0, 0, 0);
    envScene.add(panel);
  }

  const tex = pmrem.fromScene(envScene, 0.045).texture;
  dome.geometry.dispose();
  dome.material.dispose();
  envScene.traverse((o) => {
    if (o.isMesh) {
      o.geometry?.dispose();
      o.material?.dispose();
    }
  });
  return tex;
}

// ==================== HI-RES 512px MATCAPS & UV CHECKER ====================
function createMatcapTexture(variant = 'studio_grey') {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const cx = size / 2;
  const cy = size / 2;
  const r = size / 2;

  ctx.fillStyle = '#080a0f';
  ctx.fillRect(0, 0, size, size);

  if (variant === 'studio_grey') {
    // Photographic softbox grey clay MatCap
    const base = ctx.createRadialGradient(cx * 0.74, cy * 0.62, r * 0.05, cx, cy, r);
    base.addColorStop(0.0, '#e3e5e8');
    base.addColorStop(0.24, '#b8bcc2');
    base.addColorStop(0.58, '#7c8087');
    base.addColorStop(0.86, '#40444b');
    base.addColorStop(0.96, '#5c616a');
    base.addColorStop(1.0, '#2a2d33');
    ctx.fillStyle = base;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  } else if (variant === 'steel') {
    const base = ctx.createRadialGradient(cx * 0.72, cy * 0.62, r * 0.05, cx, cy, r);
    base.addColorStop(0.0, '#f8fbff');
    base.addColorStop(0.18, '#b6c4d8');
    base.addColorStop(0.45, '#59687e');
    base.addColorStop(0.75, '#232d3b');
    base.addColorStop(0.92, '#647996');
    base.addColorStop(1.0, '#10151d');
    ctx.fillStyle = base;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();

    const spec = ctx.createLinearGradient(0, size * 0.15, size, size * 0.85);
    spec.addColorStop(0.0, 'rgba(255,255,255,0)');
    spec.addColorStop(0.33, 'rgba(255,255,255,0.22)');
    spec.addColorStop(0.38, 'rgba(255,255,255,0.56)');
    spec.addColorStop(0.44, 'rgba(255,255,255,0.14)');
    spec.addColorStop(1.0, 'rgba(255,255,255,0)');
    ctx.fillStyle = spec;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  } else if (variant === 'redwax') {
    const base = ctx.createRadialGradient(cx * 0.68, cy * 0.6, r * 0.05, cx, cy, r);
    base.addColorStop(0.0, '#ffd4c4');
    base.addColorStop(0.2, '#d85b48');
    base.addColorStop(0.55, '#8f2920');
    base.addColorStop(0.84, '#46110e');
    base.addColorStop(0.95, '#6d231d');
    base.addColorStop(1.0, '#220706');
    ctx.fillStyle = base;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  } else if (variant === 'pearl') {
    const base = ctx.createRadialGradient(cx * 0.7, cy * 0.6, r * 0.04, cx, cy, r);
    base.addColorStop(0.0, '#ffffff');
    base.addColorStop(0.22, '#eef2f9');
    base.addColorStop(0.55, '#b6c3d8');
    base.addColorStop(0.82, '#6e7c96');
    base.addColorStop(0.95, '#9ab2cf');
    base.addColorStop(1.0, '#313a4b');
    ctx.fillStyle = base;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  } else {
    // Terracotta clay
    const base = ctx.createRadialGradient(cx * 0.72, cy * 0.62, r * 0.06, cx, cy, r);
    base.addColorStop(0.0, '#f4dfd3');
    base.addColorStop(0.25, '#cfa694');
    base.addColorStop(0.58, '#936a5c');
    base.addColorStop(0.85, '#47302a');
    base.addColorStop(0.96, '#6f5149');
    base.addColorStop(1.0, '#241715');
    ctx.fillStyle = base;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createUVCheckerTexture() {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const cells = 16;
  const step = size / cells;
  const quadrantColors = [
    ['#1e293b', '#2dd4bf'],
    ['#1e293b', '#f59e0b'],
    ['#1e293b', '#38bdf8'],
    ['#1e293b', '#a855f7'],
  ];

  for (let y = 0; y < cells; y++) {
    for (let x = 0; x < cells; x++) {
      const q = (y >= cells / 2 ? 2 : 0) + (x >= cells / 2 ? 1 : 0);
      const pal = quadrantColors[q];
      const even = (x + y) % 2 === 0;
      ctx.fillStyle = even ? pal[0] : pal[1];
      ctx.fillRect(x * step, y * step, step, step);
      ctx.strokeStyle = 'rgba(255,255,255,0.2)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x * step, y * step, step, step);

      if (x % 2 === 0 && y % 2 === 0) {
        ctx.fillStyle = even ? '#e2e8f0' : '#090d16';
        ctx.font = 'bold 14px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${String.fromCharCode(65 + x)}${y + 1}`, x * step + step * 0.5, y * step + step * 0.5);
      }
    }
  }

  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(size / 2, 0); ctx.lineTo(size / 2, size);
  ctx.moveTo(0, size / 2); ctx.lineTo(size, size / 2);
  ctx.stroke();
  ctx.strokeRect(2, 2, size - 4, size - 4);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

// ==================== SCREEN-SPACE MICRO-CAVITY & RIDGE SHADER HOOK ====================
function attachMicroCavityShader(material, cavityUniform, maxPositiveBoost = 0.20) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uCavity = cavityUniform;
    shader.uniforms.uCavityMaxBoost = { value: maxPositiveBoost };
    shader.fragmentShader = `uniform float uCavity;\nuniform float uCavityMaxBoost;\n` + shader.fragmentShader;
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <dithering_fragment>',
      `
      if ( uCavity > 0.001 ) {
        vec3 ndx = dFdx( normal );
        vec3 ndy = dFdy( normal );
        vec3 pdx = dFdx( -vViewPosition );
        vec3 pdy = dFdy( -vViewPosition );
        float cx = dot( ndx, pdx ) / ( length( pdx ) + 1e-5 );
        float cy = dot( ndy, pdy ) / ( length( pdy ) + 1e-5 );
        float curv = cx + cy;
        float ridgeBoost = clamp( curv * 0.20 * uCavity, -0.34, uCavityMaxBoost );
        gl_FragColor.rgb *= ( 1.0 + ridgeBoost );
      }
      #include <dithering_fragment>
      `,
    );
  };
  material.customProgramCacheKey = () => `k3d_physical_micro_cavity_v2_${maxPositiveBoost > 0.001 ? 'clay' : 'pbr'}`;
}

export const CLAY_PRESETS = {
  sculpt_grey: { color: '#858585', roughness: 0.72, sheen: 0.12, sheenColor: '#d4d4d4', clearcoat: 0.0 },
  warm_chavant: { color: '#a58e7c', roughness: 0.56, sheen: 0.32, sheenColor: '#efe0d2', clearcoat: 0.06 },
  plaster: { color: '#cfd3da', roughness: 0.84, sheen: 0.16, sheenColor: '#ffffff', clearcoat: 0.0 },
  dark_graphite: { color: '#474d59', roughness: 0.46, sheen: 0.34, sheenColor: '#a4bad2', clearcoat: 0.09 },
};

export const STUDIO_LOOKS = {
  sculpt_ref: {
    mode: 'clay',
    clayPreset: 'sculpt_grey',
    background: 'cyclorama',
    lighting: 'sculpt_ref',
    envMap: 'softbox',
    toneMapping: 'agx',
    exposure: 1.01,
    envIntensity: 0.34,
    lightAzimuth: 0,
    keyElevation: 38,
    keyIntensity: 2.78,
    fillIntensity: 0.26,
    rimIntensity: 0.48,
    aoEnabled: true,
    aoIntensity: 0.82,
    aoRadius: 0.18,
    cavity: 0.36,
    shadowsEnabled: true,
    shadowSoftness: 5.2,
    floorShadowOpacity: 0.27,
  },
  tripo_pbr: {
    mode: 'pbr',
    clayPreset: 'sculpt_grey',
    background: 'charcoal',
    lighting: 'studio',
    envMap: 'softbox',
    toneMapping: 'agx',
    exposure: 1.06,
    envIntensity: 0.85,
    lightAzimuth: 0,
    keyElevation: 42,
    keyIntensity: 2.42,
    fillIntensity: 0.74,
    rimIntensity: 0.98,
    aoEnabled: true,
    aoIntensity: 0.88,
    aoRadius: 0.22,
    cavity: 0.35,
    shadowsEnabled: true,
    shadowSoftness: 4.2,
    floorShadowOpacity: 0.26,
  },
  warm_sculpt: {
    mode: 'clay',
    clayPreset: 'warm_chavant',
    background: 'warm_gray',
    lighting: 'warm',
    envMap: 'atelier',
    toneMapping: 'agx',
    exposure: 1.06,
    envIntensity: 0.65,
    lightAzimuth: 0,
    keyElevation: 42,
    keyIntensity: 2.35,
    fillIntensity: 0.55,
    rimIntensity: 1.25,
    aoEnabled: true,
    aoIntensity: 0.90,
    aoRadius: 0.20,
    cavity: 0.45,
    shadowsEnabled: true,
    shadowSoftness: 4.8,
    floorShadowOpacity: 0.26,
  },
  cinema_rim: {
    mode: null,
    clayPreset: 'dark_graphite',
    background: 'obsidian',
    lighting: 'rim',
    envMap: 'rim_drama',
    toneMapping: 'agx',
    exposure: 1.10,
    envIntensity: 0.72,
    lightAzimuth: 0,
    keyElevation: 40,
    keyIntensity: 1.95,
    fillIntensity: 0.32,
    rimIntensity: 2.85,
    aoEnabled: true,
    aoIntensity: 0.95,
    aoRadius: 0.22,
    cavity: 0.40,
    shadowsEnabled: true,
    shadowSoftness: 4.4,
    floorShadowOpacity: 0.30,
  },
};

function disposeMaterial(mat) {
  if (!mat) return;
  const list = Array.isArray(mat) ? mat : [mat];
  for (const m of list) {
    if (!m) continue;
    for (const key of Object.keys(m)) {
      const val = m[key];
      if (val && val.isTexture) val.dispose();
    }
    m.dispose?.();
  }
}

// ==================== SINGLE VIEWPORT SCENE PANE ====================
function createScenePane(container) {
  const scene = new THREE.Scene();

  // 28 deg (~85mm portrait lens) eliminates wide-angle distortion on faces/sculpts!
  const camera = new THREE.PerspectiveCamera(28, 1, 0.12, 18);
  camera.position.set(2.35, 1.08, 2.95);

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.06;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  container.appendChild(renderer.domElement);

  // Pre-build backdrops & Softbox HDRI environments
  const backdrops = {
    cyclorama: createCycloramaBackdrop('cyclorama'),
    charcoal: createCycloramaBackdrop('charcoal'),
    tripo: createCycloramaBackdrop('tripo'),
    warm_gray: createCycloramaBackdrop('warm_gray'),
    obsidian: createCycloramaBackdrop('obsidian'),
  };
  scene.background = backdrops.charcoal;

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envMaps = {
    softbox: buildStudioEnvironment(pmrem, 'softbox'),
    rim_drama: buildStudioEnvironment(pmrem, 'rim_drama'),
    atelier: buildStudioEnvironment(pmrem, 'atelier'),
    neutral: buildStudioEnvironment(pmrem, 'neutral'),
  };
  scene.environment = envMaps.softbox;
  scene.environmentIntensity = 0.85;

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.065;
  controls.autoRotateSpeed = 1.6;
  controls.target.set(0, 0.02, 0);

  // Circular radial-faded ground shadow catcher (strictly inside shadow frustum & excluded from GTAO G-buffer!)
  // Uses custom GLSL radial falloff because THREE.ShadowMaterial in r170 ignores standard alphaMap.
  const floorGroup = new THREE.Group();
  const shadowMat = new THREE.ShadowMaterial({
    color: 0x000000,
    opacity: 0.26,
    transparent: true,
    depthWrite: false,
  });
  shadowMat.onBeforeCompile = (shader) => {
    shader.vertexShader = 'varying vec2 vFloorXY;\n' + shader.vertexShader;
    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      '#include <begin_vertex>\n  vFloorXY = position.xy;',
    );
    shader.fragmentShader = 'varying vec2 vFloorXY;\n' + shader.fragmentShader;
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <tonemapping_fragment>',
      'float k3dFloorFade = 1.0 - smoothstep(1.05, 1.83, length(vFloorXY));\n  gl_FragColor.a *= k3dFloorFade;\n  #include <tonemapping_fragment>',
    );
  };
  shadowMat.customProgramCacheKey = () => 'k3d_radial_shadow_v1';

  const shadowCatcher = new THREE.Mesh(
    new THREE.CircleGeometry(1.85, 64),
    shadowMat,
  );
  shadowCatcher.rotation.x = -Math.PI / 2;
  shadowCatcher.receiveShadow = true;
  shadowCatcher.castShadow = false;
  shadowCatcher.userData.excludeFromAO = true;

  const grid = new THREE.GridHelper(3.4, 24, 0x2dd4bf, 0x242e42);
  grid.position.y = 0.002;
  if (Array.isArray(grid.material)) {
    grid.material.forEach((m, idx) => {
      m.transparent = true;
      m.opacity = idx === 0 ? 0.22 : 0.25;
    });
  } else {
    grid.material.transparent = true;
    grid.material.opacity = 0.24;
  }
  grid.visible = false;

  floorGroup.add(shadowCatcher, grid);
  floorGroup.position.y = -0.55;
  scene.add(floorGroup);

  // 3-Point Photographic Studio Light Rig with 2048x2048 Soft Shadows
  // Key light azimuth separated to +86 deg (right cross-light relative to 38 deg 3/4 camera!)
  const lightRig = new THREE.Group();
  scene.add(lightRig);

  const lights = {
    hemi: new THREE.HemisphereLight(0xf3f6fb, 0x484c54, 0.54),
    key: new THREE.DirectionalLight(0xfffdf9, 2.48),
    fill: new THREE.DirectionalLight(0xdce6f5, 0.66),
    rim: new THREE.DirectionalLight(0xf1f5f9, 0.78),
  };

  lights.key.castShadow = true;
  lights.key.shadow.mapSize.set(2048, 2048);
  lights.key.shadow.camera.near = 0.5;
  lights.key.shadow.camera.far = 12.0;
  lights.key.shadow.camera.left = -2.1;
  lights.key.shadow.camera.right = 2.1;
  lights.key.shadow.camera.top = 2.1;
  lights.key.shadow.camera.bottom = -2.1;
  lights.key.shadow.bias = -0.00025;
  lights.key.shadow.normalBias = 0.0045;
  lights.key.shadow.radius = 4.2;

  let keyElevationDeg = 42;
  let keyAzimuthOffsetDeg = 86;
  function updateKeyPosition() {
    const el = (keyElevationDeg * Math.PI) / 180;
    const az = (keyAzimuthOffsetDeg * Math.PI) / 180;
    const dist = 5.0;
    lights.key.position.set(
      dist * Math.cos(el) * Math.sin(az),
      dist * Math.sin(el),
      dist * Math.cos(el) * Math.cos(az),
    );
  }
  updateKeyPosition();
  lights.fill.position.set(-3.6, 1.3, 3.0);
  lights.rim.position.set(-3.2, 2.5, -3.4);

  scene.add(lights.hemi);
  lightRig.add(lights.key, lights.fill, lights.rim);

  // Sculptor's Physical Clay Shader + Refined Micro-Cavity Uniform
  const cavityUniform = { value: 0.30 };
  const clayMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(CLAY_PRESETS.sculpt_grey.color),
    roughness: CLAY_PRESETS.sculpt_grey.roughness,
    metalness: 0.0,
    ior: 1.43,
    reflectivity: 0.35,
    sheen: CLAY_PRESETS.sculpt_grey.sheen,
    sheenRoughness: 0.68,
    sheenColor: new THREE.Color(CLAY_PRESETS.sculpt_grey.sheenColor),
    clearcoat: CLAY_PRESETS.sculpt_grey.clearcoat,
    clearcoatRoughness: 0.55,
    side: THREE.DoubleSide,
  });
  attachMicroCavityShader(clayMat, cavityUniform);

  const matcapTextures = {
    studio_grey: createMatcapTexture('studio_grey'),
    clay: createMatcapTexture('clay'),
    redwax: createMatcapTexture('redwax'),
    steel: createMatcapTexture('steel'),
    pearl: createMatcapTexture('pearl'),
  };
  const uvCheckerTex = createUVCheckerTexture();

  const normalMat = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
  const xrayMat = new THREE.ShaderMaterial({
    uniforms: {
      uNearColor: { value: new THREE.Color(0x2563eb) },
      uFarColor: { value: new THREE.Color(0x38bdf8) },
      uRimColor: { value: new THREE.Color(0xf97316) },
    },
    vertexShader: `
      varying vec3 vWorldNormal;
      varying vec3 vViewDir;
      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vViewDir = normalize(cameraPosition - worldPos.xyz);
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: `
      uniform vec3 uNearColor;
      uniform vec3 uFarColor;
      uniform vec3 uRimColor;
      varying vec3 vWorldNormal;
      varying vec3 vViewDir;
      void main() {
        float ndotv = abs(dot(normalize(vWorldNormal), normalize(vViewDir)));
        float fresnel = pow(clamp(1.0 - ndotv, 0.0, 1.0), 1.6);
        vec3 baseCol = mix(uNearColor * 0.24, uFarColor * 0.45, fresnel);
        vec3 col = baseCol + uRimColor * pow(fresnel, 3.0) * 0.55;
        float alpha = clamp(0.14 + 0.58 * fresnel, 0.0, 0.85);
        gl_FragColor = vec4(col * alpha, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  const matcapMat = new THREE.MeshMatcapMaterial({
    matcap: matcapTextures.studio_grey,
    side: THREE.DoubleSide,
  });
  const uvMat = new THREE.MeshStandardMaterial({
    map: uvCheckerTex,
    roughness: 0.62,
    metalness: 0.04,
    side: THREE.DoubleSide,
  });
  const wireOverlayMat = new THREE.MeshBasicMaterial({
    color: 0x1e293b,
    wireframe: true,
    transparent: true,
    opacity: 0.28,
    depthTest: true,
  });

  const root = new THREE.Group();
  scene.add(root);

  // ==================== POST-PROCESSING: 4x MSAA + GTAO + AgX OUTPUT ====================
  const initW = Math.max(container.clientWidth, 64);
  const initH = Math.max(container.clientHeight, 64);
  const msaaTarget = new THREE.WebGLRenderTarget(initW, initH, {
    type: THREE.HalfFloatType,
    samples: 4,
  });
  const composer = new EffectComposer(renderer, msaaTarget);
  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  const gtaoPass = new GTAOPass(scene, camera, initW, initH);
  gtaoPass.output = GTAOPass.OUTPUT.Default;
  gtaoPass.blendIntensity = 0.78;
  gtaoPass.updateGtaoMaterial({
    radius: 0.22,
    distanceExponent: 1.35,
    thickness: 0.5,
    scale: 1.0,
    samples: 16,
    distanceFallOff: 1.0,
    screenSpaceRadius: false,
  });
  gtaoPass.updatePdMaterial({
    lumaPhi: 10,
    depthPhi: 2,
    normalPhi: 3,
    radius: 7,
    radiusExponent: 2,
    rings: 2,
    samples: 16,
  });
  gtaoPass.setSceneClipBox(
    new THREE.Box3(new THREE.Vector3(-1.6, -1.6, -1.6), new THREE.Vector3(1.6, 1.6, 1.6)),
  );

  // CRITICAL ASTRA FIX: Temporarily null `scene.background` during GTAO normal/depth override pass!
  // Otherwise Three.js r170 WebGLBackground draws its internal 2x2 background quad with `scene.overrideMaterial`
  // (`MeshNormalMaterial`), projecting a 2x2 3D wall right through the origin in the GTAO G-buffer!
  let savedBgForAO = null;
  const origOverrideVis = gtaoPass.overrideVisibility.bind(gtaoPass);
  const origRestoreVis = gtaoPass.restoreVisibility.bind(gtaoPass);
  gtaoPass.overrideVisibility = () => {
    savedBgForAO = scene.background;
    scene.background = null;
    origOverrideVis();
    scene.traverse((obj) => {
      if (obj.userData?.excludeFromAO && obj.visible) {
        gtaoPass._visibilityCache.set(obj, true);
        obj.visible = false;
      }
    });
  };
  gtaoPass.restoreVisibility = () => {
    origRestoreVis();
    scene.background = savedBgForAO;
    savedBgForAO = null;
  };
  composer.addPass(gtaoPass);

  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  const originalMats = new Map();
  const flatMats = new Map();
  const originalSides = new Map();
  const wireOverlays = [];
  let currentMode = 'pbr';
  let savedToneMapping = renderer.toneMapping;
  let currentEnvIntensity = 0.85;
  let currentDoubleSide = true;
  let currentMatcapVariant = 'studio_grey';
  let currentHasUV = true;
  let aoEnabled = true;
  let aoIntensity = 0.88;
  let currentMeshStats = { vertices: 0, faces: 0, hasUV: true, uvMeshCount: 0, meshCount: 0 };

  const resize = () => {
    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(dpr);
    renderer.setSize(w, h, false);
    composer.setPixelRatio(dpr);
    composer.setSize(w, h);
    gtaoPass.setSize(Math.max(Math.round(w * dpr), 1), Math.max(Math.round(h * dpr), 1));
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
  };

  function clearModel() {
    const geometries = new Set();
    const materials = new Set();
    root.traverse((obj) => {
      if (obj.isMesh) {
        if (obj.geometry) geometries.add(obj.geometry);
        if (!obj.userData.isWireOverlay && originalMats.has(obj)) {
          materials.add(originalMats.get(obj));
        }
      }
    });
    while (root.children.length) root.remove(root.children[0]);
    for (const g of geometries) g.dispose();
    for (const m of materials) disposeMaterial(m);
    for (const fm of flatMats.values()) {
      const fl = Array.isArray(fm) ? fm : [fm];
      for (const f of fl) f?.dispose?.();
    }
    originalMats.clear();
    flatMats.clear();
    originalSides.clear();
    wireOverlays.length = 0;
    currentMeshStats = { vertices: 0, faces: 0, hasUV: true, uvMeshCount: 0, meshCount: 0 };
  }

  function applySideAndEnvToOriginal(mat) {
    if (!mat) return;
    const list = Array.isArray(mat) ? mat : [mat];
    for (const m of list) {
      if (!m) continue;
      if (!originalSides.has(m)) originalSides.set(m, m.side);
      m.side = currentDoubleSide ? THREE.DoubleSide : originalSides.get(m);
      if ('envMapIntensity' in m) m.envMapIntensity = currentEnvIntensity;
      m.needsUpdate = true;
    }
  }

  function getOrCreateFlatMat(obj) {
    if (flatMats.has(obj)) return flatMats.get(obj);
    const orig = originalMats.get(obj) || obj.material;
    const makeOne = (m) => {
      if (!m) return new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false, side: currentDoubleSide ? THREE.DoubleSide : THREE.FrontSide });
      const tex = m.map || null;
      const baseColor = tex ? new THREE.Color(0xffffff) : (m.color ? m.color.clone() : new THREE.Color(0x9ca3af));
      const baseSide = originalSides.get(m) ?? m.side ?? THREE.FrontSide;
      return new THREE.MeshBasicMaterial({
        map: tex,
        color: baseColor,
        vertexColors: Boolean(m.vertexColors),
        transparent: Boolean(m.transparent),
        opacity: typeof m.opacity === 'number' ? m.opacity : 1.0,
        alphaTest: m.alphaTest || 0,
        side: currentDoubleSide ? THREE.DoubleSide : baseSide,
        toneMapped: false,
      });
    };
    const fm = Array.isArray(orig) ? orig.map(makeOne) : makeOne(orig);
    flatMats.set(obj, fm);
    return fm;
  }

  function syncGTAOState() {
    if (currentMode === 'ao') {
      gtaoPass.enabled = true;
      gtaoPass.output = GTAOPass.OUTPUT.Denoise;
      gtaoPass.blendIntensity = 1.0;
    } else if (['flat', 'normal', 'uv', 'xray'].includes(currentMode)) {
      gtaoPass.enabled = false;
      gtaoPass.output = GTAOPass.OUTPUT.Default;
    } else {
      gtaoPass.enabled = aoEnabled && aoIntensity > 0.01;
      gtaoPass.output = GTAOPass.OUTPUT.Default;
      gtaoPass.blendIntensity = aoIntensity;
    }
  }

  function applyMode(mode) {
    const prevMode = currentMode;
    currentMode = mode;
    if (mode === 'flat' && prevMode !== 'flat') {
      savedToneMapping = renderer.toneMapping;
      renderer.toneMapping = THREE.NoToneMapping;
    } else if (mode !== 'flat' && prevMode === 'flat') {
      renderer.toneMapping = savedToneMapping;
    }
    for (const o of wireOverlays) o.visible = (mode === 'wire');

    clayMat.side = currentDoubleSide ? THREE.DoubleSide : THREE.FrontSide;
    normalMat.side = currentDoubleSide ? THREE.DoubleSide : THREE.FrontSide;
    matcapMat.side = currentDoubleSide ? THREE.DoubleSide : THREE.FrontSide;
    uvMat.side = currentDoubleSide ? THREE.DoubleSide : THREE.FrontSide;
    clayMat.envMapIntensity = currentEnvIntensity;
    uvMat.envMapIntensity = currentEnvIntensity;

    // Update wire color contrast based on current backdrop brightness
    const lightBg = scene.background === backdrops.cyclorama || scene.background === backdrops.warm_gray;
    wireOverlayMat.color.setHex(lightBg ? 0x1e293b : 0x2dd4bf);
    wireOverlayMat.opacity = lightBg ? 0.24 : 0.36;

    root.traverse((obj) => {
      if (!obj.isMesh || obj.userData.isWireOverlay) return;
      if (mode === 'pbr') {
        const orig = originalMats.get(obj);
        if (orig) {
          applySideAndEnvToOriginal(orig);
          obj.material = orig;
        }
      } else if (mode === 'flat') {
        const fm = getOrCreateFlatMat(obj);
        const orig = originalMats.get(obj);
        const origList = Array.isArray(orig) ? orig : [orig];
        const fmList = Array.isArray(fm) ? fm : [fm];
        fmList.forEach((f, idx) => {
          const baseSide = originalSides.get(origList[idx]) ?? THREE.FrontSide;
          f.side = currentDoubleSide ? THREE.DoubleSide : baseSide;
          f.needsUpdate = true;
        });
        obj.material = fm;
      } else if (mode === 'clay' || mode === 'wire' || mode === 'ao') {
        // Wire mode is now "Wire-on-Studio-Clay" (with full shadows & GTAO!)
        clayMat.polygonOffset = (mode === 'wire');
        clayMat.polygonOffsetFactor = 1;
        clayMat.polygonOffsetUnits = 1;
        obj.material = clayMat;
      } else if (mode === 'normal') {
        obj.material = normalMat;
      } else if (mode === 'xray') {
        obj.material = xrayMat;
      } else if (mode === 'matcap') {
        matcapMat.matcap = matcapTextures[currentMatcapVariant] || matcapTextures.studio_grey;
        matcapMat.needsUpdate = true;
        obj.material = matcapMat;
      } else if (mode === 'uv') {
        obj.material = obj.geometry?.attributes?.uv ? uvMat : clayMat;
      }
    });

    syncGTAOState();
  }

  function configurePBRTextures(mat) {
    const list = Array.isArray(mat) ? mat : [mat];
    for (const m of list) {
      if (!m) continue;
      if (m.map) {
        m.map.colorSpace = THREE.SRGBColorSpace;
        m.map.anisotropy = 8;
        m.map.needsUpdate = true;
      }
      if (m.emissiveMap) {
        m.emissiveMap.colorSpace = THREE.SRGBColorSpace;
        m.emissiveMap.needsUpdate = true;
      }
      if (m.roughnessMap) {
        m.roughnessMap.colorSpace = THREE.NoColorSpace;
        m.roughnessMap.needsUpdate = true;
      }
      if (m.metalnessMap) {
        m.metalnessMap.colorSpace = THREE.NoColorSpace;
        m.metalnessMap.needsUpdate = true;
      }
      if (m.normalMap) {
        m.normalMap.colorSpace = THREE.NoColorSpace;
        m.normalMap.needsUpdate = true;
      }
      // Attach cavity-only (no positive ridge brighten) shader on PBR materials to avoid double-boost
      attachMicroCavityShader(m, cavityUniform, 0.0);
    }
  }

  function normalizeAndAttach(obj) {
    clearModel();
    const box = new THREE.Box3().setFromObject(obj);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);
    const maxDim = Math.max(size.x, size.y, size.z, 1e-6);
    const scale = 1.28 / maxDim;
    obj.position.sub(center).multiplyScalar(scale);
    obj.scale.multiplyScalar(scale);

    const meshes = [];
    let verts = 0;
    let tris = 0;
    let uvMeshCount = 0;
    let hasAnyPBRTex = false;

    obj.traverse((child) => {
      if (!child.isMesh) return;
      meshes.push(child);
      child.castShadow = true;
      child.receiveShadow = true;
      if (child.geometry) {
        if (!child.geometry.attributes.normal) {
          child.geometry.computeVertexNormals();
        }
        verts += child.geometry.attributes.position?.count || 0;
        tris += child.geometry.index
          ? child.geometry.index.count / 3
          : (child.geometry.attributes.position?.count || 0) / 3;
        if (child.geometry.attributes.uv) uvMeshCount += 1;
      }
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      if (mats.some(m => m && (m.map || m.roughnessMap || m.metalnessMap))) {
        hasAnyPBRTex = true;
        configurePBRTextures(child.material);
        originalMats.set(child, child.material);
        applySideAndEnvToOriginal(child.material);
      } else {
        // Untextured geometry automatically uses our Physical Studio Clay even in 'pbr' slot!
        originalMats.set(child, clayMat);
      }
    });

    for (const m of meshes) {
      const overlay = new THREE.Mesh(m.geometry, wireOverlayMat);
      overlay.userData.isWireOverlay = true;
      overlay.userData.excludeFromAO = true;
      overlay.castShadow = false;
      overlay.receiveShadow = false;
      overlay.visible = (currentMode === 'wire');
      m.add(overlay);
      wireOverlays.push(overlay);
    }

    root.add(obj);
    const nBox = new THREE.Box3().setFromObject(root);
    floorGroup.position.y = Number.isFinite(nBox.min.y) ? nBox.min.y - 0.003 : -0.55;

    currentHasUV = meshes.length > 0 && uvMeshCount > 0;
    currentMeshStats = {
      vertices: Math.round(verts),
      faces: Math.round(tris),
      hasUV: currentHasUV,
      uvMeshCount,
      meshCount: meshes.length,
      hasPBRTextures: hasAnyPBRTex,
    };
    applyMode(currentMode);
    return { ...currentMeshStats };
  }

  function loadUrl(url, filename = '') {
    const clean = (filename || url || '').split('?')[0];
    const ext = (clean.split('.').pop() || 'glb').toLowerCase();
    return new Promise((resolve, reject) => {
      if (ext === 'obj') {
        new OBJLoader().load(url, (g) => resolve(normalizeAndAttach(g)), undefined, reject);
      } else if (ext === 'ply') {
        new PLYLoader().load(url, (geo) => {
          geo.computeVertexNormals();
          const hasVColor = Boolean(geo.attributes.color);
          const mat = hasVColor
            ? new THREE.MeshPhysicalMaterial({
                color: 0xffffff,
                vertexColors: true,
                roughness: 0.55,
                metalness: 0.04,
                side: THREE.DoubleSide,
              })
            : null;
          resolve(normalizeAndAttach(new THREE.Mesh(geo, mat)));
        }, undefined, reject);
      } else {
        new GLTFLoader().load(url, (gltf) => resolve(normalizeAndAttach(gltf.scene)), undefined, reject);
      }
    });
  }

  // ==================== LIGHTING, CLAY & POST-FX CONTROLS ====================
  function setLighting(preset) {
    if (preset === 'sculpt_ref') {
      scene.environment = envMaps.softbox;
      lights.hemi.intensity = 0.22;
      lights.key.intensity = 2.80; lights.key.color.setHex(0xfffdf9);
      lights.fill.intensity = 0.24; lights.fill.color.setHex(0xe8eaed);
      lights.rim.intensity = 0.48; lights.rim.color.setHex(0xf8f8f8);
      keyElevationDeg = 38;
      keyAzimuthOffsetDeg = 96;
      updateKeyPosition();
    } else if (preset === 'neutral') {
      scene.environment = envMaps.neutral;
      lights.hemi.intensity = 1.05;
      lights.key.intensity = 1.2; lights.key.color.setHex(0xffffff);
      lights.fill.intensity = 0.95; lights.fill.color.setHex(0xffffff);
      lights.rim.intensity = 0.4; lights.rim.color.setHex(0xe2e8f0);
    } else if (preset === 'rim') {
      scene.environment = envMaps.rim_drama;
      lights.hemi.intensity = 0.34;
      lights.key.intensity = 1.95; lights.key.color.setHex(0xffebd6);
      lights.fill.intensity = 0.38; lights.fill.color.setHex(0x7ca6ff);
      lights.rim.intensity = 2.85; lights.rim.color.setHex(0x5eead4);
    } else if (preset === 'warm') {
      scene.environment = envMaps.atelier;
      lights.hemi.intensity = 0.65;
      lights.key.intensity = 2.35; lights.key.color.setHex(0xffdec2);
      lights.fill.intensity = 0.75; lights.fill.color.setHex(0x9ec5ff);
      lights.rim.intensity = 1.3; lights.rim.color.setHex(0xfbbf24);
    } else if (preset === 'flat') {
      scene.environment = envMaps.neutral;
      lights.hemi.intensity = 1.45;
      lights.key.intensity = 0.4; lights.key.color.setHex(0xffffff);
      lights.fill.intensity = 0.4; lights.fill.color.setHex(0xffffff);
      lights.rim.intensity = 0.15; lights.rim.color.setHex(0xffffff);
    } else {
      // studio (balanced PBR & sculpt)
      scene.environment = envMaps.softbox;
      lights.hemi.intensity = 0.58;
      lights.key.intensity = 2.42; lights.key.color.setHex(0xfffcf7);
      lights.fill.intensity = 0.74; lights.fill.color.setHex(0xd9e6f7);
      lights.rim.intensity = 0.98; lights.rim.color.setHex(0xe0f2fe);
      keyElevationDeg = 42;
      keyAzimuthOffsetDeg = 82;
      updateKeyPosition();
    }
  }

  function setEnvMap(key) {
    if (envMaps[key]) scene.environment = envMaps[key];
  }

  function setBackground(bgKey) {
    scene.background = backdrops[bgKey] || backdrops.charcoal;
    if (currentMode === 'wire') applyMode('wire');
  }

  function setToneMapping(mode) {
    let tm = THREE.AgXToneMapping;
    if (mode === 'aces') tm = THREE.ACESFilmicToneMapping;
    else if (mode === 'neutral') tm = THREE.NeutralToneMapping;
    savedToneMapping = tm;
    if (currentMode !== 'flat') renderer.toneMapping = tm;
  }

  function setExposure(val) {
    renderer.toneMappingExposure = Math.max(0.25, Math.min(2.8, Number(val) || 1.06));
  }

  function setEnvIntensity(val) {
    currentEnvIntensity = Math.max(0, Math.min(2.8, Number(val) ?? 0.85));
    scene.environmentIntensity = currentEnvIntensity;
    applyMode(currentMode);
  }

  function setLightAzimuth(deg) {
    lightRig.rotation.y = ((Number(deg) || 0) * Math.PI) / 180;
  }

  function setKeyElevation(deg) {
    keyElevationDeg = Math.max(8, Math.min(86, Number(deg) || 46));
    updateKeyPosition();
  }

  function setKeyIntensity(val) {
    lights.key.intensity = Math.max(0, Math.min(6, Number(val) ?? 2.35));
  }

  function setFillIntensity(val) {
    lights.fill.intensity = Math.max(0, Math.min(4, Number(val) ?? 0.72));
  }

  function setRimIntensity(val) {
    lights.rim.intensity = Math.max(0, Math.min(6, Number(val) ?? 1.05));
  }

  function setShadowsEnabled(enabled) {
    const on = Boolean(enabled);
    renderer.shadowMap.enabled = on;
    lights.key.castShadow = on;
    shadowCatcher.visible = on;
    root.traverse((o) => {
      if (o.isMesh && !o.userData.isWireOverlay) {
        o.castShadow = on;
        o.receiveShadow = on;
      }
    });
  }

  function setShadowSoftness(radius) {
    lights.key.shadow.radius = Math.max(0.5, Math.min(10, Number(radius) || 4.2));
  }

  function setFloorShadowOpacity(val) {
    shadowCatcher.material.opacity = Math.max(0, Math.min(0.85, Number(val) ?? 0.3));
  }

  function setAOEnabled(enabled) {
    aoEnabled = Boolean(enabled);
    syncGTAOState();
  }

  function setAOIntensity(val) {
    aoIntensity = Math.max(0, Math.min(2.0, Number(val) ?? 0.88));
    syncGTAOState();
  }

  function setAORadius(val) {
    const r = Math.max(0.05, Math.min(0.8, Number(val) || 0.24));
    gtaoPass.updateGtaoMaterial({ radius: r });
  }

  function setCavity(val) {
    cavityUniform.value = Math.max(0, Math.min(1.6, Number(val) ?? 0.42));
  }

  function setClayPreset(key) {
    const p = CLAY_PRESETS[key] || CLAY_PRESETS.sculpt_grey;
    clayMat.color.set(p.color);
    clayMat.roughness = p.roughness;
    clayMat.sheen = p.sheen;
    clayMat.sheenColor.set(p.sheenColor);
    clayMat.clearcoat = p.clearcoat;
    clayMat.needsUpdate = true;
  }

  function setClayColor(hexStr) {
    if (hexStr) clayMat.color.set(hexStr);
  }

  function setClayRoughness(val) {
    clayMat.roughness = Math.max(0.05, Math.min(1.0, Number(val) ?? 0.64));
  }

  function setClaySheen(val) {
    clayMat.sheen = Math.max(0, Math.min(1.0, Number(val) ?? 0.28));
  }

  function setFov(deg) {
    const newFov = Math.max(16, Math.min(65, Number(deg) || 28));
    const oldHalf = (camera.fov * Math.PI) / 360;
    const newHalf = (newFov * Math.PI) / 360;
    const offset = camera.position.clone().sub(controls.target);
    const ratio = Math.tan(oldHalf) / Math.max(Math.tan(newHalf), 1e-4);
    offset.multiplyScalar(ratio);
    camera.position.copy(controls.target).add(offset);
    camera.fov = newFov;
    camera.updateProjectionMatrix();
    controls.update();
  }

  function setDoubleSide(enabled) {
    currentDoubleSide = Boolean(enabled);
    applyMode(currentMode);
  }

  function setMatcap(variant) {
    currentMatcapVariant = variant || 'studio_grey';
    if (currentMode === 'matcap') applyMode('matcap');
  }

  function setCameraPreset(preset) {
    const baseDist = 2.42 * (Math.tan((38 * Math.PI) / 360) / Math.tan((camera.fov * Math.PI) / 360));
    controls.target.set(0, 0.02, 0);
    if (preset === 'front') camera.position.set(0, 0.12, baseDist);
    else if (preset === 'front_right') camera.position.set(baseDist * 0.70, 0.14, baseDist * 0.70);
    else if (preset === 'side' || preset === 'right') camera.position.set(baseDist, 0.12, 0);
    else if (preset === 'back_right') camera.position.set(baseDist * 0.70, 0.14, -baseDist * 0.70);
    else if (preset === 'back') camera.position.set(0, 0.12, -baseDist);
    else if (preset === 'back_left') camera.position.set(-baseDist * 0.70, 0.14, -baseDist * 0.70);
    else if (preset === 'left') camera.position.set(-baseDist, 0.12, 0);
    else if (preset === 'front_left') camera.position.set(-baseDist * 0.70, 0.14, baseDist * 0.70);
    else if (preset === 'top') camera.position.set(0, baseDist, 0.01);
    else if (preset === 'bottom') {
      controls.target.set(0, -0.05, 0);
      camera.position.set(0, -baseDist * 0.78, baseDist * 0.52);
    } else if (preset === 'portrait') {
      controls.target.set(0, 0.07, 0);
      camera.position.set(-baseDist * 0.52, baseDist * 0.11, baseDist * 0.66);
    } else if (preset === 'macro_face') {
      controls.target.set(0, 0.16, 0.05);
      camera.position.set(0.04, 0.18, baseDist * 0.44);
    } else if (preset === 'macro_hair') {
      controls.target.set(0, 0.28, 0.04);
      camera.position.set(-baseDist * 0.22, 0.34, baseDist * 0.46);
    } else if (preset === 'macro_chest') {
      controls.target.set(0, -0.22, 0.05);
      camera.position.set(0, -0.18, baseDist * 0.50);
    } else if (preset === 'macro_back_under') {
      controls.target.set(0, 0.04, 0);
      camera.position.set(baseDist * 0.25, -baseDist * 0.38, -baseDist * 0.72);
    } else {
      camera.position.set(baseDist * 0.66, baseDist * 0.31, baseDist * 0.82);
    }
    controls.update();
  }

  function resetCamera() {
    setCameraPreset('3/4');
  }

  function renderFrame() {
    controls.update();
    composer.render();
  }

  function captureSnapshot(size = 512) {
    const prevGrid = grid.visible;
    const prevWidth = Math.max(container.clientWidth, 1);
    const prevHeight = Math.max(container.clientHeight, 1);
    const prevAspect = camera.aspect;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    grid.visible = false;
    camera.aspect = 1;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(1);
    renderer.setSize(size, size, false);
    composer.setPixelRatio(1);
    composer.setSize(size, size);
    gtaoPass.setSize(size, size);
    composer.render();

    return new Promise((resolve, reject) => {
      renderer.domElement.toBlob((blob) => {
        grid.visible = prevGrid;
        camera.aspect = prevAspect;
        camera.updateProjectionMatrix();
        renderer.setPixelRatio(dpr);
        renderer.setSize(prevWidth, prevHeight, false);
        composer.setPixelRatio(dpr);
        composer.setSize(prevWidth, prevHeight);
        gtaoPass.setSize(Math.max(Math.round(prevWidth * dpr), 1), Math.max(Math.round(prevHeight * dpr), 1));
        renderer.domElement.style.width = '100%';
        renderer.domElement.style.height = '100%';
        composer.render();
        if (blob) resolve(blob);
        else reject(new Error('Не удалось снять PNG из 3D-сцены'));
      }, 'image/png');
    });
  }

  resize();
  return {
    scene,
    camera,
    renderer,
    controls,
    grid,
    resize,
    renderFrame,
    loadUrl,
    applyMode,
    setLighting,
    setEnvMap,
    setBackground,
    setToneMapping,
    setExposure,
    setEnvIntensity,
    setLightAzimuth,
    setKeyElevation,
    setKeyIntensity,
    setFillIntensity,
    setRimIntensity,
    setShadowsEnabled,
    setShadowSoftness,
    setFloorShadowOpacity,
    setAOEnabled,
    setAOIntensity,
    setAORadius,
    setCavity,
    setClayPreset,
    setClayColor,
    setClayRoughness,
    setClaySheen,
    setFov,
    setDoubleSide,
    setMatcap,
    setCameraPreset,
    resetCamera,
    clearModel,
    captureSnapshot,
    getStats: () => ({ ...currentMeshStats }),
  };
}

export class DualModelViewer {
  constructor(primaryEl, secondaryEl) {
    this.primary = createScenePane(primaryEl);
    this.secondary = createScenePane(secondaryEl);
    this.split = false;
    this.syncing = false;
    this.secondaryEl = secondaryEl;
    this.mode = 'pbr';

    const syncCam = (src, dst) => {
      if (!this.split || this.syncing) return;
      this.syncing = true;
      dst.camera.fov = src.camera.fov;
      dst.camera.updateProjectionMatrix();
      dst.camera.position.copy(src.camera.position);
      dst.camera.quaternion.copy(src.camera.quaternion);
      dst.controls.target.copy(src.controls.target);
      dst.controls.update();
      this.syncing = false;
    };
    this.primary.controls.addEventListener('change', () => syncCam(this.primary, this.secondary));
    this.secondary.controls.addEventListener('change', () => syncCam(this.secondary, this.primary));

    window.addEventListener('resize', () => this.resize());
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(primaryEl);
      this.resizeObserver.observe(secondaryEl);
    }
    const animate = () => {
      requestAnimationFrame(animate);
      this.primary.renderFrame();
      if (this.split) {
        this.secondary.renderFrame();
      }
    };
    animate();
  }

  _both(fnName, ...args) {
    this.primary[fnName](...args);
    this.secondary[fnName](...args);
  }

  resize() { this._both('resize'); }

  setSplit(enabled) {
    this.split = Boolean(enabled);
    this.secondaryEl.classList.toggle('hidden', !this.split);
    this.secondaryEl.parentElement.classList.toggle('split', this.split);
    requestAnimationFrame(() => this.resize());
  }

  setMode(mode) { this.mode = mode; this._both('applyMode', mode); }
  setLighting(preset) { this._both('setLighting', preset); }
  setEnvMap(key) { this._both('setEnvMap', key); }
  setBackground(bgKey) { this._both('setBackground', bgKey); }
  setToneMapping(mode) { this._both('setToneMapping', mode); }
  setExposure(val) { this._both('setExposure', val); }
  setEnvIntensity(val) { this._both('setEnvIntensity', val); }
  setLightAzimuth(deg) { this._both('setLightAzimuth', deg); }
  setKeyElevation(deg) { this._both('setKeyElevation', deg); }
  setKeyIntensity(val) { this._both('setKeyIntensity', val); }
  setFillIntensity(val) { this._both('setFillIntensity', val); }
  setRimIntensity(val) { this._both('setRimIntensity', val); }
  setShadowsEnabled(on) { this._both('setShadowsEnabled', on); }
  setShadowSoftness(r) { this._both('setShadowSoftness', r); }
  setFloorShadowOpacity(v) { this._both('setFloorShadowOpacity', v); }
  setAOEnabled(on) { this._both('setAOEnabled', on); }
  setAOIntensity(v) { this._both('setAOIntensity', v); }
  setAORadius(r) { this._both('setAORadius', r); }
  setCavity(v) { this._both('setCavity', v); }
  setClayPreset(k) { this._both('setClayPreset', k); }
  setClayColor(c) { this._both('setClayColor', c); }
  setClayRoughness(v) { this._both('setClayRoughness', v); }
  setClaySheen(v) { this._both('setClaySheen', v); }
  setFov(deg) { this._both('setFov', deg); }
  setDoubleSide(enabled) { this._both('setDoubleSide', enabled); }
  setMatcap(variant) { this._both('setMatcap', variant); }
  setCameraPreset(preset) { this._both('setCameraPreset', preset); }

  // One-click complete Studio Look presets (driven from STUDIO_LOOKS single source of truth)
  applyStudioLook(lookKey) {
    const look = STUDIO_LOOKS[lookKey] || STUDIO_LOOKS.tripo_pbr;
    if (look.mode) this.setMode(look.mode);
    if (look.clayPreset) this.setClayPreset(look.clayPreset);
    this.setBackground(look.background);
    this.setLighting(look.lighting);
    if (look.envMap) this.setEnvMap(look.envMap);
    this.setLightAzimuth(look.lightAzimuth ?? 0);
    this.setKeyElevation(look.keyElevation);
    this.setKeyIntensity(look.keyIntensity);
    this.setFillIntensity(look.fillIntensity);
    this.setRimIntensity(look.rimIntensity);
    this.setToneMapping(look.toneMapping);
    this.setExposure(look.exposure);
    this.setEnvIntensity(look.envIntensity);
    this.setAOEnabled(look.aoEnabled);
    this.setAOIntensity(look.aoIntensity);
    this.setAORadius(look.aoRadius);
    this.setCavity(look.cavity);
    this.setShadowsEnabled(look.shadowsEnabled);
    this.setShadowSoftness(look.shadowSoftness);
    this.setFloorShadowOpacity(look.floorShadowOpacity);
    return look;
  }

  toggleGrid() {
    const v = !this.primary.grid.visible;
    this.primary.grid.visible = v;
    this.secondary.grid.visible = v;
    return v;
  }

  toggleRotate() {
    const v = !this.primary.controls.autoRotate;
    this.primary.controls.autoRotate = v;
    this.secondary.controls.autoRotate = v;
    return v;
  }

  resetCamera() { this._both('resetCamera'); }
  async captureSnapshot(size = 512) { return this.primary.captureSnapshot(size); }
}
