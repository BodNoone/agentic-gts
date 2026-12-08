import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const RAD = Math.PI / 180;

// ---------------------------------------------------------------- renderer
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
// A 1.5x backing store is already plenty once MSAA and the temporal pass are
// doing the work; 2x costs 78% more fill for a detail most drives never see,
// and that cost is exactly what turns a drag into a slideshow on a laptop GPU.
const BASE_PR = Math.min(devicePixelRatio, 1.5);
// Render scale, adapted to the machine: a static scene at 1x has no temporal
// antialiasing, so every high-contrast edge shimmers while the camera turns.
// Supersampling is the only fix available without an offscreen TAA pass, but
// it costs fill rate quadratically — so only spend it when frames are cheap.
let qScale = 1;
// Below 1x the image is genuinely soft, but a machine that cannot hold vsync at
// 60 Hz judders far worse than it blurs: a dragging view that updates at 30 Hz
// reads as "it is stuttering/jumping", which no amount of AA fixes.
const Q_MIN = 0.6;
let taa = null;
renderer.setPixelRatio(BASE_PR);
renderer.setSize(innerWidth, innerHeight);
function applyPixelRatio() {
  renderer.setPixelRatio(BASE_PR * qScale);
  renderer.setSize(innerWidth, innerHeight);
  if (taa) taa.resize();
}
// ?q=1.5 pins the render scale (deterministic captures / A-B tests);
// ?taa=0 renders straight to the canvas, for comparing against no temporal
// filtering at all without touching the source.
const Q_PARAM = parseFloat(new URLSearchParams(location.search).get('q'));
const Q_LOCKED = Q_PARAM > 0;
const TAA_ON = new URLSearchParams(location.search).get('taa') !== '0';
if (Q_LOCKED) { qScale = Math.min(2, Q_PARAM); applyPixelRatio(); }
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
$('app').appendChild(renderer.domElement);

const scene = new THREE.Scene();
const HORIZON = new THREE.Color(0xb4c6d6);

// ACES is applied to the final composite now, not inside the scene pass: three.js
// only tone maps when it draws to the canvas, so an offscreen HDR target receives
// raw linear radiance. Sky and fog are authored as the colour they should *look*
// like, so they need the inverse of the same curve or the horizon brightens by a
// stop. Fixed-point inversion is enough here and needs no matrix solve.
const acesTone = (() => {
  const IN = [[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]];
  const OUT = [[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]];
  const mul = (M, v) => M.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
  const fit = (v) => v.map(x => (x * (x + 0.0245786) - 0.000090537) /
                                (x * (0.983729 * x + 0.432951) + 0.238081));
  return (c) => mul(OUT, fit(mul(IN, c.map(x => x / 0.6))))
    .map(x => Math.min(1, Math.max(0, x)));
})();
function rtColor(hex) {
  const c = new THREE.Color(hex);                  // linear working values
  const t = [c.r, c.g, c.b];
  let v = t.slice();
  for (let i = 0; i < 32; i++) {
    const a = acesTone(v);
    v = v.map((x, k) => x * t[k] / Math.max(1e-5, a[k]));
  }
  return new THREE.Color().setRGB(v[0], v[1], v[2], THREE.LinearSRGBColorSpace);
}

scene.fog = new THREE.Fog(rtColor(0xb4c6d6), 1800, 7200);

const camera = new THREE.PerspectiveCamera(48, innerWidth / innerHeight, 3, 26000);

// ---------------------------------------------------------------- sky
// The dome writes gl_FragColor directly and the composite tone maps everything
// afterwards, so its uniforms are authored display colours pushed through the
// ACES inverse; what lands on screen is the hex below.
{
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(20000, 32, 16),
    new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, fog: false,
      uniforms: {
        top: { value: rtColor(0x4d7fb8) },
        mid: { value: rtColor(0x9fbcd6) },
        bottom: { value: rtColor(0xb4c6d6) },
      },
      vertexShader: `
        varying float vH;
        void main() {
          vH = normalize(position).y;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: `
        uniform vec3 top; uniform vec3 mid; uniform vec3 bottom;
        varying float vH;
        void main() {
          float h = clamp(vH, -1.0, 1.0);
          vec3 c = mix(bottom, mid, smoothstep(-0.02, 0.22, h));
          c = mix(c, top, smoothstep(0.18, 0.85, h));
          gl_FragColor = vec4(c, 1.0);
        }`,
    })
  );
  scene.add(sky);
}

// ---------------------------------------------------------------- lights
const hemi = new THREE.HemisphereLight(0xd8e2ec, 0x8f8778, 1.10);
scene.add(hemi);

const SUN_DIR = new THREE.Vector3(0.50, 0.58, 0.64).normalize();  // ~35° elevation: long enough shadows to read depth
const sun = new THREE.DirectionalLight(0xfff2e0, 2.05);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.bias = -0.00025;
sun.shadow.normalBias = 0.9;
{
  const S = 1100;
  const c = sun.shadow.camera;
  c.left = -S; c.right = S; c.top = S; c.bottom = -S;
  c.near = 120; c.far = 6000;
  c.updateProjectionMatrix();
}
scene.add(sun);

// The shadow frustum follows the view so 4k texels stay on what you are looking
// at. Snapping the target to the texel grid is what stops every shadow edge
// from crawling (and large lit roofs from shimmering) as the camera moves.
const SHADOW_S = 1100;
const SHADOW_TEXEL = (2 * SHADOW_S) / sun.shadow.mapSize.x;
const SUN_LX = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), SUN_DIR).normalize();
const SUN_LY = new THREE.Vector3().crossVectors(SUN_DIR, SUN_LX).normalize();
const _sunTgt = new THREE.Vector3();
// The scene is static, so the shadow map only depends on where the sun looks:
// rebuilding it every frame doubles the geometry pass for nothing. It is pulled
// again only when the ortho box moves by a whole texel.
sun.shadow.autoUpdate = false;
sun.shadow.needsUpdate = true;
let _sunKey = '';
function followSun(tgt) {
  _sunTgt.set(tgt.x, 0, tgt.z);
  const nx = Math.round(_sunTgt.dot(SUN_LX) / SHADOW_TEXEL) * SHADOW_TEXEL;
  const ny = Math.round(_sunTgt.dot(SUN_LY) / SHADOW_TEXEL) * SHADOW_TEXEL;
  const nz = _sunTgt.dot(SUN_DIR);
  const key = nx + ',' + ny + ',' + nz;
  if (key === _sunKey) return;
  _sunKey = key;
  _sunTgt.set(0, 0, 0).addScaledVector(SUN_LX, nx).addScaledVector(SUN_LY, ny)
    .addScaledVector(SUN_DIR, nz);
  sun.target.position.copy(_sunTgt);
  sun.position.copy(_sunTgt).addScaledVector(SUN_DIR, 3000);
  sun.target.updateMatrixWorld();
  sun.shadow.needsUpdate = true;
}
scene.add(sun.target);

// ---------------------------------------------------------------- controls
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.075;
controls.maxPolarAngle = 88 * RAD;
controls.minDistance = 25;
controls.maxDistance = 9000;
controls.zoomSpeed = 0.9;

// ---------------------------------------------------------------- city data
const city = await fetch('data/city.json').then((r) => r.json());
const meta = city.meta;
const M_LON = 111320 * Math.cos(meta.origin[1] * RAD);
const M_LAT = 110540;

const toLocal = (lon, lat) => [
  (lon - meta.origin[0]) * M_LON,
  -(lat - meta.origin[1]) * M_LAT,
];
const LANDMARKS = {
  // measured: circle fit to the OSM ring ways, checked against z19 imagery
  square: city.plaza ? [city.plaza.c[0], city.plaza.c[1]] : toLocal(114.3985, 30.5065),
  central: toLocal(114.4870, 30.4700),  // 光谷中心城
};

// ---------------------------------------------------------------- terrain
// A photographed ground looks like a backdrop no matter how good the buildings
// are: it is darker, busier and flatter than anything you can light. The city
// therefore sits on rendered ground — OSM roads, landuse and water — and the
// imagery is kept as an optional reference layer.
const W = meta.width_m, D = meta.depth_m;
const TERRAIN_Y = 0;

// OSM draws rings and ways in either winding; after flattening to a plane the
// computed normal can end up pointing at the ground, which renders black. All
// flat ground geometry therefore declares +Y explicitly.
function upNormals(geo) {
  const pos = geo.attributes.position;
  const n = new Float32Array(pos.count * 3);
  for (let i = 1; i < n.length; i += 3) n[i] = 1;
  geo.setAttribute('normal', new THREE.BufferAttribute(n, 3));
  return geo;
}

const baseGroup = new THREE.Group();
scene.add(baseGroup);

{
  // hinterland: past the modelled bbox the imagery stops, and its clamped edge
  // would show as a hard line on the horizon. A plain ground-coloured sheet
  // under everything lets the fog dissolve the boundary instead.
  const g = new THREE.Mesh(
    new THREE.PlaneGeometry(W * 4, D * 4),
    new THREE.MeshStandardMaterial({
      color: HORIZON.clone(), roughness: 0.98,
      // everything else on the ground sits 4-17 cm above this sheet, which the
      // depth buffer cannot resolve past a couple of kilometres; push the sheet
      // back in depth so the kickplate never wins a coin-flip against the roads
      polygonOffset: true, polygonOffsetFactor: 3, polygonOffsetUnits: 6,
    })
  );
  g.rotation.x = -Math.PI / 2;
  g.position.y = TERRAIN_Y - 0.06;
  g.receiveShadow = false;
  baseGroup.add(g);
}

// Past a few hundred metres a 3 m/px photo and 0.24 m paint strips are
// sub-pixel; what survives is the crawl, which no sampling rate removes — the
// ground then reads as a sheet that shivers while the camera turns. Converging
// the detail to its own local mean with distance is what makes it hold still.
function fadeGroundDetail(material, start, end, toGrey, toColor) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uFadeStart = { value: start };
    shader.uniforms.uFadeEnd = { value: end };
    shader.uniforms.uFadeColor = {
      value: new THREE.Color(toColor === undefined ? 0xffffff : toColor),
    };
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        uniform float uFadeStart, uFadeEnd;
        uniform vec3 uFadeColor;`)
      .replace('#include <map_fragment>', `#include <map_fragment>
        {
          float fd = smoothstep(uFadeStart, uFadeEnd, length(vViewPosition));
          ${toGrey
            ? 'float l = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114)); ' +
              'diffuseColor.rgb = mix(diffuseColor.rgb, vec3(l), fd);'
            : 'diffuseColor.rgb = mix(diffuseColor.rgb, uFadeColor, fd);'}
        }`);
  };
  material.needsUpdate = true;
}

{
  const tex = new THREE.TextureLoader().load('assets/ground/albedo.jpg');
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;

  const g = new THREE.Mesh(
    new THREE.PlaneGeometry(W, D),
    new THREE.MeshStandardMaterial({
      map: tex, roughness: 0.95, metalness: 0.0,
      // roads and pavements sit only 6-17 cm above this sheet; past ~1.5 km that
      // is below depth precision and the two surfaces alternate frame to frame
      polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 4,
    })
  );
  fadeGroundDetail(g.material, 260, 950, true);
  g.rotation.x = -Math.PI / 2;
  g.position.y = TERRAIN_Y;
  g.receiveShadow = true;
  baseGroup.add(g);
}

const groundGroup = new THREE.Group();   // satellite reference overlay
scene.add(groundGroup);
{
  const tex = new THREE.TextureLoader().load('assets/ground/base.jpg');
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const g = new THREE.Mesh(
    new THREE.PlaneGeometry(W, D),
    // a reference photo, not a lit surface: unlit so its brightness cannot drift
    // with the sun, and lifted well clear of the 6-25 cm road/paint stack. At
    // 1 cm it z-fought the whole street grid and the base image appeared to
    // boil through the model while the camera turned.
    new THREE.MeshBasicMaterial({
      map: tex, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -8,
    })
  );
  g.rotation.x = -Math.PI / 2;
  g.position.y = TERRAIN_Y + 0.40;
  g.visible = false;
  groundGroup.add(g);
}

// ---------------------------------------------------------------- landuse
{
  const COLORS = {
    forest: [0x46, 0x5a, 0x33], wood: [0x46, 0x5a, 0x33], scrub: [0x5b, 0x63, 0x3d],
    grass: [0x6d, 0x78, 0x4a], meadow: [0x71, 0x7a, 0x4c], park: [0x5c, 0x6d, 0x43],
    garden: [0x63, 0x71, 0x46], pitch: [0x5a, 0x6b, 0x4a], golf_course: [0x55, 0x6d, 0x3c],
    farmland: [0x7a, 0x74, 0x4e], orchard: [0x64, 0x6b, 0x42],
    residential: [0x9a, 0x93, 0x86], commercial: [0x9c, 0x96, 0x8c],
    industrial: [0x93, 0x91, 0x8b], retail: [0x9a, 0x93, 0x88],
    construction: [0x9c, 0x8b, 0x70], cemetery: [0x6e, 0x74, 0x53],
    university: [0x94, 0x90, 0x82], school: [0x94, 0x90, 0x82],
    hospital: [0x9a, 0x93, 0x88], railway: [0x8a, 0x86, 0x80],
    military: [0x86, 0x86, 0x76], beach: [0xa9, 0xa0, 0x83],
  };
  const byColor = new Map();
  for (const gset of city.green) {
    const tag = (gset.tag || '').toLowerCase();
    const rgb = COLORS[tag];
    if (!rgb) continue;
    const key = rgb.join(',');
    if (!byColor.has(key)) byColor.set(key, []);
    for (const ring of gset.rings) {
      if (ring.length < 4) continue;
      const sh = new THREE.Shape();
      sh.moveTo(ring[0][0], -ring[0][1]);
      for (let i = 1; i < ring.length; i++) sh.lineTo(ring[i][0], -ring[i][1]);
      byColor.get(key).push(sh);
    }
  }
  const geos = [];
  for (const [key, shapes] of byColor) {
    const [r, g2, b] = key.split(',').map(Number);
    const geo = new THREE.ShapeGeometry(shapes, 4);
    geo.rotateX(-Math.PI / 2);
    upNormals(geo);
    geo.translate(0, TERRAIN_Y + 0.04, 0);
    // sit the landuse a touch above the blurred albedo it covers, not on top
    // of it: anything brighter turns a park into a white sheet
    const k = 0.78;
    const col = new THREE.Color();
    // Colour() treats bare numbers as linear; these are sampled sRGB swatches
    col.setRGB((r / 255) * k, (g2 / 255) * k, (b / 255) * k, THREE.SRGBColorSpace);
    geos.push({ geo, color: col });
  }
  // one merged mesh per colour keeps the draw call count small
  for (const { geo, color } of geos) {
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      color, roughness: 0.95, metalness: 0.0,
      transparent: true, opacity: 0.55,   // let the albedo texture show through,
                                          // otherwise every park is a flat sheet
      depthWrite: false,
    }));
    m.receiveShadow = true;
    baseGroup.add(m);
  }
}

// ---------------------------------------------------------------- water
{
  const shapes = [];
  for (const w of city.water) {
    for (const ring of w.rings) {
      if (ring.length < 4) continue;
      const sh = new THREE.Shape();
      sh.moveTo(ring[0][0], -ring[0][1]);
      for (let i = 1; i < ring.length; i++) sh.lineTo(ring[i][0], -ring[i][1]);
      shapes.push(sh);
    }
  }
  if (shapes.length) {
    const geo = new THREE.ShapeGeometry(shapes, 4);
    geo.rotateX(-Math.PI / 2);
    upNormals(geo);
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      // metalness without an environment map is simply black: water needs a
      // mid-tone base plus a tight sun highlight instead
      color: 0x51707c, roughness: 0.20, metalness: 0.04,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
    }));
    m.position.y = TERRAIN_Y + 0.12;
    m.receiveShadow = true;
    baseGroup.add(m);
  }
}

// ---------------------------------------------------------------- roads
// Three separate surfaces stacked in y: kerb/sidewalk, carriageway, markings.
// Sharing one plane makes them z-fight, which reads as black streaks across
// the ground and destroys the street layout that the whole model rests on.
{
  const WIDTH = {
    motorway: 34, trunk: 32, primary: 24, secondary: 18, tertiary: 13,
    residential: 8.5, unclassified: 7, service: 4.5,
    motorway_link: 11, trunk_link: 11, primary_link: 9, secondary_link: 8,
  };
  const Y_WALK = TERRAIN_Y + 0.17;
  const Y_ROAD = TERRAIN_Y + 0.06;
  const Y_MARK = TERRAIN_Y + 0.10;

  const posWalk = [], idxWalk = [];
  const pos = [], idx = [];
  const posMark = [], idxMark = [];
  let vw = 0, v = 0, vm = 0;

  const strip = (arr, iarr, vi, ax, az, bx, bz, w, off, y) => {
    const dx = bx - ax, dz = bz - az;
    const L = Math.hypot(dx, dz);
    if (L < 0.01) return vi;
    const ux = dx / L, uz = dz / L;
    const nx = -uz * w * 0.5, nz = ux * w * 0.5;
    const ox = -uz * off, oz = ux * off;
    arr.push(ax + ox + nx, y, az + oz + nz, ax + ox - nx, y, az + oz - nz,
             bx + ox + nx, y, bz + oz + nz, bx + ox - nx, y, bz + oz - nz);
    iarr.push(vi, vi + 2, vi + 1, vi + 1, vi + 2, vi + 3);
    return vi + 4;
  };

  // raised pavement: top face plus the kerb face that meets the carriageway
  const slab = (arr, iarr, vi, ax, az, bx, bz, w, off, yTop, side) => {
    const dx = bx - ax, dz = bz - az;
    const L = Math.hypot(dx, dz);
    if (L < 0.01) return vi;
    const ux = dx / L, uz = dz / L;
    const nx = -uz * w * 0.5, nz = ux * w * 0.5;
    const ox = -uz * off, oz = ux * off;
    // outer edge (away from the road) and inner edge (the kerb)
    const axO = ax + ox + nx * side, azO = az + oz + nz * side;
    const bxO = bx + ox + nx * side, bzO = bz + oz + nz * side;
    const axI = ax + ox - nx * side, azI = az + oz - nz * side;
    const bxI = bx + ox - nx * side, bzI = bz + oz - nz * side;
    arr.push(axO, yTop, azO, axI, yTop, azI, bxO, yTop, bzO, bxI, yTop, bzI);
    if (side > 0) iarr.push(vi, vi + 2, vi + 1, vi + 1, vi + 2, vi + 3);
    else iarr.push(vi, vi + 1, vi + 2, vi + 1, vi + 3, vi + 2);
    // kerb face down to the road plane
    arr.push(axI, yTop, azI, bxI, yTop, bzI, bxI, Y_ROAD, bzI, axI, Y_ROAD, azI);
    iarr.push(vi + 4, vi + 5, vi + 6, vi + 4, vi + 6, vi + 7);
    return vi + 8;
  };

  for (const r of city.roads) {
    const w = WIDTH[r.hw] || 7;
    const p = r.p;
    const kerb = w >= 9 ? 3.6 : 2.2;

    for (let i = 0; i < p.length - 1; i++) {
      const [ax, az] = p[i], [bx, bz] = p[i + 1];
      if (w >= 9) {
        vw = slab(posWalk, idxWalk, vw, ax, az, bx, bz, kerb, w * 0.5 + kerb * 0.5, Y_WALK, 1);
        vw = slab(posWalk, idxWalk, vw, ax, az, bx, bz, kerb, -(w * 0.5 + kerb * 0.5), Y_WALK, -1);
      }
      v = strip(pos, idx, v, ax, az, bx, bz, w, 0, Y_ROAD);

      // dashed centre line on anything that would carry traffic markings
      if (w >= 12) {
        const L = Math.hypot(bx - ax, bz - az);
        const dash = 3.6, gap = 7.5;
        const n = Math.floor(L / (dash + gap)) + 1;
        for (let k = 0; k < n; k++) {
          const t0 = k * (dash + gap) / L;
          const t1 = Math.min(1, (k * (dash + gap) + dash) / L);
          if (t0 >= 1) break;
          const x0 = ax + (bx - ax) * t0, z0 = az + (bz - az) * t0;
          const x1 = ax + (bx - ax) * t1, z1 = az + (bz - az) * t1;
          vm = strip(posMark, idxMark, vm, x0, z0, x1, z1, 0.24, 0, Y_MARK);
        }
      }
    }

    // junction fill, carriageway only
    for (let i = 1; i < p.length - 1; i++) {
      const [x, z] = p[i];
      const hw2 = w * 0.5;
      pos.push(x - hw2, Y_ROAD, z - hw2, x + hw2, Y_ROAD, z - hw2,
               x + hw2, Y_ROAD, z + hw2, x - hw2, Y_ROAD, z + hw2);
      idx.push(v, v + 2, v + 1, v + 1, v + 2, v + 3);
      v += 4;
    }
  }

  const mk = (p, ix, color, rough = 0.95, side = THREE.FrontSide) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
    g.setIndex(ix);
    // every strip is emitted in whatever direction OSM happens to draw the way,
    // so the winding cannot decide the normal: these are flat ground, up is up
    const n = new Float32Array(p.length);
    for (let i = 1; i < n.length; i += 3) n[i] = 1;
    g.setAttribute('normal', new THREE.BufferAttribute(n, 3));
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
      color, roughness: rough, metalness: 0.0, side,
    }));
    m.receiveShadow = true;
    return m;
  };
  if (posWalk.length) baseGroup.add(mk(posWalk, idxWalk, 0x8f8b81, 0.95, THREE.DoubleSide));   // kerb, pavement
  if (pos.length) baseGroup.add(mk(pos, idx, 0x55555a, 0.88));         // asphalt
  if (posMark.length) {
    const m = mk(posMark, idxMark, 0xc8c5bb);   // paint
    // a 0.24 m dash is under a pixel past ~180 m; left alone it crawls along
    // every road as the view turns, which is the strongest ground flicker left
    fadeGroundDetail(m.material, 160, 340, false, 0x55555a);
    baseGroup.add(m);
  }
}

// ---------------------------------------------------------------- plaza
const buildingGroup = new THREE.Group();
scene.add(buildingGroup);

// 光谷广场 is the one place in the city everyone knows, and OSM holds it as a
// 32 m trunk ring plus a station polygon — both of which flatten it. The ring
// centre and radius here are a circle fit to the OSM ring ways (50 vertices,
// residual 0.24 m); the material bands come from a radial colour sample of the
// z19 imagery, which reads: lawn to 33 m, white lattice canopy 33-49 m, tree
// belt to 72 m, carriageway 74-101 m, outer pavement to 107 m.
if (city.plaza) {
  const P = city.plaza;
  const seg = 192;
  const flat = (r0, r1, y, color, extra = {}) => {
    const g = new THREE.RingGeometry(r0, r1, seg, 1);
    g.rotateX(-Math.PI / 2);
    upNormals(g);
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
      color, roughness: 0.95, metalness: 0.0, ...extra,
    }));
    m.position.set(P.c[0], y, P.c[1]);
    m.receiveShadow = true;
    baseGroup.add(m);
    return m;
  };

  flat(0, P.lawn, 0.205, 0x5f6e46);            // lawn, with the word 光谷广场
  flat(P.road_in, P.road_out, 0.215, 0x4f4f55); // carriageway, above the OSM ribbon
  flat(P.road_out, P.walk_out, 0.225, 0x8f8b81); // outer pavement
  flat(P.lawn, P.road_in, 0.222, 0x8f8b81);     // kerb + inner pavement

  // lane separators on the ring. The OSM ribbon under the plaza already has
  // dashes along its centreline, but they sit 0.1 m below the carriageway
  // drawn here, so the ring has to carry its own.
  {
    const pos = [], idx = [];
    const addDash = (r, a0, aLen, w, y) => {
      const v0 = pos.length / 3;
      const segs = 2;
      for (let i = 0; i <= segs; i++) {
        const a = a0 + aLen * (i / segs);
        const ca = Math.cos(a), sa = Math.sin(a);
        pos.push(P.c[0] + ca * (r - w / 2), y, P.c[1] + sa * (r - w / 2),
                 P.c[0] + ca * (r + w / 2), y, P.c[1] + sa * (r + w / 2));
      }
      for (let i = 0; i < segs; i++) {
        const b = v0 + i * 2;
        idx.push(b, b + 2, b + 1, b + 1, b + 2, b + 3);
      }
    };
    const dash = 3.6, gap = 7.5;
    for (const r of [81.5, 90.0, 98.5]) {
      const n = Math.floor((2 * Math.PI * r) / (dash + gap));
      for (let k = 0; k < n; k++) addDash(r, (k * (dash + gap)) / r, dash / r, 0.22, 0.245);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex(idx);
    upNormals(g);
    const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
      color: 0xc8c5bb, roughness: 0.9, metalness: 0.0,
    }));
    mesh.receiveShadow = true;
    baseGroup.add(mesh);
  }

  // pale stone spokes linking the canopy to the carriageway
  for (let k = 0; k < P.paths; k++) {
    const a0 = (k / P.paths) * Math.PI * 2 + 0.06;
    const g = new THREE.RingGeometry(40, P.road_in, 4, 1, a0, 0.05);
    g.rotateX(-Math.PI / 2);
    upNormals(g);
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
      color: 0xa8a396, roughness: 0.95, metalness: 0.0,
    }));
    m.position.set(P.c[0], 0.218, P.c[1]);
    m.receiveShadow = true;
    baseGroup.add(m);
  }

  // The white lattice ring over the sunken 光谷广场综合体. A tapered drum reads
  // as a bunker at eye level, so the band is vertical, carries a glazed strip
  // and stands on visible mullions — what identifies the square from the air is
  // still the bright ring inside the green belt.
  {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xe4e8e4, roughness: 0.42, metalness: 0.25, side: THREE.DoubleSide,
    });
    const glassMat = new THREE.MeshStandardMaterial({
      color: 0x3d4a52, roughness: 0.18, metalness: 0.35, side: THREE.DoubleSide,
    });
    const H = P.canopy_h;
    const wallOut = new THREE.Mesh(
      new THREE.CylinderGeometry(P.canopy_out, P.canopy_out, H, seg, 1, true), mat);
    const wallIn = new THREE.Mesh(
      new THREE.CylinderGeometry(P.canopy_in, P.canopy_in, H, seg, 1, true), mat);
    const glazing = new THREE.Mesh(
      new THREE.CylinderGeometry(P.canopy_out + 0.06, P.canopy_out + 0.06, H * 0.46, seg, 1, true), glassMat);
    const top = new THREE.RingGeometry(P.canopy_in, P.canopy_out, seg, 1);
    top.rotateX(-Math.PI / 2);
    upNormals(top);
    const roof = new THREE.Mesh(top, mat);
    const lip = new THREE.RingGeometry(P.canopy_out, P.canopy_out + 1.8, seg, 1);
    lip.rotateX(-Math.PI / 2);
    upNormals(lip);
    const brim = new THREE.Mesh(lip, mat);

    wallOut.position.set(P.c[0], H / 2, P.c[1]);
    wallIn.position.set(P.c[0], H / 2, P.c[1]);
    glazing.position.set(P.c[0], H * 0.40, P.c[1]);
    roof.position.set(P.c[0], H, P.c[1]);
    brim.position.set(P.c[0], H - 0.35, P.c[1]);
    for (const o of [wallOut, wallIn, glazing, roof, brim]) {
      o.castShadow = true;
      o.receiveShadow = true;
      buildingGroup.add(o);
    }

    // mullions: 48 ribs read as the lattice steelwork
    {
      const ribs = 48;
      const geo = new THREE.BoxGeometry(0.3, H, 0.5);
      const mesh = new THREE.InstancedMesh(geo, mat, ribs);
      const m4 = new THREE.Matrix4(), qq = new THREE.Quaternion();
      const vv = new THREE.Vector3(), sc = new THREE.Vector3(1, 1, 1);
      for (let i = 0; i < ribs; i++) {
        const a = (i / ribs) * Math.PI * 2;
        vv.set(P.c[0] + Math.cos(a) * (P.canopy_out + 0.22), H / 2,
               P.c[1] + Math.sin(a) * (P.canopy_out + 0.22));
        qq.setFromAxisAngle(new THREE.Vector3(0, 1, 0), -a);
        m4.compose(vv, qq, sc);
        mesh.setMatrixAt(i, m4);
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.castShadow = true;
      buildingGroup.add(mesh);
    }
  }
}

// ---------------------------------------------------------------- buildings

const KIND_INDEX = {
  residential: 0, apartments: 0, house: 0, detached: 0, dormitory: 0, hut: 0,
  bungalow: 0, terrace: 0, cabin: 0, farm: 0, static_caravan: 0,
  office: 1, hotel: 1, government: 1,
  commercial: 2, retail: 2, supermarket: 2, mall: 2, bank: 2,
  industrial: 3, warehouse: 3, factory: 3, manufacture: 3, hangar: 3,
  school: 4, university: 4, college: 4, kindergarten: 4, hospital: 4,
  civic: 4, public: 4, museum: 4, church: 4, temple: 4, train_station: 4,
  garage: 5, garages: 5, parking: 5, roof: 5, service: 5, kiosk: 5,
  shed: 5, hut2: 5, ruins: 5, construction: 0, yes: 0,
};

// Crowns for the named towers. A bare extrusion of a 222 m footprint reads as a
// grey slab at distance; these add the setback top and, for the two tallest, a
// mast. [plan scale at the top, crown height m, mast height m]. The crown
// height is an estimate from the satellite silhouette, not a survey figure.
const CROWN = {
  '光谷新世界T1': [0.68, 16.0, 11.0],
  '光谷新世界T2': [0.74, 11.0, 0.0],
  '保利国际中心': [0.70, 13.0, 4.0],
  '光谷新世界T+': [0.79, 8.0, 0.0],
  '华美达大酒店': [0.84, 6.0, 0.0],
};

function hash1(n) {
  const s = Math.sin(n * 127.1) * 43758.5453;
  return s - Math.floor(s);
}

function buildBuildings(list) {
  const pos = [], nrm = [], auv = [], aroof = [], akind = [], ah = [], aseed = [], idx = [];
  let v = 0;
  const V2 = THREE.Vector2;

  const push = (x, y, z, nx, ny, nz, u, vv, roof, kind, h, seed) => {
    pos.push(x, y, z);
    nrm.push(nx, ny, nz);
    auv.push(u, vv);
    aroof.push(roof[0], roof[1], roof[2]);
    akind.push(kind);
    ah.push(h);
    aseed.push(seed);
    return v++;
  };

  let spilled = 0;
  for (let bi = 0; bi < list.length; bi++) {
    const b = list[bi];
    let pts = b.p.map(([x, z]) => new V2(x, z));
    if (pts.length >= 2) {
      const a0 = pts[0], a1 = pts[pts.length - 1];
      // GeoJSON rings repeat the first vertex; ShapeUtils.triangulateShape
      // mutates the array, so the duplicate has to go before indices are built
      if (Math.abs(a0.x - a1.x) < 1e-6 && Math.abs(a0.y - a1.y) < 1e-6) pts.pop();
    }
    if (pts.length < 3) continue;

    let A = 0;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i], q = pts[(i + 1) % pts.length];
      A += p.x * q.y - q.x * p.y;
    }
    if (A < 0) pts = pts.slice().reverse();
    if (Math.abs(A) < 1) continue;

    const h = Math.max(2.6, b.h);
    let kind = KIND_INDEX[b.k] ?? 0;
    // Much of the CBD is tagged building=yes, so the 70 m+ towers were drawn
    // with the residential facade — the single most wrong-looking thing in the
    // skyline. A 70 m building on a 1,200 m² plate is an office tower.
    if (kind <= 2 && h >= 70 && b.a >= 1200) kind = 1;
    const seed = hash1(bi + 1);
    const roof = b.c;

    // walls
    let arc = 0;
    const n = pts.length;
    const base = [];
    for (let i = 0; i < n; i++) {
      const p0 = pts[i], p1 = pts[(i + 1) % n];
      const dx = p1.x - p0.x, dz = p1.y - p0.y;
      const len = Math.hypot(dx, dz);
      if (len < 0.05) continue;
      const nx = dz / len, nz = -dx / len;
      const i0 = push(p0.x, 0, p0.y, nx, 0, nz, arc, 0, roof, kind, h, seed);
      const i1 = push(p1.x, 0, p1.y, nx, 0, nz, arc + len, 0, roof, kind, h, seed);
      const i2 = push(p1.x, h, p1.y, nx, 0, nz, arc + len, h, roof, kind, h, seed);
      const i3 = push(p0.x, h, p0.y, nx, 0, nz, arc, h, roof, kind, h, seed);
      idx.push(i0, i1, i2, i0, i2, i3);
      base.push([p0, p1, arc, len]);
      arc += len;
    }

    // roof cap
    const tris = THREE.ShapeUtils.triangulateShape(pts, []);
    const cy = h;
    const capIdx = new Map();
    for (const t of tris) {
      const ids = [];
      for (const k of t) {
        if (!capIdx.has(k)) {
          const p = pts[k];
          capIdx.set(k, push(p.x, cy, p.y, 0, 1, 0, p.x, p.y, roof, kind, h, seed));
        }
        ids.push(capIdx.get(k));
      }
      idx.push(ids[0], ids[2], ids[1]);
    }

    let minx = 1e9, maxx = -1e9, minz = 1e9, maxz = -1e9;
    for (const p of pts) {
      if (p.x < minx) minx = p.x; if (p.x > maxx) maxx = p.x;
      if (p.y < minz) minz = p.y; if (p.y > maxz) maxz = p.y;
    }
    // A box placed by bounding box alone drifts into a concave corner or
    // past a curved facade, where it hangs in the air above the roof line.
    const inPoly = (x, y) => {
      let c = false;
      for (let i = 0, j = n - 1; i < n; j = i++) {
        const xi = pts[i].x, yi = pts[i].y, xj = pts[j].x, yj = pts[j].y;
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
      }
      return c;
    };
    const insideBox = (bx, bz, w, d, m) => inPoly(bx - w / 2 - m, bz - d / 2 - m)
      && inPoly(bx + w / 2 + m, bz - d / 2 - m)
      && inPoly(bx + w / 2 + m, bz + d / 2 + m)
      && inPoly(bx - w / 2 - m, bz + d / 2 + m);

    // crown: a tapered top on the named towers, plus a mast on the two tallest
    const CN = CROWN[b.n || ''];
    if (CN) {
      const kk = CN[0], ch = CN[1], mast = CN[2];
      let ccx = 0, ccz = 0;
      for (const p of pts) { ccx += p.x; ccz += p.y; }
      ccx /= n; ccz /= n;
      const top = pts.map(p => new V2(ccx + (p.x - ccx) * kk, ccz + (p.y - ccz) * kk));
      const y1 = cy + ch;
      let carc = 0;
      for (let i = 0; i < n; i++) {
        const p = pts[i], q = pts[(i + 1) % n];
        const tp = top[i], tq = top[(i + 1) % n];
        const ex = q.x - p.x, ez = q.y - p.y;
        const L = Math.hypot(ex, ez);
        if (L < 0.05) continue;
        const nx = ez / L, nz = -ex / L;
        // side normal of a frustum leans outward by (inset / rise)
        const ins = 0.5 * (Math.hypot(p.x - tp.x, p.y - tp.y) + Math.hypot(q.x - tq.x, q.y - tq.y));
        const ln = Math.hypot(ch, Math.max(0.01, ins));
        const ny = Math.max(0.05, ins / ln), nh = ch / ln;
        // u/v as on the walls below: the facade shader tiles from these, and a
        // crown with u = 0 everywhere comes out a flat dark band
        const a = push(p.x, cy, p.y, nx * nh, ny, nz * nh, carc, cy, roof, kind, h, seed);
        const bb = push(q.x, cy, q.y, nx * nh, ny, nz * nh, carc + L, cy, roof, kind, h, seed);
        const c = push(tq.x, y1, tq.y, nx * nh, ny, nz * nh, carc + L, y1, roof, kind, h, seed);
        const dd = push(tp.x, y1, tp.y, nx * nh, ny, nz * nh, carc, y1, roof, kind, h, seed);
        idx.push(a, bb, c, a, c, dd);
        carc += L;
      }
      const capTris = THREE.ShapeUtils.triangulateShape(top.map(p => p.clone()), []);
      const capId = top.map(p => push(p.x, y1, p.y, 0, 1, 0, p.x, p.y, roof, kind, h, seed));
      for (const t of capTris) idx.push(capId[t[0]], capId[t[2]], capId[t[1]]);
      if (mast > 0) boxInto(push, idx, ccx, y1, ccz, 1.7, mast, 1.7, roof, kind, h, seed);
    }

    // rooftop plant: breaks the flat-prism silhouette at distance
    // Curved footprints (the cylindrical towers around 光谷广场) project a
    // dipping top rim, so any box on that roof appears to hover above the
    // silhouette. Keep the plant for rectilinear blocks only.
    if (h > 16 && b.a > 220 && pts.length <= 10) {
      const nBox = Math.min(4, Math.max(1, Math.floor(b.a / 900)));
      for (let k = 0; k < nBox; k++) {
        const r1 = hash1(bi * 7.3 + k * 3.1), r2 = hash1(bi * 2.7 + k * 5.9);
        const r3 = hash1(bi * 9.1 + k * 1.7), r4 = hash1(bi * 4.3 + k * 8.3);
        const cw = 2.2 + r3 * Math.min(7, Math.max(2, (maxx - minx) * 0.16));
        const cd = 2.2 + r4 * Math.min(7, Math.max(2, (maxz - minz) * 0.16));
        const bx = minx + (0.2 + 0.6 * r1) * (maxx - minx);
        const bz = minz + (0.2 + 0.6 * r2) * (maxz - minz);
        const m = 0.6;
        if (!insideBox(bx, bz, cw, cd, m)) continue;
        const bh = 1.2 + r3 * 2.6 + (h > 60 ? 2.5 : 0);
        boxInto(push, idx, bx, cy, bz, cw, bh, cd, roof, kind, h, seed);
      }
    }

    // Mall plates. 光谷·世界城步行街 arrives as one 266 x 300 m outline, and a
    // single extrusion of it is 70,000 m² of blank grey roof sitting a hundred
    // metres from the roundabout — the flattest thing in the core area. Real
    // mall roofs are a field of linear skylights and packaged plant, so lay one
    // out on a grid that follows the plate's long axis.
    if (h <= 45 && b.a >= 4200) {
      const along = (maxx - minx) >= (maxz - minz);
      const S0 = along ? maxz - minz : maxx - minx;
      const nLines = Math.min(7, Math.max(3, Math.round(S0 / 36)));
      const step = S0 / nLines;
      const segL = 15, gap = 5.0, w = 2.8;
      // derived from the sampled roof, not a fixed pale blue: 光谷资本大厦's roof
      // samples near-white, and fixed-colour skylights vanish into it
      const skyRoof = [
        Math.min(255, roof[0] * 0.68 + 26),
        Math.min(255, roof[1] * 0.76 + 34),
        Math.min(255, roof[2] * 0.84 + 40),
      ];
      let placed = 0;
      for (let li = 0; li < nLines && placed < 150; li++) {
        const across = (along ? minz : minx) + step * (li + 0.5);
        const plantLine = li % 4 === 3;
        for (let u = (along ? minx : minz) + 10; u < (along ? maxx : maxz) - 10; u += segL + gap) {
          if (placed >= 150) break;
          const px = along ? u + segL / 2 : across;
          const pz = along ? across : u + segL / 2;
          if (plantLine) {
            const pw = 4.6, pd = 4.6, r = hash1(bi * 5.3 + u * 0.7 + li);
            if (!insideBox(px, pz, pw, pd, 1.2)) continue;
            boxInto(push, idx, px, cy, pz, pw, 1.2 + r * 1.5, pd, roof, kind, h, seed);
          } else {
            const sw = along ? segL : w, sd = along ? w : segL;
            if (!insideBox(px, pz, sw, sd, 1.5)) continue;
            boxInto(push, idx, px, cy, pz, sw, 0.85, sd, skyRoof, kind, h, seed);
          }
          placed++;
        }
      }
    }

    // pitched roof: red-tile buildings in the older villages read wrong as prisms
    const reddish = roof[0] > roof[1] + 12 && roof[0] > roof[2] + 22;
    if (reddish && h <= 26 && b.a > 45 && b.a < 2200 && !idx.length === false) {
      const rc = new V2(0, 0);
      for (const p of pts) { rc.x += p.x; rc.y += p.y; }
      rc.multiplyScalar(1 / pts.length);
      const k = 0.32;
      const pitch = Math.min(5.0, Math.sqrt(b.a) * 0.14 + 1.2);
      const apex = [];
      for (const p of pts) {
        const q = new V2(rc.x + (p.x - rc.x) * (1 - k), rc.y + (p.y - rc.y) * (1 - k));
        apex.push(q);
      }
      const top = h + pitch;
      const ai = [];
      for (let i = 0; i < n; i++) {
        const p = pts[i], q = apex[i];
        const pc = pts[(i + 1) % n], qc = apex[(i + 1) % n];
        const ex = qc.x - q.x, ez = qc.y - q.y;
        const L = Math.hypot(ex, ez) || 1;
        const nxx = ez / L, nzz = -ex / L;
        const ny = 0.80;
        const a = push(p.x, h, p.y, nxx, ny, nzz, 0, 0, roof, kind, h, seed);
        const bb = push(pc.x, h, pc.y, nxx, ny, nzz, 0, 0, roof, kind, h, seed);
        const c = push(qc.x, top, qc.y, nxx, ny, nzz, 0, 0, roof, kind, h, seed);
        const d = push(q.x, top, q.y, nxx, ny, nzz, 0, 0, roof, kind, h, seed);
        idx.push(a, bb, c, a, c, d);
        ai.push(a, bb, c, d);
      }
      const ridge = THREE.ShapeUtils.triangulateShape(apex, []);
      const m = [];
      for (let i = 0; i < apex.length; i++) {
        const q = apex[i];
        m.push(push(q.x, top, q.y, 0, 1, 0, q.x, q.y, roof, kind, h, seed));
      }
      for (const t of ridge) idx.push(m[t[0]], m[t[2]], m[t[1]]);
    }
    spilled++;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
  geo.setAttribute('aUV', new THREE.Float32BufferAttribute(auv, 2));
  geo.setAttribute('aRoof', new THREE.Float32BufferAttribute(aroof, 3));
  geo.setAttribute('aKind', new THREE.Float32BufferAttribute(akind, 1));
  geo.setAttribute('aH', new THREE.Float32BufferAttribute(ah, 1));
  geo.setAttribute('aSeed', new THREE.Float32BufferAttribute(aseed, 1));
  geo.setIndex(idx);
  geo.computeBoundingSphere();
  return geo;
}

function boxInto(push, idx, cx, y0, cz, w, h, d, roof, kind, bh, seed) {
  const hw = w / 2, hd = d / 2, y1 = y0 + h;
  const faces = [
    [[-hw, -hd], [hw, -hd], [0, 0, -1]],
    [[hw, -hd], [hw, hd], [1, 0, 0]],
    [[hw, hd], [-hw, hd], [0, 0, 1]],
    [[-hw, hd], [-hw, -hd], [-1, 0, 0]],
  ];
  for (const [a, b, nn] of faces) {
    const i0 = push(cx + a[0], y0, cz + a[1], nn[0], nn[1], nn[2], 0, 0, roof, kind, bh, seed);
    const i1 = push(cx + b[0], y0, cz + b[1], nn[0], nn[1], nn[2], 0, 0, roof, kind, bh, seed);
    const i2 = push(cx + b[0], y1, cz + b[1], nn[0], nn[1], nn[2], 0, 0, roof, kind, bh, seed);
    const i3 = push(cx + a[0], y1, cz + a[1], nn[0], nn[1], nn[2], 0, 0, roof, kind, bh, seed);
    idx.push(i0, i1, i2, i0, i2, i3);
  }
  const t = [
    [cx - hw, cz - hd, cx + hw, cz - hd, cx + hw, cz + hd, cx - hw, cz + hd],
  ][0];
  const c0 = push(t[0], y1, t[1], 0, 1, 0, 0, 0, roof, kind, bh, seed);
  const c1 = push(t[2], y1, t[3], 0, 1, 0, 0, 0, roof, kind, bh, seed);
  const c2 = push(t[4], y1, t[5], 0, 1, 0, 0, 0, roof, kind, bh, seed);
  const c3 = push(t[6], y1, t[7], 0, 1, 0, 0, 0, roof, kind, bh, seed);
  idx.push(c0, c2, c1, c0, c3, c2);
}

// ---------------------------------------------------------------- facade shader
const cityMat = new THREE.MeshStandardMaterial({
  color: 0xffffff, roughness: 0.85, metalness: 0.0,
  polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
});

cityMat.onBeforeCompile = (shader) => {
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', `#include <common>
      attribute vec2 aUV;
      attribute vec3 aRoof;
      attribute float aKind;
      attribute float aH;
      attribute float aSeed;
      varying vec2 vFuv;
      varying vec3 vRoof;
      varying float vKind;
      varying float vH;
      varying float vSeed;
      varying vec3 vObj;
    `)
    .replace('#include <begin_vertex>', `#include <begin_vertex>
      vFuv = aUV; vRoof = aRoof; vKind = aKind; vH = aH; vSeed = aSeed;
      vObj = position;
    `);

  shader.fragmentShader = shader.fragmentShader
    .replace('#include <common>', `#include <common>
      varying vec2 vFuv;
      varying vec3 vRoof;
      varying float vKind;
      varying float vH;
      varying float vSeed;
      varying vec3 vObj;
      float h21(vec2 p) { p = fract(p * vec2(127.31, 311.7)); p += dot(p, p + 34.23); return fract(p.x * p.y); }
      // Every cell-space edge is widened to roughly a pixel by the caller's
      // gEdge. A fixed 8 cm transition is far narrower than one pixel at any
      // useful distance, so window frames flipped whole pixels on and off and
      // the whole skyline sparkled while orbiting.
      float gEdge = 0.0125;
      float band(float x, float a, float b) {
        return smoothstep(a - gEdge, a + gEdge, x) * (1.0 - smoothstep(b - gEdge, b + gEdge, x));
      }
      float rectM(vec2 f, vec2 lo, vec2 hi) { return band(f.x, lo.x, hi.x) * band(f.y, lo.y, hi.y); }
      vec3 wallTint(float kind, float seed) {
        float r0 = h21(vec2(seed * 41.3, 1.7));
        float r1 = h21(vec2(seed * 91.7, kind + 3.1));
        float r2 = h21(vec2(seed * 17.3, kind + 8.4));
        vec3 c;
        if (kind < 0.5) {
          // 武汉住宅几种主流外装：米黄涂料、灰白瓷砖、浅粉、浅灰蓝、旧灰
          if (r0 < 0.30)      c = vec3(0.88, 0.82, 0.69);
          else if (r0 < 0.56) c = vec3(0.82, 0.81, 0.78);
          else if (r0 < 0.73) c = vec3(0.78, 0.65, 0.57);
          else if (r0 < 0.88) c = vec3(0.75, 0.78, 0.80);
          else                c = vec3(0.64, 0.65, 0.63);
        } else if (kind < 1.5) {
          c = mix(vec3(0.72, 0.78, 0.84), vec3(0.60, 0.66, 0.72), r1);
        } else if (kind < 2.5) {
          if (r0 < 0.5) c = vec3(0.84, 0.78, 0.68);
          else          c = vec3(0.72, 0.70, 0.68);
        } else if (kind < 3.5) {
          if (r0 < 0.35) c = vec3(0.72, 0.76, 0.78);      // 蓝灰彩钢
          else if (r0 < 0.6) c = vec3(0.68, 0.72, 0.74);
          else           c = vec3(0.78, 0.78, 0.76);
        } else if (kind < 4.5) {
          c = mix(vec3(0.90, 0.85, 0.74), vec3(0.80, 0.78, 0.73), r1);
        } else {
          c = mix(vec3(0.76, 0.75, 0.71), vec3(0.66, 0.66, 0.64), r1);
        }
        // these were authored as display sRGB; the shader needs linear
        return pow(c, vec3(2.2)) * (0.98 + 0.10 * r2);
      }
      float gWin; float gGlass; float gRoofMask;
    `)
    .replace('#include <color_fragment>', `#include <color_fragment>
      {
        vec3 nrm = normalize(vNormal);
        // 0.35..0.72 meant the tilted crown sides (nrm.y ≈ 0.48) were painted
        // with the concrete roof tone; pitched roofs normalise to 0.62, roof
        // caps to 1.0, so the split sits between the crowns and the tiles.
        gRoofMask = smoothstep(0.50, 0.63, nrm.y);
        vec3 wall = wallTint(vKind, vSeed);

        float floorH = (vKind > 0.5 && vKind < 2.5) ? 4.05 : 3.00;
        float colW = (vKind > 0.5 && vKind < 2.5) ? 2.30 : 3.30;
        float y = vObj.y;
        float arc = vFuv.x;

        vec2 cell = vec2(arc / colW, y / floorH);
        vec2 dcell = fwidth(cell);
        float sub = max(dcell.x, dcell.y);
        // Analytic AA: never let an edge be thinner than a pixel. This is what
        // MSAA cannot do for a procedural texture.
        gEdge = clamp(0.62 * sub, 0.0125, 0.5);
        // ...and once a window occupies fewer than ~4 px, collapse the pattern
        // to its mean tone so it cannot alias at all.
        float det = 1.0 - smoothstep(0.09, 0.28, sub);
        vec2 f = fract(cell);
        float fi = floor(cell.y);
        // one tone per window column: varying it per floor as well turns every
        // block into a checkerboard of white and black squares
        float rw = h21(vec2(floor(cell.x), vSeed * 57.0));
        // per-column tint averages out once a column is smaller than a few px
        rw = mix(0.5, rw, det);

        vec3 glassCol = mix(vec3(0.10, 0.14, 0.18), vec3(0.36, 0.45, 0.53), 0.30 + 0.70 * rw);
        glassCol = mix(glassCol, vec3(0.56, 0.64, 0.71), clamp(y / 95.0, 0.0, 1.0));

        float wm = 0.0;
        float gs = 0.0;
        float extraShade = 0.0;

        if (vKind < 0.5) {
          // 住宅：层间板带 + 窗洞 + 局部凹阳台 + 空调机位
          float bay = floor(cell.x);
          float bayVar = h21(vec2(bay, vSeed * 71.0));
          float slab = (1.0 - smoothstep(0.02 - gEdge, 0.15 + gEdge, f.y)) * det;
          wall = mix(wall, vec3(0.93, 0.92, 0.89), slab * 0.55);
          wm = rectM(f, vec2(0.28, 0.30), vec2(0.72, 0.74));
          gs = 0.90;
          extraShade += 0.10 * band(f.y, 0.15, 0.22) * det;
          if (bayVar > 0.58) {
            float loggia = band(f.y, 0.16, 0.46) * band(f.x, 0.07, 0.93);
            wm = max(wm, loggia * 0.62 * det);
            extraShade += 0.16 * loggia * det;
          }
          float ac = step(0.90, h21(vec2(fi * 1.7, bay * 2.3 + vSeed * 11.0))) * det;
          wm = mix(wm, 0.62, ac * rectM(f, vec2(0.02, 0.40), vec2(0.18, 0.64)));
          gGlass = 0.82;
        } else if (vKind < 1.5) {
          // 办公：幕墙 + 层间梁
          float spandrel = band(f.y, 0.80, 1.0);
          wm = mix(0.94, 0.14, spandrel);
          gs = 0.95;
          wm *= 1.0 - 0.55 * band(f.x, 0.0, 0.05);
          extraShade += 0.18 * spandrel * det;
          gGlass = 0.95;
        } else if (vKind < 2.5) {
          // 商业：大玻璃 + 横向分格
          wm = rectM(f, vec2(0.10, 0.22), vec2(0.90, 0.86));
          gs = 0.90;
          extraShade += 0.12 * (1.0 - smoothstep(0.0, 0.10, min(f.y, 1.0 - f.y))) * det;
          gGlass = 0.88;
        } else if (vKind < 3.5) {
          // 工业：竖向压型钢板 + 高侧窗
          float rib = 0.5 + 0.5 * cos(arc / 1.15 * 6.2831);
          extraShade += 0.13 * (1.0 - rib) * det;   // 1.15 m ribs alias hard at range
          wm = band(f.y, 0.55, 0.78) * band(f.x, 0.12, 0.88) * smoothstep(0.5 - gEdge, 0.5 + gEdge, fract(cell.x * 0.5));
          gs = 0.60;
          gGlass = 0.55;
        } else if (vKind < 4.5) {
          // 学校 / 公共：大窗 + 水平色带
          wm = rectM(f, vec2(0.16, 0.32), vec2(0.84, 0.84));
          gs = 0.85;
          extraShade += 0.13 * band(f.y, 0.0, 0.13) * det;
          gGlass = 0.82;
        } else {
          wm = rectM(f, vec2(0.30, 0.40), vec2(0.70, 0.80));
          gs = 0.70;
          gGlass = 0.70;
        }

        // ground floors
        if (y < 4.6) {
          wall *= 0.90;
          if (vKind > 1.5 && vKind < 2.5) {
            float shop = smoothstep(0.35, 1.20, y) * (1.0 - smoothstep(3.1, 4.6, y));
            wm = max(wm, 0.90 * shop);
            gs = 0.95;
          }
        }
        if (y < 1.0) wall *= 0.86;

        // sub-pixel cells fade to mean coverage instead of sparkling
        gWin = mix(0.30, wm, det) * gs;

        vec3 col = mix(wall, glassCol, gWin);
        col *= 1.0 - extraShade;
        col *= 1.0 - 0.12 * smoothstep(0.6, 1.0, y / max(vH, 1.0));

        // real roof colour straight from the imagery, regularised so the
        // sample noise (shadow, moss, tar patches) does not read as dirt
        vec3 roof = pow(vRoof / 255.0, vec3(2.2));
        float rl = dot(roof, vec3(0.299, 0.587, 0.114));
        roof = mix(roof, vec3(rl), 0.22);
        // concrete decks sit well below the sampled highlight; without this the
        // whole city reads as white paper under a 2-stop sun
        roof = min(roof * 0.78, vec3(0.34));
        roof *= 0.78 + 0.34 * h21(vec2(vSeed * 13.0, 7.3));
        col = mix(col, roof, gRoofMask);
        diffuseColor.rgb *= col;
      }
    `)
    .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
      roughnessFactor = mix(mix(0.92, 0.26, gWin), 0.88, gRoofMask);
    `)
    .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>
      metalnessFactor = mix(0.16 * gWin, 0.02, gRoofMask);
    `);
};

const buildings = new THREE.Mesh(buildBuildings(city.buildings), cityMat);
buildings.castShadow = true;
buildings.receiveShadow = true;
buildingGroup.add(buildings);

// ---------------------------------------------------------------- trees
const treeGroup = new THREE.Group();
scene.add(treeGroup);
{
  const S = 256;
  const cv = document.createElement('canvas');
  cv.width = cv.height = S;
  const g2 = cv.getContext('2d');

  let seed = 20260707;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);

  g2.fillStyle = '#57452f';
  g2.fillRect(S * 0.5 - S * 0.013, S * 0.50, S * 0.026, S * 0.50);

  // canopy built from hundreds of small clumps: a single soft blob reads as a
  // flat cutout the moment you stand under it
  for (let i = 0; i < 420; i++) {
    const a = rnd() * Math.PI * 2;
    const rr = Math.sqrt(rnd());
    const cx = 0.5 + Math.cos(a) * rr * 0.305;
    const cy = 0.40 + Math.sin(a) * rr * 0.275;
    const rad = (0.028 + rnd() * 0.030) * (1.25 - rr * 0.45);
    const up = Math.min(1, Math.max(0, (0.60 - cy) / 0.42));
    const l = 0.26 + 0.30 * up + rnd() * 0.12 - rr * 0.10;
    g2.fillStyle = `rgb(${Math.round(l * 205)},${Math.round(l * 240)},${Math.round(l * 145)})`;
    g2.beginPath();
    g2.arc(cx * S, cy * S, rad * S, 0, Math.PI * 2);
    g2.fill();
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;

  const geo = new THREE.BufferGeometry();
  const p = [], uvs = [], ix = [];
  const quad = (ang) => {
    const c = Math.cos(ang), s = Math.sin(ang);
    const base = p.length / 3;
    for (const [u, v] of [[-0.5, 0], [0.5, 0], [0.5, 1], [-0.5, 1]]) {
      p.push(u * c, v, u * s);
      uvs.push(u + 0.5, v);
    }
    ix.push(base, base + 1, base + 2, base, base + 2, base + 3);
  };
  quad(0); quad(Math.PI / 3); quad((2 * Math.PI) / 3);
  geo.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(ix);
  geo.computeVertexNormals();

  const mat = new THREE.MeshLambertMaterial({
    map: tex, alphaTest: 0.25, side: THREE.DoubleSide, color: 0xffffff,
    // Foliage cut out with a hard alphaTest at 1-2 px per canopy alternates
    // whole pixels on and off every frame, which is the single strongest
    // sparkle in the scene while orbiting. Alpha-to-coverage pushes the alpha
    // into the MSAA samples instead, so the edge resolves sub-pixel.
    alphaToCoverage: true,
  });
  // A canopy past ~300 m is a handful of pixels of leaf texture; with a hard
  // alpha test each of those pixels switches on and off as the view turns, and
  // 55k of them make the ground look like it is boiling. Dropping coverage with
  // distance turns that into a soft mass the MSAA resolve can average.
  mat.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <map_fragment>', `#include <map_fragment>
        diffuseColor.a *= mix(1.0, 0.45,
          smoothstep(280.0, 650.0, length(vViewPosition)));`);
  };
  const list = city.trees || [];
  const mesh = new THREE.InstancedMesh(geo, mat, list.length);
  mesh.castShadow = true;
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const col = new THREE.Color();
  for (let i = 0; i < list.length; i++) {
    const [x, z, s] = list[i];
    q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), (i * 2.399) % (Math.PI * 2));
    m.compose(
      new THREE.Vector3(x, 0, z),
      q,
      new THREE.Vector3(s * (7.5 + (i % 5) * 0.8), s * (10.0 + (i % 7) * 0.8), s * (7.5 + (i % 5) * 0.8))
    );
    mesh.setMatrixAt(i, m);
    const h = ((i * 2654435761) >>> 0) % 1000 / 1000;
    const t = 0.42 + 0.34 * h;
    col.setRGB(t * (0.92 + 0.18 * h), t * (1.0 + 0.10 * h), t * 0.78);
    mesh.setColorAt(i, col);
  }
  mesh.instanceMatrix.needsUpdate = true;
  treeGroup.add(mesh);
}

// ---------------------------------------------------------------- street level
// The aerial view proves the layout; only eye height proves the model is a
// city. Walking is a plain yaw/pitch camera with WASD and an AABB grid so you
// cannot walk through walls.
const WALK_EYE = 1.7;
let walkMode = false;
let yaw = 0, pitch = 0;
const keys = new Set();

const collGrid = new Map();
const CELL = 60;
for (const b of city.buildings) {
  let minX = 1e9, maxX = -1e9, minZ = 1e9, maxZ = -1e9;
  for (const [x, z] of b.p) {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const box = [minX, maxX, minZ, maxZ];
  for (let gx = Math.floor(minX / CELL); gx <= Math.floor(maxX / CELL); gx++) {
    for (let gz = Math.floor(minZ / CELL); gz <= Math.floor(maxZ / CELL); gz++) {
      const k = gx + ',' + gz;
      if (!collGrid.has(k)) collGrid.set(k, []);
      collGrid.get(k).push(box);
    }
  }
}

function blocked(x, z, r = 0.55) {
  const list = collGrid.get(Math.floor(x / CELL) + ',' + Math.floor(z / CELL));
  if (!list) return false;
  for (const [x0, x1, z0, z1] of list) {
    if (x > x0 - r && x < x1 + r && z > z0 - r && z < z1 + r) return true;
  }
  return false;
}

function nearestRoadPoint(from) {
  // Pick a point on a real street canyon rather than the middle of a plaza or
  // tunnel: score each road vertex by how many buildings face it.
  const MAIN = { motorway: 34, trunk: 32, primary: 24, secondary: 18, tertiary: 13, residential: 8.5 };
  let best = null, bestScore = -Infinity;
  for (const r of city.roads) {
    if (!MAIN[r.hw]) continue;
    const p = r.p;
    for (let i = 0; i < p.length - 1; i += 2) {
      const [x, z] = p[i];
      const [nx, nz] = p[i + 1];
      let score = 0;
      const list = [];
      for (let gx = Math.floor((x - 45) / CELL); gx <= Math.floor((x + 45) / CELL); gx++) {
        for (let gz = Math.floor((z - 45) / CELL); gz <= Math.floor((z + 45) / CELL); gz++) {
          const l = collGrid.get(gx + ',' + gz);
          if (l) list.push(...l);
        }
      }
      let area = 0;
      for (const [x0, x1, z0, z1] of list) {
        const dx = Math.max(x0 - x, 0, x - x1);
        const dz = Math.max(z0 - z, 0, z - z1);
        if (Math.hypot(dx, dz) < 28) area += 1;
      }
      score = Math.min(area, 14) * 3 - Math.hypot(x - from[0], z - from[1]) * 0.004;
      if (score > bestScore && !blocked(x, z, 1.2)) {
        bestScore = score;
        best = { x, z, dir: Math.atan2(-(nx - x), -(nz - z)) };
      }
    }
  }
  return best;
}

function setWalk(on) {
  walkMode = on;
  if (on) {
    controls.enabled = false;
    const p = nearestRoadPoint([controls.target.x, controls.target.z]);
    if (p) {
      camera.position.set(p.x, WALK_EYE, p.z);
      yaw = p.dir;
    } else {
      camera.position.set(controls.target.x, WALK_EYE, controls.target.z);
      yaw = 0;
    }
    pitch = -0.02;
    controls.target.set(camera.position.x - Math.sin(yaw), WALK_EYE, camera.position.z - Math.cos(yaw));
  } else {
    controls.enabled = true;
    controls.target.set(camera.position.x, 0, camera.position.z - 40);
    controls.update();
  }
  $('btnWalk').classList.toggle('on', on);
  $('walkHint').classList.toggle('show', on);
}

{
  const el = renderer.domElement;
  let drag = null;
  el.addEventListener('pointerdown', (e) => {
    if (!walkMode) return;
    drag = [e.clientX, e.clientY];
    el.setPointerCapture(e.pointerId);
  });
  el.addEventListener('pointermove', (e) => {
    if (!walkMode || !drag) return;
    yaw += (e.clientX - drag[0]) * 0.0042;
    pitch = Math.max(-1.35, Math.min(1.35, pitch + (e.clientY - drag[1]) * 0.0032));
    drag = [e.clientX, e.clientY];
  });
  el.addEventListener('pointerup', () => { drag = null; });
  addEventListener('keydown', (e) => keys.add(e.code));
  addEventListener('keyup', (e) => keys.delete(e.code));
}


// ---------------------------------------------------------------- cars
// One instanced body plus one instanced cabin. Parked ranks along the kerb do
// more for the sense of scale at eye level than any facade detail.
{
  const W = { motorway: 34, trunk: 32, primary: 24, secondary: 18, tertiary: 13,
              residential: 8.5, unclassified: 7 };
  let spots = [];
  for (const r of city.roads) {
    const w = W[r.hw];
    if (!w || w < 8) continue;
    const p = r.p;
    for (let i = 0; i < p.length - 1; i++) {
      const [ax, az] = p[i], [bx, bz] = p[i + 1];
      const L = Math.hypot(bx - ax, bz - az);
      if (L < 6) continue;
      const ux = (bx - ax) / L, uz = (bz - az) / L;
      const n = Math.floor(L / 9);
      for (let k = 0; k < n; k++) {
        if (Math.random() > 0.8) continue;
        const t = (k + 0.5) * 9 + (Math.random() - 0.5) * 3;
        const side = Math.random() < 0.5 ? -1 : 1;
        const off = (w * 0.5 - 1.5) * side;   // kerbside lane, not the pavement
        const x = ax + ux * t - uz * off;
        const z = az + uz * t + ux * off;
        if (blocked(x, z, 1.6)) continue;
        // the square is a hard surface at 0.2 m: a parked rank here pokes
        // through the carriageway, so the roundabout carries no parked cars
        if (city.plaza) {
          const pc = city.plaza.c;
          if (Math.hypot(x - pc[0], z - pc[1]) < city.plaza.walk_out + 12) continue;
        }
        spots.push([x, z, Math.atan2(ux, uz)]);
      }
    }
  }

  // Cars follow the LOD: keep the two detailed cores fully populated and thin
  // the outer districts, instead of a uniform sprinkle that leaves the centre
  // as empty as the farmland.
  const CORE = [LANDMARKS.square, LANDMARKS.central];
  const keep = [], rest = [];
  for (const s of spots) {
    if (CORE.some((c) => Math.hypot(s[0] - c[0], s[1] - c[1]) < 2600)) keep.push(s);
    else rest.push(s);
  }
  let s0 = 987654321;
  const rnd = () => ((s0 = (s0 * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let i = rest.length - 1; i > 0; i--) {
    const j = (rnd() * (i + 1)) | 0;
    const t = rest[i]; rest[i] = rest[j]; rest[j] = t;
  }
  const LIMIT = 24000;
  spots = keep.concat(rest.slice(0, Math.max(0, LIMIT - keep.length)));

  // Three body colours and one shared glasshouse: per-instance colour needs an
  // instanceColor buffer, and getting that buffer wrong silently draws every
  // car black. Separate meshes cost two extra draw calls and never fail.
  const bodyGeo = new THREE.BoxGeometry(1.86, 0.82, 4.42);
  bodyGeo.translate(0, 0.55, 0);
  const cabinGeo = new THREE.BoxGeometry(1.66, 0.62, 2.35);
  cabinGeo.translate(0, 1.25, -0.12);

  const GROUPS = [
    { color: 0xdfe0e0, rough: 0.38 },   // white / silver
    { color: 0x8f9499, rough: 0.40 },   // grey
    { color: 0x2a2d31, rough: 0.34 },   // dark
  ];
  const buckets = GROUPS.map(() => []);

  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), v = new THREE.Vector3(), s = new THREE.Vector3(1, 1, 1);
  for (let i = 0; i < spots.length; i++) {
    const [x, z, a] = spots[i];
    q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), a + (Math.random() < 0.5 ? 0 : Math.PI));
    v.set(x, 0.06, z);
    m.compose(v, q, s);
    const r = i % 10;
    buckets[r < 6 ? 0 : r < 8 ? 1 : 2].push(m.clone());
  }

  const glassMat = new THREE.MeshStandardMaterial({ color: 0x39434d, roughness: 0.22, metalness: 0.05 });
  const glass = new THREE.InstancedMesh(cabinGeo, glassMat, spots.length);
  glass.castShadow = true;
  glass.frustumCulled = false;
  let gi = 0;
  for (const [k, list] of buckets.entries()) {
    const mat = new THREE.MeshStandardMaterial({
      color: GROUPS[k].color,
      roughness: GROUPS[k].rough,
      // no environment map in the scene: metalness above ~0.1 just turns the
      // bodies into holes punched in the street
      metalness: 0.08,
    });
    const mesh = new THREE.InstancedMesh(bodyGeo, mat, list.length);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    // InstancedMesh derives its cull sphere from the source geometry, which
    // sits at the origin: leave culling off or the whole fleet disappears when
    // you are not looking at 0,0.
    mesh.frustumCulled = false;
    list.forEach((mm, i) => {
      mesh.setMatrixAt(i, mm);
      glass.setMatrixAt(gi++, mm);
    });
    mesh.instanceMatrix.needsUpdate = true;
    baseGroup.add(mesh);
  }
  glass.instanceMatrix.needsUpdate = true;
  baseGroup.add(glass);
}


// Open on 光谷广场: the roundabout plus the 光谷新世界 / 保利 towers is the one
// silhouette people recognise as this city.
camera.position.set(LANDMARKS.square[0] + 165, 320, LANDMARKS.square[1] + 480);
controls.target.set(LANDMARKS.square[0], 18, LANDMARKS.square[1] - 15);
controls.update();

// ---------------------------------------------------------------- HUD
$('extent').textContent = `${(meta.width_m / 1000).toFixed(2)} × ${(meta.depth_m / 1000).toFixed(2)} km`;
$('count').textContent = city.buildings.length.toLocaleString();
$('sub').textContent = '武汉光谷 · 真实轮廓';
$('mpp').textContent = 'OSM + 卫星';

let flyMode = false, flyT = 0;
const buttons = {
  btnBuild: () => { buildingGroup.visible = !buildingGroup.visible; },
  btnGround: () => { groundGroup.visible = !groundGroup.visible; },
  btnFly: () => {
    if (walkMode) setWalk(false);
    flyMode = !flyMode;
    if (flyMode) { flyT = 0; controls.enabled = false; } else { controls.enabled = true; }
  },
  btnTop: () => {
    if (walkMode) setWalk(false);
    const t = controls.target;
    camera.position.set(t.x, Math.max(700, t.y + 900), t.z + 1);
    controls.update();
  },
  btnWalk: () => { setWalk(!walkMode); },
};
for (const [id, fn] of Object.entries(buttons)) {
  $(id).addEventListener('click', () => {
    fn();
    if (id !== 'btnTop' && id !== 'btnWalk') $(id).classList.toggle('on');
  });
}

// ---------------------------------------------------------------- loop
const clock = new THREE.Clock();
let fpsAcc = 0, fpsN = 0, fpsT = 0;
let qLast = performance.now(), qWarm = 0, qAcc = 0, qN = 0, qCool = 0;
let qMax = 1.75, qTesting = false, qSettled = false;

// ---------------------------------------------------------------- temporal AA
// Rotating changes the sub-pixel phase of every edge, and the strongest
// aliasing here is an albedo step between two buildings — which MSAA cannot
// resolve no matter how many samples it takes, because both sides of the step
// are already correctly covered. Jittering the projection by a fraction of a
// pixel and blending into a reprojected history samples each edge at many
// phases instead, which is what TAA does in a real engine.
const JITTER = (() => {
  const halton = (i, b) => {
    let f = 1, r = 0;
    while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); }
    return r;
  };
  const out = [];
  for (let i = 1; i <= 8; i++) out.push([halton(i, 2) - 0.5, halton(i, 3) - 0.5]);
  return out;
})();

taa = (() => {
  // half-float targets carry the HDR values the composite tone maps; a GPU that
  // cannot render to them would give a black frame, so fall back to 8 bit and
  // let the highlights clip instead
  const RT_TYPE = (() => {
    const gl = renderer.getContext();
    if (gl.getExtension('EXT_color_buffer_float') ||
        gl.getExtension('EXT_color_buffer_half_float')) return THREE.HalfFloatType;
    console.warn('TAA: no float render target, falling back to 8-bit');
    return THREE.UnsignedByteType;
  })();
  const quadScene = new THREE.Scene();  const quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
  quad.frustumCulled = false;
  quadScene.add(quad);

  const VERT = `varying vec2 vUv;
    void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

  const resolveMat = new THREE.ShaderMaterial({
    uniforms: {
      tColor: { value: null }, tDepth: { value: null }, tHistory: { value: null },
      uInvVP: { value: new THREE.Matrix4() }, uPrevVP: { value: new THREE.Matrix4() },
      uTexel: { value: new THREE.Vector2() }, uCurW: { value: 1 },
      uClamp: { value: 0.5 }, uReproject: { value: 1.0 }, uSpatial: { value: 0.3 },
    },
    vertexShader: VERT,
    fragmentShader: `
      uniform sampler2D tColor, tDepth, tHistory;
      uniform mat4 uInvVP, uPrevVP;
      uniform vec2 uTexel;
      uniform float uCurW;
      uniform float uClamp;
      uniform float uReproject;
      uniform float uSpatial;
      varying vec2 vUv;
      void main() {
        vec3 cur = texture2D(tColor, vUv).rgb;
        float d = texture2D(tDepth, vUv).x;
        // rebuild the world point from depth, then find where it was last frame
        vec4 wp = uInvVP * vec4(vUv * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
        wp /= wp.w;
        vec4 pc = uPrevVP * wp;
        vec2 puv = uReproject > 0.5 ? (pc.xy / pc.w * 0.5 + 0.5) : vUv;

        // four taps double as a spatial filter and as the clamp bounds; a tent
        // blur of the current frame cuts per-frame variance at edges, which is
        // what the eye reads as flicker
        vec3 cN = texture2D(tColor, vUv + vec2(0.0, uTexel.y)).rgb;
        vec3 cS = texture2D(tColor, vUv - vec2(0.0, uTexel.y)).rgb;
        vec3 cE = texture2D(tColor, vUv + vec2(uTexel.x, 0.0)).rgb;
        vec3 cW = texture2D(tColor, vUv - vec2(uTexel.x, 0.0)).rgb;
        vec3 mn = min(cur, min(min(cN, cS), min(cE, cW)));
        vec3 mx = max(cur, max(max(cN, cS), max(cE, cW)));
        vec3 curS = mix(cur, (cN + cS + cE + cW) * 0.25, uSpatial);
        if (uCurW >= 1.0 || pc.w <= 0.0 ||
            puv.x < 0.0 || puv.x > 1.0 || puv.y < 0.0 || puv.y > 1.0) {
          gl_FragColor = vec4(curS, 1.0);
          return;
        }
        // a stale sample is clamped to what this pixel could be now, otherwise
        // silhouettes drag a comet tail when the camera cuts
        vec3 hist = texture2D(tHistory, puv).rgb;
        if (uClamp >= 0.0) {
          vec3 pad = (mx - mn) * uClamp + 0.01;
          hist = clamp(hist, mn - pad, mx + pad);
        }
        gl_FragColor = vec4(mix(hist, curS, uCurW), 1.0);
      }`,
    depthTest: false, depthWrite: false,
  });

  const copyMat = new THREE.ShaderMaterial({
    uniforms: { tSrc: { value: null }, uExposure: { value: 1 } },
    vertexShader: VERT,
    fragmentShader: `
      uniform sampler2D tSrc;
      uniform float uExposure;
      varying vec2 vUv;
      // same curve as THREE.ACESFilmicToneMapping, applied once at the end
      vec3 rrtOdtFit(vec3 v) {
        vec3 a = v * (v + 0.0245786) - 0.000090537;
        vec3 b = v * (0.983729 * v + 0.432951) + 0.238081;
        return a / b;
      }
      vec3 aces(vec3 c) {
        const mat3 IN = mat3(0.59719, 0.07600, 0.02840,
                             0.35458, 0.90834, 0.13383,
                             0.04823, 0.01566, 0.83777);
        const mat3 OUT = mat3( 1.60475, -0.10208, -0.00327,
                              -0.53108,  1.10813, -0.07276,
                              -0.07367, -0.00605,  1.07602);
        c *= uExposure / 0.6;
        c = IN * c;
        c = rrtOdtFit(c);
        c = OUT * c;
        return clamp(c, 0.0, 1.0);
      }
      void main() {
        vec3 c = aces(texture2D(tSrc, vUv).rgb);
        gl_FragColor = vec4(mix(c * 12.92,
          pow(max(c, 0.0), vec3(1.0 / 2.4)) * 1.055 - 0.055,
          step(vec3(0.0031308), c)), 1.0);
      }`,
    depthTest: false, depthWrite: false,
  });

  let rtScene = null, cur = 0, frame = 0, fresh = 2, steadyW = 0.015;
  const hist = [null, null];
  const size = new THREE.Vector2();
  const invVP = new THREE.Matrix4(), viewProj = new THREE.Matrix4();
  const prevVP = new THREE.Matrix4(), lastPos = new THREE.Vector3();
  const lastTarget = new THREE.Vector3();
  let hasPrev = false;

  function resize(samples) {
    const s = renderer.getDrawingBufferSize(size);
    const w = Math.max(1, Math.floor(s.x)), h = Math.max(1, Math.floor(s.y));
    if (rtScene && rtScene.width === w && rtScene.height === h && samples === undefined) return;
    if (rtScene) { rtScene.depthTexture.dispose(); rtScene.dispose(); }
    hist.forEach(r => r && r.dispose());
    rtScene = new THREE.WebGLRenderTarget(w, h, {
      type: RT_TYPE, samples: samples === undefined ? 4 : samples,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
      depthTexture: new THREE.DepthTexture(w, h, THREE.UnsignedIntType),
    });
    rtScene.depthTexture.minFilter = THREE.NearestFilter;
    rtScene.depthTexture.magFilter = THREE.NearestFilter;
    for (let i = 0; i < 2; i++) {
      hist[i] = new THREE.WebGLRenderTarget(w, h, {
        type: RT_TYPE,
        minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
        depthBuffer: false,
      });
    }
    cur = 0; fresh = 2; hasPrev = false;
  }

  function render() {
    resize();
    const j = JITTER[frame % JITTER.length];
    // Only a genuine cut (a preset jump) invalidates the history. A fast drag
    // is not one: reprojection is exact for a static scene, so throwing the
    // history away here would switch TAA off exactly while the user rotates,
    // which is when they need it. 50 m used to fire on every wide, quick drag.
    if (hasPrev && (camera.position.distanceToSquared(lastPos) > 250000 ||
                    controls.target.distanceToSquared(lastTarget) > 250000)) fresh = 2;
    // jitter is expressed in drawing-buffer pixels: setViewOffset's offsets use
    // the same units as the width/height passed alongside them
    const db = renderer.getDrawingBufferSize(size);
    camera.setViewOffset(db.x, db.y, j[0], j[1], db.x, db.y);
    camera.updateMatrixWorld();

    invVP.copy(camera.matrixWorld).multiply(camera.projectionMatrixInverse);
    viewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);

    renderer.setRenderTarget(rtScene);
    renderer.render(scene, camera);

    const u = resolveMat.uniforms;
    // A slow orbit wants as much history as it can get — that is what averages
    // the sub-pixel crawl away. A fast drag needs the opposite, or silhouettes
    // smear. Tie the weight to how far the camera travelled this frame.
    const angSpeed = hasPrev
      ? camera.position.distanceTo(lastPos) /
        Math.max(1, camera.position.distanceTo(controls.target))
      : 0;
    const t = Math.min(1, Math.max(0, (angSpeed - 0.004) / 0.026));
    const moveW = t * t * (3 - 2 * t);
    u.tColor.value = rtScene.texture;
    u.tDepth.value = rtScene.depthTexture;
    u.tHistory.value = hist[cur].texture;
    u.uInvVP.value.copy(invVP);
    u.uPrevVP.value.copy(prevVP);
    u.uTexel.value.set(1 / rtScene.width, 1 / rtScene.height);
    u.uCurW.value = (fresh > 0 || !hasPrev) ? 1 : steadyW + 0.085 * moveW;

    quad.material = resolveMat;
    renderer.setRenderTarget(hist[1 - cur]);
    renderer.render(quadScene, quadCam);

    copyMat.uniforms.tSrc.value = hist[1 - cur].texture;
    copyMat.uniforms.uExposure.value = renderer.toneMappingExposure;
    quad.material = copyMat;
    renderer.setRenderTarget(null);
    renderer.render(quadScene, quadCam);

    cur = 1 - cur;
    frame++;
    if (fresh > 0) fresh--;
    prevVP.copy(viewProj);
    lastPos.copy(camera.position);
    lastTarget.copy(controls.target);
    hasPrev = true;
    camera.clearViewOffset();
  }

  return { render, resize,
    dbg: { u: resolveMat.uniforms, jitter: JITTER,
      rt: () => rtScene, hist: () => hist,
      setW: (w) => { steadyW = w; },
      invalidate: () => { fresh = 2; },
      rebuild: (samples) => { if (rtScene) { rtScene.depthTexture.dispose(); rtScene.dispose(); }
        rtScene = null; resize(samples); } } };
})();

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, clock.getDelta());

  if (walkMode) {
    const fwd = (keys.has('KeyW') || keys.has('ArrowUp') ? 1 : 0) - (keys.has('KeyS') || keys.has('ArrowDown') ? 1 : 0);
    const str = (keys.has('KeyD') || keys.has('ArrowRight') ? 1 : 0) - (keys.has('KeyA') || keys.has('ArrowLeft') ? 1 : 0);
    const run = keys.has('ShiftLeft') || keys.has('ShiftRight');
    const sp = (run ? 9.5 : 3.6) * dt;
    const sin = Math.sin(yaw), cos = Math.cos(yaw);
    const dx = (-sin * fwd + cos * str) * sp;
    const dz = (-cos * fwd - sin * str) * sp;
    const px = camera.position.x, pz = camera.position.z;
    if (!blocked(px + dx, pz)) camera.position.x = px + dx;
    if (!blocked(camera.position.x, pz + dz)) camera.position.z = pz + dz;
    camera.position.y = WALK_EYE;
    camera.rotation.set(pitch, yaw, 0, 'YXZ');
    controls.target.set(camera.position.x - sin, WALK_EYE, camera.position.z - cos);
  } else if (flyMode) {
    flyT += dt;
    const c = LANDMARKS.central;
    const r = 1050;
    const a = flyT * 0.07;
    camera.position.set(c[0] + Math.cos(a) * r, 300 + Math.sin(flyT * 0.25) * 120, c[1] + Math.sin(a) * r);
    camera.lookAt(c[0], 70, c[1]);
  } else {
    controls.update();
  }

  // shadow frustum follows the view so 4k texels stay on what you are looking at.
  // Snapped to the texel grid: an unsnapped target makes every shadow edge crawl
  // (and every large lit roof shimmer) while the camera moves.
  followSun(controls.target);

  fpsAcc += dt; fpsN++; fpsT += dt;
  // The HUD rate is measured from the clamped dt so a long stall cannot skew
  // it; the quality controller needs the real interval, from the wall clock.
  {
    const now = performance.now();
    const real = now - qLast;
    qLast = now;
    if (qWarm < 2500) {
      qWarm += real;
    } else if (!Q_LOCKED && !qSettled && document.hasFocus()) {
      // Adapt only while the session starts up, then lock. Every change of the
      // render scale rebuilds the TAA targets and drops the history, which the
      // eye reads as the whole image snapping — on a large flat ground that is
      // far more noticeable than the few frames it buys. One decision, then
      // stay put; ?q= overrides it outright.
      qAcc += real; qN++;
      if (qWarm > 9000) qSettled = true;
      if (qAcc > 1200) {
        const avg = qAcc / qN;
        qAcc = 0; qN = 0;
        if (qCool > 0) {
          qCool -= 1200;
        } else if (qTesting) {
          // Verdict on the step just taken: 18.5 ms is ~54 fps, so a step that
          // breaks vsync is reverted, and that ceiling is remembered instead of
          // being probed again (probing every few seconds would pulse the image).
          if (avg > 18.5) {
            qScale = Math.max(Q_MIN, qScale - 0.25);
            qMax = qScale;
            applyPixelRatio();
          }
          qTesting = false; qCool = 2400;
        } else if (avg > 24 && qScale > Q_MIN) {
          qScale = Math.max(Q_MIN, qScale - 0.25);
          qMax = Math.min(qMax, qScale + 0.25);
          qCool = 2400; applyPixelRatio();
        } else if (avg < 18.5 && qScale < qMax) {
          qScale = Math.min(qMax, qScale + 0.25);
          qTesting = true; qCool = 2400; applyPixelRatio();
        }
      }
    }
  }
  if (fpsT > 0.5) {
    $('fps').textContent = Math.round(fpsN / fpsAcc);
    fpsAcc = 0; fpsN = 0; fpsT = 0;
    $('alt').textContent = Math.round(camera.position.y) + ' m';
    $('q').textContent = (BASE_PR * qScale).toFixed(2) + 'x';
  }

  if (TAA_ON) taa.render(); else renderer.render(scene, camera);
}
animate();

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  applyPixelRatio();
});

$('loading').style.opacity = 0;
setTimeout(() => $('loading').remove(), 600);

window.__dbg = { THREE, scene, camera, renderer, sun, controls, buildingGroup, groundGroup, city, taa,
  setQ: (v) => { qScale = v; applyPixelRatio(); }, getQ: () => qScale };
