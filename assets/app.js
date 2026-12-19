// One view per displayed IK solution. All views share one camera.
// One WebGL canvas covers the grid; each cell is drawn with a scissor viewport.
// A classic script, not a module: the page also has to work when it is opened from a file or served
// in a sandbox with an opaque origin, where local module scripts and fetch() are refused.
// three.js comes by dynamic import from the CDN, which allows any origin; the solver
// (assets/ufca_ik.page.js), the feasibility test (assets/feasible.js) and the data (data/*.js)
// come by <script> tags.
(async () => {
const THREE = await import('three');
const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
const { UfcaIK, Feasible } = window;

const $ = id => document.getElementById(id);
const stage = $('stage'), grid = $('grid'), canvas = $('gl'), info = $('info'), loading = $('loading');
const includeNear = $('includeNearSingular');

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setScissorTest(true);
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(2, -1.5, 3);
scene.add(sun);
const fill = new THREE.DirectionalLight(0xffffff, 0.6);
fill.position.set(-2, 2, 1);
scene.add(fill);

const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 50);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, grid);
controls.enableDamping = true;
controls.dampingFactor = 0.12;

const CELL_BG = new THREE.Color(0xf3f5f7);
let robots = [], cur = null;          // cur: {meta, root, linkObjs, model, lim, size, group, target}
const cache = {};

// The drawing of the robots follows the figures of the paper: the vendor meshes are semi-transparent over a
// skeleton of joint axes (cylinders) and straight links between them; joint j and the link it moves share
// one colour.  The target pose of the flange is a coordinate frame (x red, y green, z blue).
const JNT_RGB = [[0.00, 0.45, 0.70], [0.90, 0.50, 0.05], [0.00, 0.62, 0.45], [0.80, 0.25, 0.20],
  [0.55, 0.35, 0.65], [0.35, 0.70, 0.90], [0.85, 0.70, 0.10]];
const INK = [0.12, 0.16, 0.20];
const MESH_ALPHA = 0.55, MESH_SHADE = 0.82;                   // opacity of the meshes, and how much darker they are drawn
const SK_R_AX = 0.020, SK_L_AX = 0.10, SK_R_LN = 0.008;      // axis radius, axis length, link radius (m) for an arm of size 1
const colorOf = c => new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);
const solid = c => new THREE.MeshStandardMaterial({ color: colorOf(c), roughness: 0.6, metalness: 0 });
// the nearest surface of the meshes only: their depth is drawn first, then their colour where the depth matches
const DEPTH_ONLY = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });

// ------------------------------------------------------------------ data
async function gunzip(buf) {
  const u8 = new Uint8Array(buf);
  if (!(u8[0] === 0x1f && u8[1] === 0x8b)) return buf;            // already decoded by the server
  const ds = new DecompressionStream('gzip');
  return await new Response(new Blob([buf]).stream().pipeThrough(ds)).arrayBuffer();
}

function loadScript(src) {
  return new Promise((ok, fail) => {
    const s = document.createElement('script');
    s.src = src;
    s.onload = ok;
    s.onerror = () => fail(new Error('cannot load ' + src));
    document.head.appendChild(s);
  });
}

async function loadData(key) {
  if (!(window.UFCA_IK_DATA && key in window.UFCA_IK_DATA)) await loadScript(`data/${key}.js`);
  return window.UFCA_IK_DATA[key];
}

async function loadRobot(key) {
  if (cache[key]) return cache[key];
  const { meta, mesh } = await loadData(key);
  const bin = atob(mesh), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const raw = await gunzip(bytes.buffer);
  const root = new THREE.Group();
  const linkObjs = meta.links.map(() => {
    const g = new THREE.Group();
    g.matrixAutoUpdate = false;
    root.add(g);
    return g;
  });
  for (const p of meta.parts) {
    const q = new Uint16Array(raw, p.pos, p.nv * 3);
    const pos = new Float32Array(p.nv * 3);
    for (let i = 0; i < p.nv; i++)
      for (let k = 0; k < 3; k++) pos[3 * i + k] = p.lo[k] + q[3 * i + k] / 65535 * p.scale[k];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const nrm = new Int8Array(raw, p.nrm, p.nv * 3);
    if (nrm.some(v => v !== 0)) geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3, true));
    geo.setIndex(new THREE.BufferAttribute(
      p.idx32 ? new Uint32Array(raw, p.idx, p.ni) : new Uint16Array(raw, p.idx, p.ni), 1));
    if (!geo.getAttribute('normal')) geo.computeVertexNormals();
    const col = new THREE.Color().setRGB(p.rgb[0], p.rgb[1], p.rgb[2], THREE.SRGBColorSpace).multiplyScalar(MESH_SHADE);
    const mat = new THREE.MeshStandardMaterial({
      color: col, roughness: 0.55, metalness: 0.1,
      transparent: true, opacity: MESH_ALPHA * p.alpha, depthWrite: false, side: THREE.DoubleSide,
    });
    const depth = new THREE.Mesh(geo, DEPTH_ONLY), shell = new THREE.Mesh(geo, mat);
    depth.renderOrder = 1;                                              // after the skeleton, before the colour
    shell.renderOrder = 2;
    shell.userData.shell = true;
    linkObjs[p.link].add(depth, shell);
  }
  meta.tf0 = meta.links.map(L => new THREE.Matrix4().set(...L.tf0.flat()));
  meta.axis = meta.links.map(L => new THREE.Vector3(...L.axis).normalize());
  // size of the arm: the diagonal of the box around its meshes in the rest configuration, relative to 1.3 m
  // (the skeleton and the target frame are drawn in proportion to it)
  setPose({ meta, linkObjs }, meta.rest);
  root.updateMatrixWorld(true);
  const box = new THREE.Box3();
  root.traverse(o => {
    if (!o.userData.shell) return;
    o.geometry.computeBoundingBox();
    box.union(o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld));
  });
  const size = Math.min(Math.max(box.getSize(new THREE.Vector3()).length() / 1.3, 0.3), 1.1);
  addSkeleton(meta, linkObjs, size);
  const lim = Object.fromEntries(meta.links.filter(L => L.q >= 0).map(L => [L.q, L.lim]));
  return (cache[key] = { meta, root, linkObjs, model: Feasible.prepare(meta), lim, size });
}

// ------------------------------------------------------------------ skeleton and target frame
function bar(a, b, radius, rgb) {
  // a cylinder from the point a to the point b
  const d = new THREE.Vector3().subVectors(b, a), len = d.length();
  const m = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, len, 24), solid(rgb));
  m.position.copy(a).addScaledVector(d, 0.5);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
  return m;
}

function addSkeleton(meta, linkObjs, s) {
  // Joint axes and links at the zero configuration, attached to the links they move with.  As in the figures
  // of the paper: along each axis to the common normal with the next axis; each link is one straight bar
  // between the points found on the two axes it connects.  s: size of the arm.
  const n = meta.links.length - 1;                                      // links 1..n, joint j moves link j
  const W = [];
  meta.links.forEach((L, i) => { W[i] = L.parent < 0 ? new THREE.Matrix4() : W[L.parent].clone().multiply(meta.tf0[i]); });
  const o = W.map(M => new THREE.Vector3().setFromMatrixPosition(M));
  const z = W.map((M, i) => meta.axis[i].clone().transformDirection(M));
  const base = o[0], tip = o[n], starts = [null];
  let reach = 0;                                                        // length of the chain from the base to the tip
  for (let j = 1; j <= n; j++) reach += o[j].distanceTo(o[j - 1]);
  let cur = o[1].clone().addScaledVector(z[1], base.clone().sub(o[1]).dot(z[1]));   // foot of the base on axis 1
  for (let j = 1; j <= n; j++) {
    starts[j] = cur;
    if (j < n) {
      const nrm = new THREE.Vector3().crossVectors(z[j], z[j + 1]);
      let p1 = cur;                                                     // parallel axes: the normal through this point
      if (nrm.length() > 1e-9) {
        const foot = o[j].clone().addScaledVector(z[j], new THREE.Vector3().subVectors(o[j + 1], o[j]).cross(z[j + 1]).dot(nrm) / nrm.dot(nrm));
        // Axes that are parallel in the design are often not exactly parallel in the data (rounded angles of a
        // URDF file, calibrated parameters).  Their common normal then lies far outside the arm, and the link
        // would be drawn as a line that leaves the picture.  Such a pair is treated as parallel.
        if (foot.distanceTo(o[j]) <= reach) p1 = foot;
      }
      cur = o[j + 1].clone().addScaledVector(z[j + 1], p1.clone().sub(o[j + 1]).dot(z[j + 1]));
    }
  }
  const put = (obj, link) => { obj.applyMatrix4(W[link].clone().invert()); linkObjs[link].add(obj); };
  const half = SK_L_AX * s / 2;
  for (let j = 1; j <= n; j++) {
    const c = JNT_RGB[(j - 1) % JNT_RGB.length];
    put(bar(starts[j].clone().addScaledVector(z[j], -half), starts[j].clone().addScaledVector(z[j], half), SK_R_AX * s, c), j);
    const end = j < n ? starts[j + 1] : tip;
    if (end.distanceTo(starts[j]) > 1e-6) put(bar(starts[j], end, SK_R_LN * s, c), j);
  }
  if (starts[1].distanceTo(base) > 1e-6) put(bar(base, starts[1], SK_R_LN * s, INK), 0);
  put(bar(base.clone().add(new THREE.Vector3(0, 0, -0.6 * SK_L_AX * s)), base, 1.6 * SK_R_AX * s, INK), 0);   // pedestal
  const ball = new THREE.Mesh(new THREE.SphereGeometry(1.6 * SK_R_LN * s, 20, 14), solid(INK));               // tool point
  ball.position.copy(tip);
  put(ball, n);
}

const frame = new THREE.Group(), frameAxes = new THREE.Group();           // the target pose; axes of unit length
frame.matrixAutoUpdate = false;
frame.visible = false;
frame.add(frameAxes);
[[0.85, 0.12, 0.12], [0.10, 0.60, 0.15], [0.12, 0.25, 0.90]].forEach((c, k) => {
  const dir = new THREE.Vector3(k === 0 ? 1 : 0, k === 1 ? 1 : 0, k === 2 ? 1 : 0), turn = new THREE.Quaternion()
    .setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.74, 20), solid(c));
  const head = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.26, 20), solid(c));
  shaft.position.copy(dir).multiplyScalar(0.37);
  head.position.copy(dir).multiplyScalar(0.87);
  shaft.quaternion.copy(turn);
  head.quaternion.copy(turn);
  frameAxes.add(shaft, head);
});
scene.add(frame);

// ------------------------------------------------------------------ kinematics
const _R = new THREE.Matrix4();
function setPose(r, q) {
  const { meta, linkObjs } = r;
  meta.links.forEach((L, i) => {
    const m = linkObjs[i].matrix;
    if (L.parent < 0) { m.identity(); }
    else {
      m.copy(linkObjs[L.parent].matrix).multiply(meta.tf0[i]);
      m.multiply(_R.makeRotationAxis(meta.axis[i], q[L.q]));
    }
    linkObjs[i].matrixWorldNeedsUpdate = true;
  });
}

function fitCamera(r, sols) {
  // corners of every mesh box in every solution, then the distance at which all of them fit
  const pts = [], box = new THREE.Box3(), b = new THREE.Box3();
  for (const q of sols) {
    setPose(r, q);
    r.root.updateMatrixWorld(true);
    r.root.traverse(o => {
      if (!o.userData.shell) return;
      if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
      b.copy(o.geometry.boundingBox);
      for (let k = 0; k < 8; k++)
        pts.push(new THREE.Vector3(k & 1 ? b.max.x : b.min.x, k & 2 ? b.max.y : b.min.y,
          k & 4 ? b.max.z : b.min.z).applyMatrix4(o.matrixWorld));
    });
  }
  box.setFromPoints(pts);
  const c = box.getCenter(new THREE.Vector3());
  const back = new THREE.Vector3(1.0, -1.25, 0.6).normalize();            // from target to camera
  const right = new THREE.Vector3().crossVectors(camera.up, back).normalize();
  const up = new THREE.Vector3().crossVectors(back, right);
  const t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.84;   // margin
  let d = 0;
  for (const p of pts) {
    const v = p.clone().sub(c);
    const f = v.dot(back);                                               // towards the camera
    d = Math.max(d, f + Math.abs(v.dot(up)) / t, f + Math.abs(v.dot(right)) / t);
  }
  controls.target.copy(c);
  camera.position.copy(c).add(back.multiplyScalar(d));
  camera.near = d / 50; camera.far = d * 10;
  camera.updateProjectionMatrix();
  controls.update();
}

// ------------------------------------------------------------------ UI
function chips(el, items, onPick, active) {
  el.innerHTML = '';
  items.forEach((it, i) => {
    const b = document.createElement('button');
    b.className = 'chip' + (i === active ? ' on' : '');
    b.textContent = it.label;
    b.disabled = !!it.disabled;
    if (it.title) b.title = it.title;
    b.onclick = () => {
      [...el.children].forEach(c => c.classList.remove('on'));
      b.classList.add('on');
      onPick(i);
    };
    el.appendChild(b);
  });
}

const fmtRes = x => x.toExponential(0).replace('e-', '×10⁻').replace(/\d+$/, m =>
  [...m].map(d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]).join(''));

function histText(h) {
  const tot = Object.values(h).reduce((a, b) => a + b, 0);
  return Object.entries(h).map(([k, v]) => `${k}: ${(100 * v / tot).toFixed(v / tot < 0.01 ? 1 : 0)}%`).join(', ');
}

function columns(n) {
  return window.innerWidth <= 820 ? 'repeat(2, 1fr)' : `repeat(${n <= 2 ? 2 : n <= 9 && n % 3 === 0 ? 3 : 4}, 1fr)`;
}

// ------------------------------------------------------------------ live solving (ufca_ik.js)
function solverFor(meta, g) {
  // the solver of the same joint chain as the meshes, prepared in the browser (the sets of retained
  // joints are tested here, once per robot)
  const path = [];
  for (let k = meta.links.length - 1; k > 0; k = meta.links[k].parent) path.push(k);
  const elems = [];
  for (const k of path.reverse()) {
    const L = meta.links[k];
    elems.push({ type: 'fixed', tf: L.tf0 }, { type: 'rev', axis: L.axis, name: L.q });
  }
  const t0 = performance.now();
  const ik = UfcaIK.fromElements(elems, g.held === undefined ? null : { [g.held]: g.held_angle });
  const base = new Array(meta.n_q).fill(0);
  if (g.held !== undefined) base[g.held] = g.held_angle;
  return { ik, base, buildMs: performance.now() - t0 };
}

function fullQ(s) {
  // all joint angles of the robot from a solution of the six free joints
  const { ik, base } = cur.solver, v = base.slice();
  ik.jointNames.forEach((j, i) => { v[j] = s[i]; });
  return v;
}

function timeQuery(ik, T, options) {
  // microseconds per query.  The clock of a browser is too coarse for one query, so the query is repeated
  // for about 20 ms (the first runs also let the browser optimize the code) and the mean is taken.
  const Tm = Float64Array.from(T.flat()), Q = new Float64Array(192);
  for (let i = 0; i < 20; i++) ik.solve(Tm, Q, options);
  let reps = 0;
  const t0 = performance.now();
  do { for (let i = 0; i < 20; i++) ik.solve(Tm, Q, options); reps += 20; } while (performance.now() - t0 < 20);
  return (performance.now() - t0) / reps * 1000;
}

function solveAndShow(T, hist) {
  const { ik } = cur.solver;
  const stat = {}, options = { includeNearSingular: includeNear.checked };
  const S = ik.ik(T, stat, options);
  const us = timeQuery(ik, T, options);
  const hidden = stat.filteredNearSingular;
  const rows = S.map((s, i) => {
    const q = fullQ(s), f = Feasible.check(cur.model, q);
    return { q, near: stat.nearSingularMask[i], bad: [f.limit && 'Joint limit', f.collision && 'Self-collision'].filter(Boolean) };
  });
  rows.sort((a, b) => (a.bad.length > 0) - (b.bad.length > 0));
  const sols = rows.map(r => r.q), n = sols.length, ok = rows.filter(r => !r.bad.length).length;
  cur.target = { T, hist, sols };
  grid.innerHTML = '';
  rows.forEach((r, i) => {
    const d = document.createElement('div');
    d.className = 'cell' + (r.bad.length ? ' infeasible' : '');
    d.innerHTML = `<span>Solution ${i + 1}${r.near ? ' · Near&nbsp;singular' : ''}</span>` + (r.bad.length ? `<em>${r.bad.join(', ').replace(', S', ', s')}</em>` : '');
    grid.appendChild(d);
  });
  grid.style.gridTemplateColumns = columns(n);
  if (!n && hidden) {
    grid.innerHTML = '<div class="selfmotion">All solutions are near singular. Select <b>Include near-singular solutions</b> to view them.</div>';
  }
  const total = Object.values(hist).reduce((a, b) => a + b, 0);
  info.innerHTML = `<b>${n} solution${n === 1 ? '' : 's'} shown, ${ok} feasible</b>. ` +
    (hidden ? `${hidden} near-singular solution${hidden === 1 ? '' : 's'} hidden. ` : '') +
    `Solved in your browser in <b>${us < 1000 ? us.toFixed(0) + ' µs' : (us / 1000).toFixed(1) + ' ms'}</b>. ` +
    (n ? `Largest pose residual ${fmtRes(Math.max(...ik.residual(S, T)))}. ` : '') +
    (stat.regular ? '' : 'The solver reports this target as degenerate (a multiple solution or a continuum of solutions). ') +
    `<span class="muted">Solution counts before filtering (${total} random targets) · ${histText(hist)}.</span>`;
  frame.matrix.set(...T.flat());
  frameAxes.scale.setScalar(0.13 * cur.size);
  frame.visible = true;
  if (n) fitCamera(cur, sols);
  draw();
}

includeNear.addEventListener('change', () => {
  if (cur?.target) solveAndShow(cur.target.T, cur.target.hist);
});

function randomTarget() {
  // forward kinematics of a random feasible joint vector: uniform within the joint limits, drawn again while
  // the robot collides with itself
  const { ik } = cur.solver;
  let q = null;
  for (let t = 0; t < 500; t++) {
    q = ik.jointNames.map(j => {
      const [lo, up] = cur.lim[j], a = lo + Math.random() * Math.min(up - lo, 2 * Math.PI);
      return a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));
    });
    if (!Feasible.collidingPair(cur.model, fullQ(q))) break;
  }
  return ik.fk(q);
}

function showGroup(g) {
  cur.group = g;
  cur.solver = cur.solvers.get(g) ?? cur.solvers.set(g, solverFor(cur.meta, g)).get(g);
  includeNear.disabled = !cur.solver.ik.triples.length;
  if (includeNear.disabled) {
    grid.innerHTML = `<div class="selfmotion">With ${g.name.replace(' held', '')} held, the shoulder and the wrist are two fixed points,
      and the arm can rotate about the line through them. Every target then has a continuum of solutions.
      No set of retained joints passes the rank test, and the solver reports the targets as degenerate.</div>`;
    $('targets').innerHTML = '';
    info.innerHTML = '<b>Continuum of solutions</b>, reported in your browser.';
    cur.target = null;
    frame.visible = false;
    draw();
    return;
  }
  const labels = { down: 'Tool pointing down', most: 'Most solutions' };
  const hist = g.targets[0].hist;
  chips($('targets'), [...g.targets.map(t => ({ label: labels[t.tag] })), { label: 'New random target ↻' }],
    i => solveAndShow(i < g.targets.length ? g.targets[i].T : randomTarget(), hist), 0);
  solveAndShow(g.targets[0].T, hist);
}

async function pickRobot(i) {
  loading.style.display = 'flex';
  const r = await loadRobot(robots[i].key);
  loading.style.display = 'none';
  if (cur) scene.remove(cur.root);
  cur = r;
  cur.solvers ??= new Map();
  scene.add(r.root);
  const gs = r.meta.groups;
  $('legend').innerHTML = 'Colours of the joint axes and of the links they move: ' + Array.from({ length: r.meta.n_q }, (_, j) => {
    const c = JNT_RGB[j % JNT_RGB.length].map(v => Math.round(255 * v));
    return `<span class="key"><i style="background: rgb(${c.join(', ')})"></i>joint ${j + 1}</span>`;
  }).join('');
  $('heldRow').style.display = r.meta.axes === 7 ? '' : 'none';
  if (r.meta.axes === 7) {
    chips($('groups'), gs.map(g => ({
      label: g.name.replace(' held', '') + (g.self_motion ? ' (∞)' : ''),
      title: g.self_motion ? 'continuum of solutions for every target' : `held at ${(g.held_angle * 180 / Math.PI).toFixed(1)}°`,
    })), k => showGroup(gs[k]), 0);
  }
  showGroup(gs[0]);
}

// ------------------------------------------------------------------ render
function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) ||
      canvas.height !== Math.floor(h * renderer.getPixelRatio()))
    renderer.setSize(w, h, false);
}

function draw() {
  resize();
  renderer.setScissor(0, 0, stage.clientWidth, stage.clientHeight);
  renderer.setClearColor(0xffffff, 0);
  renderer.clear();
  if (!cur || !cur.target) return;
  const H = stage.clientHeight, base = stage.getBoundingClientRect();
  const cells = grid.querySelectorAll('.cell');
  cells.forEach((cell, i) => {
    const r = cell.getBoundingClientRect();
    const x = r.left - base.left, y = H - (r.bottom - base.top);
    renderer.setViewport(x, y, r.width, r.height);
    renderer.setScissor(x, y, r.width, r.height);
    renderer.setClearColor(CELL_BG, 1);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
    setPose(cur, cur.target.sols[i]);
    cur.root.updateMatrixWorld(true);
    renderer.render(scene, camera);
  });
}

controls.addEventListener('change', draw);
window.addEventListener('resize', () => {
  if (cur && cur.target) grid.style.gridTemplateColumns = columns(cur.target.sols.length);
  draw();
});
(function tick() { requestAnimationFrame(tick); controls.update(); })();

robots = await loadData('robots');
const d6 = robots.filter(r => r.axes === 6), d7 = robots.filter(r => r.axes === 7);
robots = [...d6, ...d7];
chips($('robots'), robots.map(r => ({ label: r.label })), pickRobot, 0);
pickRobot(0);
})();
