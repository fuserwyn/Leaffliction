/* 3D scene of the tour (three.js). The network is drawn from the real
   activations of the current image: every plane is a feature map. */
(() => {
  const C = { green: 0x8fe388, amber: 0xf5b54a, blue: 0x7fb4ff, dim: 0x2e4c38, ink: 0xeef3ea, bg: 0x0a120d };
  const canvas = document.getElementById('scene');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(C.bg);
  scene.fog = new THREE.Fog(C.bg, 30, 70);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  const sun = new THREE.DirectionalLight(0xffffff, 0.9);
  sun.position.set(-6, 12, 10);
  scene.add(sun);

  const loader = new THREE.TextureLoader();
  const tex = (url) => { const t = loader.load(url); t.colorSpace = THREE.SRGBColorSpace; t.magFilter = THREE.NearestFilter; return t; };
  const smooth = (url) => { const t = loader.load(url); t.colorSpace = THREE.SRGBColorSpace; return t; };

  function label(text, color = '#eef3ea', h = 0.42) {
    const c = document.createElement('canvas');
    const ctx = c.getContext('2d');
    ctx.font = '600 44px -apple-system, Segoe UI, sans-serif';
    c.width = Math.ceil(ctx.measureText(text).width) + 24;
    c.height = 64;
    ctx.font = '600 44px -apple-system, Segoe UI, sans-serif';
    ctx.fillStyle = color;
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 12, 34);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, transparent: true, depthWrite: false }));
    s.scale.set((h * c.width) / c.height, h, 1);
    return s;
  }
  function plane(map, size, frame = C.dim) {
    const g = new THREE.Group();
    const m = new THREE.Mesh(new THREE.PlaneGeometry(size, size),
      new THREE.MeshBasicMaterial({ map, side: THREE.DoubleSide, transparent: true }));
    g.add(m);
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(size, size)),
      new THREE.LineBasicMaterial({ color: frame }));
    g.add(e);
    g.userData = { mesh: m, edge: e, size };
    return g;
  }
  function box(w, h, d, color, opacity = 1) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d),
      new THREE.MeshStandardMaterial({ color, roughness: 0.5, metalness: 0.1, transparent: opacity < 1, opacity }));
    return m;
  }
  function outline(w, h, color) {
    return new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(w, h)),
      new THREE.LineBasicMaterial({ color, linewidth: 2 }));
  }
  const healthy = (name) => /healthy/i.test(name);

  const groups = {};
  const S = { key: null, data: null, net: null, goal: null, cur: null, yaw: 0, pitch: 0, zoom: 1,
    particles: null, flow: 0, t: 0, spin: null, curves: null };

  /* ---------- network ---------- */

  const LAYOUT = [
    { x: 0, s: 4.2, name: 'вход 128×128×3' },
    { x: 5.0, s: 4.2, name: 'conv 128×128×32' },
    { x: 9.4, s: 3.2, name: 'блок 1 · 64×64×32' },
    { x: 12.8, s: 2.4, name: 'блок 2 · 32×32×64' },
    { x: 15.4, s: 1.7, name: 'блок 3 · 16×16×128' },
    { x: 17.5, s: 1.2, name: 'блок 4 · 8×8×256' },
  ];
  const GAP_X = 19.9, OUT_X = 22.4;

  function buildNet(d) {
    const g = new THREE.Group();
    const L = [];
    const sets = [[d.preprocess.input], d.arch.conv1, ...d.arch.maps];
    LAYOUT.forEach((lay, i) => {
      const stack = new THREE.Group();
      sets[i].forEach((url, k) => {
        const p = plane(i === 0 ? smooth(url) : tex(url), lay.s, k === 0 ? C.green : C.dim);
        p.position.set(lay.x + k * 0.16, 0, -k * 0.22);
        p.userData.mesh.material.opacity = k === 0 ? 1 : 0.75;
        stack.add(p);
      });
      const lb = label(lay.name, '#a9bfae', 0.32);
      lb.position.set(lay.x + 0.3, -lay.s / 2 - 0.45, 0);
      stack.add(lb);
      g.add(stack);
      L.push(stack);
    });
    // GAP: 256 values as a 16x16 grid of columns
    const gap = new THREE.Group();
    const vals = d.head.g, gmax = Math.max(...vals);
    const cubes = [];
    vals.forEach((val, j) => {
      const r = Math.floor(j / 16), c = j % 16;
      const h = 0.05 + (1.4 * val) / gmax;
      const cube = box(0.085, 0.085, h, val / gmax > 0.5 ? C.amber : C.green, 0.95);
      cube.position.set(GAP_X - 0.75 + c * 0.1, 0.75 - r * 0.1, h / 2 - 0.3);
      gap.add(cube);
      cubes.push(cube);
    });
    const gl = label('GAP · 256', '#a9bfae', 0.32);
    gl.position.set(GAP_X, -1.3, 0);
    gap.add(gl);
    g.add(gap);
    // outputs
    const out = new THREE.Group();
    const bars = [];
    d.overview.classes.forEach((name, i) => {
      const y = 1.4 - i * 0.4;
      const bar = box(1, 0.28, 0.28, healthy(name) ? C.green : C.amber);
      bar.geometry.translate(0.5, 0, 0);
      bar.position.set(OUT_X, y, 0);
      out.add(bar);
      const lb = label(name, i === d.head.pred ? '#f5b54a' : '#a9bfae', 0.26);
      lb.position.set(OUT_X + 3.6, y, 0);
      out.add(lb);
      bars.push(bar);
    });
    const ol = label('8 классов', '#a9bfae', 0.32);
    ol.position.set(OUT_X + 1.6, -2.0, 0);
    out.add(ol);
    g.add(out);
    // highlight boxes (conv window, pooled pixel...)
    const hl = new THREE.Group();
    const winA = outline(1, 1, C.amber), winB = outline(1, 1, C.amber);
    const link = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: C.amber }));
    hl.add(winA, winB, link);
    hl.visible = false;
    g.add(hl);
    scene.add(g);
    return { g, L, gap, cubes, out, bars, hl, winA, winB, link };
  }

  // world position of pixel (r, c) on the front plane of layer i (map size n)
  function px(i, r, c, n) {
    const lay = LAYOUT[i];
    return new THREE.Vector3(lay.x - lay.s / 2 + ((c + 0.5) / n) * lay.s, lay.s / 2 - ((r + 0.5) / n) * lay.s, 0.02);
  }
  function highlight(i1, r1, c1, n1, k1, i2, r2, c2, n2, k2) {
    const N = S.net;
    const a = px(i1, r1, c1, n1), b = px(i2, r2, c2, n2);
    N.winA.position.copy(a);
    N.winA.scale.set((k1 * LAYOUT[i1].s) / n1, (k1 * LAYOUT[i1].s) / n1, 1);
    N.winB.position.copy(b);
    N.winB.scale.set((k2 * LAYOUT[i2].s) / n2, (k2 * LAYOUT[i2].s) / n2, 1);
    N.link.geometry.setFromPoints([a, b]);
    N.hl.visible = true;
  }

  function setBars(values, maxLen = 2.8) {
    const m = Math.max(...values.map((x) => Math.max(0, x)), 1e-6);
    S.net.bars.forEach((b, i) => { b.userData.goal = 0.05 + (maxLen * Math.max(0, values[i])) / m; });
  }

  /* ---------- data / split / balance bars ---------- */

  function buildBars(d) {
    const g = new THREE.Group();
    const rows = d.dataset.rows, items = [];
    rows.forEach((r, i) => {
      const x = 6 + i * 1.75;
      const a = box(1, 1, 1, healthy(r.name) ? C.green : C.amber);
      a.geometry.translate(0, 0.5, 0);
      const b = box(1, 1, 1, C.blue, 0.85);
      b.geometry.translate(0, 0.5, 0);
      a.position.set(x, -2.5, 0);
      b.position.set(x, -2.5, 0);
      const name = label(r.name.replace('_', ' '), r.name === d.example.cls ? '#f5b54a' : '#a9bfae', 0.26);
      name.position.set(x, -2.95, 0.8);
      const num = label(String(r.n), '#eef3ea', 0.3);
      g.add(a, b, name, num);
      items.push({ r, a, b, num, x });
    });
    const target = new THREE.Mesh(new THREE.PlaneGeometry(15, 2.2),
      new THREE.MeshBasicMaterial({ color: C.green, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }));
    target.rotation.x = -Math.PI / 2;
    target.position.set(12.1, 0, 0);
    target.visible = false;
    g.add(target);
    g.visible = false;
    scene.add(g);
    return { g, items, target };
  }

  function barsMode(mode, d) {
    const B = groups.bars, H = 5 / 1640;
    B.target.visible = mode === 'balance';
    B.items.forEach(({ r, a, b, num, x }) => {
      let ha, hb, text;
      if (mode === 'data') { ha = r.n; hb = 0; text = r.n; a.material.color.set(healthy(r.name) ? C.green : C.amber); }
      else if (mode === 'split') { ha = r.train; hb = r.val; text = `${r.train} + ${r.val}`; a.material.color.set(C.green); b.material.color.set(C.blue); }
      else { ha = r.train; hb = r.final - r.train; text = `${r.train} → ${r.final}`; a.material.color.set(0x4e8a4a); b.material.color.set(C.green); }
      a.userData.goal = Math.max(0.001, ha * H);
      b.userData.goal = Math.max(0.001, hb * H);
      b.userData.base = ha * H;
      const lb = label(String(text), '#eef3ea', 0.28);
      num.material.map = lb.material.map;
      num.scale.copy(lb.scale);
      num.userData.y = -2.5 + (ha + hb) * H + 0.35;
      num.position.x = x;
    });
    B.target.position.y = -2.5 + d.dataset.target * H;
  }

  /* ---------- augmentation ring ---------- */

  function buildAug(d) {
    const g = new THREE.Group();
    const center = plane(smooth(d.example.image), 3.2, C.green);
    center.position.set(12.5, 0.3, 0);
    g.add(center);
    const ring = new THREE.Group();
    ring.position.set(12.5, 0.3, 0);
    const items = d.augment.items.map((a, i) => {
      const p = plane(smooth(a.image), 2.1, C.dim);
      const ang = (i / 6) * Math.PI * 2;
      p.position.set(Math.cos(ang) * 4.6, Math.sin(ang) * 0.6, Math.sin(ang) * 4.6);
      const lb = label(a.name, '#a9bfae', 0.3);
      lb.position.set(0, -1.35, 0);
      p.add(lb);
      ring.add(p);
      return p;
    });
    g.add(ring);
    g.visible = false;
    scene.add(g);
    return { g, ring, items, on: -1 };
  }

  /* ---------- transformation stack ---------- */

  function buildTransform(d) {
    const g = new THREE.Group();
    const im = d.transform.images;
    const order = [['original', 'оригинал'], ['mask', 'маска'], ['Masked', 'лист без фона'], ['ROI', 'ROI'], ['Analyze', 'анализ формы'], ['Landmarks', 'ориентиры']];
    const items = order.map(([k, name], i) => {
      const p = plane(smooth(im[k]), 3.4, C.dim);
      p.rotation.x = -Math.PI / 2;
      p.position.set(12.5, -2.6 + i * 1.05, 0);
      const lb = label(name, '#a9bfae', 0.34);
      lb.position.set(15.4, -2.6 + i * 1.05, 0);
      g.add(p, lb);
      p.userData.y = p.position.y;
      return p;
    });
    g.visible = false;
    scene.add(g);
    return { g, items, on: -1 };
  }

  /* ---------- training curves above the network ---------- */

  function buildCurves(d) {
    const g = new THREE.Group();
    const H = d.history, n = H.loss.length;
    const X = (i) => 1 + (i * 20) / (n - 1);
    const lmax = Math.max(...H.loss);
    const loss = H.loss.map((l, i) => new THREE.Vector3(X(i), 3.4 + 2.2 * (l / lmax), -1.5));
    const acc = H.train_acc.map((a, i) => new THREE.Vector3(X(i), 3.4 + 2.2 * ((a - 0.75) / 0.25), -1.5));
    const tube = (pts, color) => new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 80, 0.05, 8),
      new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.4 }));
    g.add(tube(loss, C.amber), tube(acc, C.green));
    const base = new THREE.Mesh(new THREE.PlaneGeometry(21, 2.6),
      new THREE.MeshBasicMaterial({ color: C.dim, transparent: true, opacity: 0.25, side: THREE.DoubleSide }));
    base.position.set(11, 4.5, -1.55);
    g.add(base);
    const l1 = label(`loss ${H.loss[0]} → ${H.loss[n - 1]}`, '#f5b54a', 0.34);
    l1.position.set(5, 6.0, -1.5);
    const l2 = label(`train acc ${(100 * H.train_acc[0]).toFixed(1)}% → ${(100 * H.train_acc[n - 1]).toFixed(2)}%`, '#8fe388', 0.34);
    l2.position.set(16.5, 6.0, -1.5);
    g.add(l1, l2);
    g.visible = false;
    scene.add(g);
    return g;
  }

  /* ---------- particles (forward / backward flow) ---------- */

  function buildParticles() {
    const g = new THREE.Group();
    const items = [];
    for (let i = 0; i < 70; i++) {
      const m = new THREE.Mesh(new THREE.SphereGeometry(0.06, 8, 8), new THREE.MeshBasicMaterial({ color: C.green }));
      m.userData = { t: Math.random(), ph: Math.random() * 6.28, z: (Math.random() - 0.5) * 1.2, a: 0.4 + Math.random() * 1.2 };
      g.add(m);
      items.push(m);
    }
    g.visible = false;
    scene.add(g);
    return { g, items };
  }

  /* ---------- camera ---------- */

  const V = (x, y, z) => new THREE.Vector3(x, y, z);
  const SHOTS = {
    overview: [V(1, 8, 28), V(12, 0, 0)],
    data: [V(8, 4, 14), V(12.1, 0, 0)],
    split: [V(8, 4, 14), V(12.1, 0, 0)],
    balance: [V(8, 4.5, 14), V(12.1, 0, 0)],
    augment: [V(12.5, 3.5, 13), V(12.5, 0, 0)],
    transform: [V(6.5, 6.5, 9), V(12.5, 0, 0)],
    input: [V(-4.5, 2.2, 10), V(1, 0, 0)],
    conv: [V(-2.5, 3, 12.5), V(3.4, 0, 0)],
    pool: [V(2.5, 3, 12.5), V(8, 0, 0)],
    head: [V(15.5, 2.5, 8.5), V(20.3, 0, 0)],
    softmax: [V(19.5, 1.5, 7.5), V(23.6, 0.2, 0)],
    train: [V(1, 9, 28), V(11.5, 1.8, 0)],
    predict: [V(1, 8, 28), V(12, 0, 0)],
  };

  function resize() {
    const w = window.innerWidth, h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // the left panels cover the left part: shift the picture to the right
    const covered = document.body.classList.contains('nocode') ? 560 : 1010;
    const shift = Math.max(0, Math.min(covered, w - 400) / 2);
    camera.setViewOffset(w, h, -shift, 0, w, h);
    camera.updateProjectionMatrix();
  }

  /* ---------- public API ---------- */

  function show(key, d) {
    S.key = key;
    S.yaw = 0; S.pitch = 0; S.zoom = 1;
    const net = !['data', 'split', 'balance', 'augment', 'transform'].includes(key);
    S.net.g.visible = net;
    S.net.hl.visible = false;
    groups.bars.g.visible = ['data', 'split', 'balance'].includes(key);
    groups.aug.g.visible = key === 'augment';
    groups.tr.g.visible = key === 'transform';
    S.curves.visible = key === 'train';
    S.particles.g.visible = key === 'train' || key === 'predict' || key === 'overview';
    S.flow = key === 'train' ? -1 : 1;
    S.particles.items.forEach((p) => p.material.color.set(key === 'train' ? C.amber : C.green));
    groups.aug.on = -1;
    groups.tr.on = -1;
    if (groups.bars.g.visible) barsMode(key, d);
    if (key === 'conv') highlight(0, d.conv.r, d.conv.c, 128, 3, 1, d.conv.r, d.conv.c, 128, 1);
    if (key === 'pool') highlight(1, 2 * d.pool.r, 2 * d.pool.c, 128, 2, 2, d.pool.r, d.pool.c, 64, 1);
    if (key === 'input') highlight(0, d.preprocess.r, d.preprocess.c, 128, 2, 0, d.preprocess.r, d.preprocess.c, 128, 2);
    if (key === 'softmax') setBars(d.head.logits); else setBars(d.softmax.p);
    S.net.cubes.forEach((c, j) => c.material.emissive && c.material.emissive.set(key === 'head' && j === d.head.j ? C.amber : 0x000000));
    S.goal = SHOTS[key] || SHOTS.overview;
  }

  function step(key, f, k) {
    const d = S.data;
    if (key === 'augment' && f.s3d !== undefined) groups.aug.on = f.s3d;
    if (key === 'transform' && f.s3d !== undefined) groups.tr.on = f.s3d;
    if (key === 'softmax' && f.s3d === 1) setBars(d.softmax.p);
    if (key === 'head' && f.s3d === 2) setBars(d.head.logits);
  }

  async function load(d) {
    S.data = d;
    S.net = buildNet(d);
    groups.bars = buildBars(d);
    groups.aug = buildAug(d);
    groups.tr = buildTransform(d);
    S.curves = buildCurves(d);
    S.particles = buildParticles();
    S.cur = [SHOTS.overview[0].clone(), SHOTS.overview[1].clone()];
    S.goal = SHOTS.overview;
    resize();
    window.addEventListener('resize', resize);
    let drag = null;
    canvas.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; });
    window.addEventListener('pointerup', () => { drag = null; });
    window.addEventListener('pointermove', (e) => {
      if (!drag) return;
      S.yaw -= (e.clientX - drag[0]) * 0.005;
      S.pitch = Math.max(-0.9, Math.min(0.9, S.pitch + (e.clientY - drag[1]) * 0.004));
      drag = [e.clientX, e.clientY];
    });
    canvas.addEventListener('wheel', (e) => { e.preventDefault(); S.zoom = Math.max(0.35, Math.min(2.5, S.zoom * (1 + e.deltaY * 0.001))); }, { passive: false });
    renderer.setAnimationLoop(frame);
  }

  const tmp = new THREE.Vector3();
  function frame(time) {
    const dt = Math.min(0.05, (time - (S.t || time)) / 1000);
    S.t = time;
    // camera: ease towards the shot, then apply drag and zoom around the target
    S.cur[0].lerp(S.goal[0], 0.05);
    S.cur[1].lerp(S.goal[1], 0.05);
    tmp.copy(S.cur[0]).sub(S.cur[1]).multiplyScalar(S.zoom);
    tmp.applyAxisAngle(new THREE.Vector3(0, 1, 0), S.yaw);
    const side = new THREE.Vector3().crossVectors(tmp, new THREE.Vector3(0, 1, 0)).normalize();
    tmp.applyAxisAngle(side, S.pitch);
    camera.position.copy(S.cur[1]).add(tmp);
    camera.lookAt(S.cur[1]);
    // bars grow towards their goals
    if (S.net) S.net.bars.forEach((b) => { if (b.userData.goal) b.scale.x += (b.userData.goal - b.scale.x) * 0.08; });
    groups.bars.items.forEach(({ a, b, num }) => {
      a.scale.y += ((a.userData.goal || 0.001) - a.scale.y) * 0.08;
      b.scale.y += ((b.userData.goal || 0.001) - b.scale.y) * 0.08;
      b.position.y = -2.5 + a.scale.y;
      if (num.userData.y !== undefined) num.position.y += (num.userData.y - num.position.y) * 0.08;
    });
    // augmentation ring: slow turn, planes face the camera, current one grows
    if (groups.aug.g.visible) {
      groups.aug.ring.rotation.y += dt * 0.12;
      groups.aug.items.forEach((p, i) => {
        p.quaternion.copy(camera.quaternion);
        const s = i === groups.aug.on ? 1.35 : 1;
        p.scale.lerp(new THREE.Vector3(s, s, s), 0.1);
        p.userData.edge.material.color.set(i === groups.aug.on ? C.amber : C.dim);
      });
    }
    if (groups.tr.g.visible) {
      groups.tr.items.forEach((p, i) => {
        const lift = i === groups.tr.on ? 0.35 : 0;
        p.position.y += (p.userData.y + lift - p.position.y) * 0.1;
        p.userData.edge.material.color.set(i === groups.tr.on ? C.amber : C.dim);
      });
    }
    if (S.particles.g.visible) {
      S.particles.items.forEach((p) => {
        const u = p.userData;
        u.t = (u.t + S.flow * dt * 0.09 + 1) % 1;
        p.position.set(u.t * 23, Math.sin(u.t * 9 + u.ph) * u.a * (1 - u.t * 0.6), u.z);
      });
    }
    if (S.net && S.net.hl.visible) {
      const k = 0.6 + 0.4 * Math.sin(time / 250);
      S.net.winA.material.opacity = k;
    }
    renderer.render(scene, camera);
  }

  window.SCENE = { load, show, step, resize };
})();
