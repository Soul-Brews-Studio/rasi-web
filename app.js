// rasi in the browser: two detectors (ONNX) + chart geometry + ephemeris + wheel. No server code.
// Default models: Ultralytics YOLO11s (AGPL-3.0), weights trained by us. ?model=yolox loads YOLOX-s files you place in models/ yourself (not in this repo).
// Port of scripts/decode.py, gen.sector, ephem.py and render.py.
'use strict';
ort.env.wasm.numThreads = 1;               // threads need cross-origin isolation; one thread works on any static host
ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;

const GLYPHS = [...'๐๑๒๓๔๕๖๗๘๙', 'ล'];   // class ids 0..10, 11 = centre square
const CENTER = 11;
const SIGNS = ['เมษ', 'พฤษภ', 'เมถุน', 'กรกฎ', 'สิงห์', 'กันย์', 'ตุลย์', 'พิจิก', 'ธนู', 'มังกร', 'กุมภ์', 'มีน'];
const NAME = {'๑': 'อาทิตย์', '๒': 'จันทร์', '๓': 'อังคาร', '๔': 'พุธ', '๕': 'พฤหัสบดี', '๖': 'ศุกร์', '๗': 'เสาร์',
  '๘': 'ราหู', '๙': 'เกตุ', '๐': 'มฤตยู', 'ล': 'ลัคนา'};
const COL = {'๑': '#d9480f', '๒': '#1971c2', '๓': '#c92a2a', '๔': '#2b8a3e', '๕': '#e67700', '๖': '#c2255c',
  '๗': '#495057', '๘': '#5f3dc4', '๙': '#0b7285', '๐': '#862e9c', 'ล': '#000000'};
const KIND = {'๑': 'rasi', '๒': 'navamsa', '๓': 'triyang'};
const KIND_TH = {rasi: 'ผังราศี', navamsa: 'ผังนวางศ์', triyang: 'ผังตรียางศ์'};

let PAGE = null, GLYPH = null, EP = null;
const Q = new URLSearchParams(location.search);
const PREC = Q.get('fp32') !== null ? '' : '.fp16';          // ?fp32 = full-precision models (for comparison)
const WANT = Q.get('ep') || (navigator.gpu ? 'webgpu' : 'wasm'); // ?ep=wasm forces the CPU path
const CACHE = 'rasi-models-v1';
const MODEL = Q.get('model') === 'yolox' ? 'yolox' : 'yolo11';  // public default: YOLO11 (AGPL-3.0); yolox only on request
const FILE = MODEL === 'yolox' ? {page: 'yolox-page', glyph: 'yolox-glyph'} : {page: 'page', glyph: 'glyph'};
if (Q.get('page')) FILE.page = Q.get('page');      // test hooks: ?page=<stem>&glyph=<stem> load models/<stem>[.fp16].onnx
if (Q.get('glyph')) FILE.glyph = Q.get('glyph');

// model bytes from the Cache API; the network only on the first visit
async function modelBytes(url, onStep, label) {
  let res = null, cache = null;
  try { cache = await caches.open(CACHE); res = await cache.match(url); } catch (e) { cache = null; }
  if (!res) {
    onStep(`ดาวน์โหลด${label} (ครั้งแรกครั้งเดียว)`);
    res = await fetch(url); if (!res.ok) throw new Error(`โหลด ${url} ไม่ได้ (${res.status})`);
    if (cache) await cache.put(url, res.clone());
  }
  return new Uint8Array(await res.arrayBuffer());
}

async function session(bytes, N) {
  const order = WANT === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];
  for (const ep of order) {
    try {
      const s = await ort.InferenceSession.create(bytes, {executionProviders: [ep], graphOptimizationLevel: 'all'});
      // warm-up: the first WebGPU run compiles shaders
      await s.run({[s.inputNames[0]]: new ort.Tensor('float32', new Float32Array(3 * N * N), [1, 3, N, N])});
      EP = ep; return s;
    } catch (e) { console.warn(`EP ${ep} failed, trying next`, e); }
  }
  throw new Error('สร้างโมเดลไม่ได้ทั้ง WebGPU และ wasm');
}

async function loadModels(onStep) {
  if (!PAGE) { const b = await modelBytes(`models/${FILE.page}${PREC}.onnx`, onStep, 'โมเดลหาผัง'); onStep('เตรียมโมเดลหาผัง'); PAGE = await session(b, 1024); }
  if (!GLYPH) { const b = await modelBytes(`models/${FILE.glyph}${PREC}.onnx`, onStep, 'โมเดลอ่านตัวเลข'); onStep('เตรียมโมเดลอ่านตัวเลข'); GLYPH = await session(b, 640); }
}
function backend() { return `${MODEL === 'yolox' ? 'YOLOX-s' : 'YOLO11s'} · ${EP || '-'}${PREC ? ' · fp16' : ' · fp32'}`; }

// ---------- image helpers ----------
function canvas(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }

// draw src into an N x N tensor; letterbox keeps aspect and pads with 114. returns tensor + mapping
// YOLO11 (ultralytics): centred pad, RGB, 0..1.  YOLOX (legacy=False): pad at top-left, BGR, 0..255 (not divided).
function toTensor(src, sw, sh, N, letterbox) {
  const c = canvas(N, N), g = c.getContext('2d'), X = MODEL === 'yolox';
  let r = 1, dx = 0, dy = 0, w = N, h = N;
  if (letterbox) {
    r = Math.min(N / sw, N / sh);
    if (X) { w = Math.trunc(sw * r); h = Math.trunc(sh * r); }
    else { w = Math.round(sw * r); h = Math.round(sh * r); dx = Math.round((N - w) / 2 - 0.1); dy = Math.round((N - h) / 2 - 0.1); }
    g.fillStyle = 'rgb(114,114,114)'; g.fillRect(0, 0, N, N);
  }
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  g.drawImage(src, 0, 0, sw, sh, dx, dy, w, h);
  const px = g.getImageData(0, 0, N, N).data, A = N * N, f = new Float32Array(3 * A);
  if (X) for (let i = 0; i < A; i++) { f[i] = px[4 * i + 2]; f[A + i] = px[4 * i + 1]; f[2 * A + i] = px[4 * i]; }
  else for (let i = 0; i < A; i++) { f[i] = px[4 * i] / 255; f[A + i] = px[4 * i + 1] / 255; f[2 * A + i] = px[4 * i + 2] / 255; }
  return {t: new ort.Tensor('float32', f, [1, 3, N, N]), r, dx, dy};
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
  return u ? ix * iy / u : 0;
}

// YOLO11 output [1, 4 + nc, n]: cx, cy, w, h, class scores.
// YOLOX output [1, n, 5 + nc]: cx, cy, w, h, objectness, class scores; score = obj * cls. Then confidence filter + NMS.
async function detect(sess, tensor, conf, iouT, agnostic) {
  const out = (await sess.run({[sess.inputNames[0]]: tensor}))[sess.outputNames[0]];
  const cand = [];
  if (MODEL === 'yolox') {
    const [, n, cols] = out.dims, d = out.data, nc = cols - 5;
    for (let j = 0; j < n; j++) {
      const o = j * cols, obj = d[o + 4];
      if (obj < conf) continue;
      let best = 0, cls = 0;
      for (let k = 0; k < nc; k++) { const s = d[o + 5 + k]; if (s > best) { best = s; cls = k; } }
      const p = obj * best; if (p < conf) continue;
      const cx = d[o], cy = d[o + 1], w = d[o + 2], h = d[o + 3];
      cand.push({cls, p, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]});
    }
    return nmsKeep(cand, iouT, agnostic);
  }
  const [, rows, n] = out.dims, d = out.data, nc = rows - 4;
  for (let j = 0; j < n; j++) {
    let best = 0, cls = 0;
    for (let k = 0; k < nc; k++) { const s = d[(4 + k) * n + j]; if (s > best) { best = s; cls = k; } }
    if (best < conf) continue;
    const cx = d[j], cy = d[n + j], w = d[2 * n + j], h = d[3 * n + j];
    cand.push({cls, p: best, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]});
  }
  return nmsKeep(cand, iouT, agnostic);
}

function nmsKeep(cand, iouT, agnostic) {
  cand.sort((a, b) => b.p - a.p);
  const keep = [];
  for (const c of cand) {
    if (keep.some(k => (agnostic || k.cls === c.cls) && iou(k.box, c.box) > iouT)) continue;
    keep.push(c); if (keep.length >= 300) break;
  }
  return keep;
}

// ---------- decode.py ----------
function sector(dx, dy, a) {
  if (Math.abs(dx) <= a && Math.abs(dy) <= a) return -1;
  if (Math.abs(dx) <= a) return dy < 0 ? 0 : 6;            // top = เมษ, bottom = ตุลย์
  if (Math.abs(dy) <= a) return dx < 0 ? 3 : 9;            // left = กรกฎ, right = มังกร
  const ex = Math.abs(dx) - a, ey = Math.abs(dy) - a, nv = ey > ex;   // corners split by the 45° diagonal
  if (dx < 0 && dy < 0) return nv ? 1 : 2;
  if (dx < 0 && dy > 0) return nv ? 5 : 4;
  if (dx > 0 && dy > 0) return nv ? 7 : 8;
  return nv ? 11 : 10;
}

async function findCharts(img, conf = 0.4) {
  const N = 1024, {t, r, dx, dy} = toTensor(img, img.naturalWidth, img.naturalHeight, N, true);
  const dets = await detect(PAGE, t, conf, 0.7, false);
  const boxes = dets.map(d => ({p: d.p, box: [(d.box[0] - dx) / r, (d.box[1] - dy) / r, (d.box[2] - dx) / r, (d.box[3] - dy) / r]}));
  const H = img.naturalHeight;   // reading order: rows (15% page height), then x
  boxes.sort((a, b) => (Math.round((a.box[1] + a.box[3]) / 2 / (0.15 * H)) - Math.round((b.box[1] + b.box[3]) / 2 / (0.15 * H))) || a.box[0] - b.box[0]);
  return boxes;
}

// square crop around a box, 12% pad; outside the image is black (like PIL crop)
function squareCrop(img, b, pad = 0.12) {
  const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2, h = Math.max(b[2] - b[0], b[3] - b[1]) * (1 + pad) / 2;
  const x0 = Math.trunc(cx - h), y0 = Math.trunc(cy - h), s = Math.trunc(cx + h) - x0;
  const c = canvas(s, s), g = c.getContext('2d'); g.fillStyle = '#000'; g.fillRect(0, 0, s, s);
  g.drawImage(img, -x0, -y0);
  return c;
}

function padSquare(img) {   // whole image as one chart: pad to a white square
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, s = Math.max(w, h);
  const c = canvas(s, s), g = c.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, s, s);
  g.drawImage(img, (s - w) / 2, (s - h) / 2); return c;
}

async function readChart(crop, conf = 0.30) {
  const N = 640, {t} = toTensor(crop, crop.width, crop.height, N, false);
  const dets = await detect(GLYPH, t, conf, 0.5, true);
  const cen = dets.filter(d => d.cls === CENTER);
  let cx = N / 2, cy = N / 2, a = 0.19 * 0.446 * N, cconf = 0;
  if (cen.length) {
    const c = cen.reduce((m, d) => d.p > m.p ? d : m), b = c.box;
    cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2; a = ((b[2] - b[0]) + (b[3] - b[1])) / 4; cconf = c.p;
  }
  const signs = {}, glyphs = []; let centre = '';
  for (const d of dets.filter(d => d.cls !== CENTER).sort((p, q) => p.box[1] - q.box[1] || p.box[0] - q.box[0])) {
    const b = d.box, s = sector((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy, a), g = GLYPHS[d.cls];
    glyphs.push({glyph: g, conf: +d.p.toFixed(3), sign: s, box: b.map(v => +v.toFixed(1))});
    if (s < 0) centre += g; else signs[s] = (signs[s] || '') + g;
  }
  return {is_chart: cconf >= 0.5 && glyphs.length >= 3, centre_conf: +cconf.toFixed(3), centre, signs, glyphs,
    geometry: {cx, cy, a, size: N}};
}

// ---------- ephem.py: sidereal (Lahiri) longitudes, Bangkok. Checked against Swiss Ephemeris: within 0.01° ----------
const DEG = Math.PI / 180, n360 = x => ((x % 360) + 360) % 360;
const J2000_LAHIRI = 23.857080;     // Swiss Ephemeris mean Lahiri ayanamsa at J2000 (UT)
function positions(when) {          // when = 'YYYY-MM-DD HH:MM' Thai time (+7)
  const m = when.match(/^(\d{4})-(\d{1,2})-(\d{1,2})\s+(\d{1,2}):(\d{2})/);
  if (!m) throw new Error('รูปแบบ YYYY-MM-DD HH:MM');
  const date = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4] - 7, +m[5]));
  if (+m[1] < 100) date.setUTCFullYear(+m[1]);
  const t = Astronomy.MakeTime(date), T = t.ut / 36525;
  const Om = (125.04452 - 1934.136261 * T) * DEG, L = (280.4665 + 36000.7698 * T) * DEG, Lp = (218.3165 + 481267.8813 * T) * DEG;
  const dpsi = (-17.20 * Math.sin(Om) - 1.32 * Math.sin(2 * L) - 0.23 * Math.sin(2 * Lp) + 0.21 * Math.sin(2 * Om)) / 3600;
  const deps = (9.20 * Math.cos(Om) + 0.57 * Math.cos(2 * L) + 0.10 * Math.cos(2 * Lp) - 0.09 * Math.cos(2 * Om)) / 3600;
  const eps = 23.43929111 - (46.8150 * T + 0.00059 * T * T - 0.001813 * T * T * T) / 3600 + deps;
  const mean = J2000_LAHIRI + (5028.796195 * T + 1.1054348 * T * T) / 3600, ayan = mean + dpsi;
  const B = {'๑': 'Sun', '๒': 'Moon', '๓': 'Mars', '๔': 'Mercury', '๕': 'Jupiter', '๖': 'Venus', '๗': 'Saturn', '๐': 'Uranus'};
  const out = {}, hk = Math.floor(date.getTime() / 864e5 + 7 / 24) + 2440588 - 1954167;   // hk = horakhun, the สุริยยาตร์ day count of the local date
  for (const [g, body] of Object.entries(B)) out[g] = n360(Astronomy.Ecliptic(Astronomy.GeoVector(body, t, true)).elon - ayan);
  out['๘'] = n360(125.04452 - 1934.136261 * T + 0.0020708 * T * T + T * T * T / 450000 - mean);   out['๙'] = n360(360 - Math.trunc((((hk - 345) % 679 + 679) % 679 + (+m[4] + m[5] / 60) / 24) * 21600 / 679) / 60);   // ๘ mean node (Rahu); ๙ Thai Ketu: its own 679-day cycle, not Rahu + 180°
  const ramc = n360(Astronomy.SiderealTime(t) * 15 + 100.50);
  const asc = Math.atan2(Math.cos(ramc * DEG), -(Math.sin(ramc * DEG) * Math.cos(eps * DEG) + Math.tan(13.75 * DEG) * Math.sin(eps * DEG))) / DEG;
  out['ล'] = n360(asc - ayan);
  return out;
}
function fmt(lon) { const s = Math.floor(lon / 30), d = lon - 30 * s; let mi = Math.round((d % 1) * 60), dg = Math.floor(d); if (mi === 60) { mi = 0; dg++; }
  return `${SIGNS[s]} ${dg}°${String(mi).padStart(2, '0')}'`; }

// ---------- render.py: the wheel ----------
function wheelSVG(chart, title, when, kind) {
  const W = 1000, H = 1160, C = [500, 560], R0 = 360, R1 = 300, R2 = 170;
  const pt = (r, lon) => { const a = (90 + lon - 15) * DEG; return [C[0] + r * Math.cos(a), C[1] - r * Math.sin(a)]; };
  const text = (x, y, s, size, col = '#212529', weight = 'normal', anchor = 'middle') =>
    `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" font-family="Sukhumvit Set, Thonburi, Noto Sans Thai, sans-serif" font-size="${size}" font-weight="${weight}" fill="${col}" text-anchor="${anchor}" dominant-baseline="central">${s}</text>`;
  const line = (p, q, col, w) => `<line x1="${p[0].toFixed(1)}" y1="${p[1].toFixed(1)}" x2="${q[0].toFixed(1)}" y2="${q[1].toFixed(1)}" stroke="${col}" stroke-width="${w}"/>`;
  const o = [`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`,
    `<rect width="${W}" height="${H}" fill="white"/>`, text(30, 30, title, 30, '#212529', 'bold', 'start')];
  for (const r of [R0, R1, R2]) o.push(`<circle cx="${C[0]}" cy="${C[1]}" r="${r}" fill="none" stroke="#868e96" stroke-width="2"/>`);
  for (let s = 0; s < 12; s++) {
    o.push(line(pt(R2, s * 30), pt(R0, s * 30), '#868e96', 2));
    for (let k = 1; k < 6; k++) o.push(line(pt(R0, s * 30 + k * 5), pt(R0 - (k === 3 ? 12 : 7), s * 30 + k * 5), '#adb5bd', 1));
    const [x, y] = pt((R0 + R1) / 2, s * 30 + 15); o.push(text(x, y, SIGNS[s], 24));
  }
  for (const [s, gl] of Object.entries(chart.signs)) {
    [...gl].forEach((g, i, arr) => {
      const lon = +s * 30 + 30 * (i + 1) / (arr.length + 1);
      const [x, y] = pt((R1 + R2) / 2 + (arr.length > 2 ? (i % 2 ? 14 : -14) : 0), lon);
      o.push(text(x, y, g, 40, COL[g] || '#000', 'bold'));
    });
  }
  if (chart.centre) o.push(text(C[0], C[1], chart.centre, 48, '#ced4da', 'bold'));
  let P = null;
  if (when) {
    P = positions(when);
    if (kind === 'navamsa') for (const g in P) P[g] = n360(P[g] * 9);
    let last = -99, lvl = 0;
    for (const [g, lon] of Object.entries(P).sort((a, b) => a[1] - b[1])) {
      lvl = lon - last < 6 ? lvl + 1 : 0; last = lon;
      o.push(line(pt(R0, lon), pt(R0 + 16 + 30 * lvl, lon), COL[g], 3));
      const [x, y] = pt(R0 + 30 + 30 * lvl, lon); o.push(text(x, y, g, 26, COL[g], 'bold'));
    }
    const what = kind === 'navamsa' ? 'ตำแหน่งนวางศ์จริง' : 'ตำแหน่งจริง';
    o.push(text(30, 72, `${when} กรุงเทพฯ · ขีดวงนอก = ${what} (Lahiri) · วงใน = อ่านจากผัง`, 18, '#495057', 'normal', 'start'));
    Object.entries(P).sort((a, b) => '๑๒๓๔๕๖๗๘๙๐ล'.indexOf(a[0]) - '๑๒๓๔๕๖๗๘๙๐ล'.indexOf(b[0]))
      .forEach(([g, lon], i) => o.push(text(30 + (i % 4) * 240, 1060 + Math.floor(i / 4) * 28, `${g} ${NAME[g]} ${fmt(lon)}`, 17, '#343a40', 'normal', 'start')));
  } else {
    o.push(text(30, 72, 'วงใน = อ่านจากผัง (ไม่ได้ใส่วันเวลา จึงไม่มีตำแหน่งจริงรายองศา)', 18, '#495057', 'normal', 'start'));
  }
  o.push('</svg>');
  return {svg: o.join('\n'), P};
}

// annotated crop: centre square (blue), glyph boxes (orange)
function annotate(crop, c) {
  const N = 640, cv = canvas(N, N), g = cv.getContext('2d');
  g.drawImage(crop, 0, 0, crop.width, crop.height, 0, 0, N, N);
  const {cx, cy, a} = c.geometry;
  g.lineWidth = 3; g.strokeStyle = '#1971c2'; g.strokeRect(cx - a, cy - a, 2 * a, 2 * a);
  g.lineWidth = 2; g.strokeStyle = g.fillStyle = '#e8590c'; g.font = '20px "Sukhumvit Set", Thonburi, sans-serif';
  for (const gl of c.glyphs) { const b = gl.box; g.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); g.fillText(`${gl.glyph} ${gl.conf.toFixed(2)}`, b[0], b[1] - 6); }
  return cv.toDataURL('image/png');
}

function pageOverlay(img, boxes) {
  const s = Math.min(1, 900 / Math.max(img.naturalWidth, img.naturalHeight));
  const cv = canvas(Math.round(img.naturalWidth * s), Math.round(img.naturalHeight * s)), g = cv.getContext('2d');
  g.drawImage(img, 0, 0, cv.width, cv.height); g.lineWidth = 3; g.strokeStyle = '#e8590c';
  for (const b of boxes) g.strokeRect(b[0] * s, b[1] * s, (b[2] - b[0]) * s, (b[3] - b[1]) * s);
  return cv.toDataURL('image/png');
}

// ---------- whole run ----------
async function run(img, when, mode, onStep) {
  await loadModels(onStep);
  const t0 = performance.now();
  const found = []; let rejected = 0, used = 'page';
  if (mode !== 'chart') {
    onStep('หาผังในหน้า');
    for (const {box, p} of await findCharts(img)) {
      const crop = squareCrop(img, box); onStep(`อ่านผังที่ ${found.length + 1}`);
      const c = await readChart(crop);
      if (c.is_chart) found.push({c, crop, box: box.map(Math.round), p: +p.toFixed(3)}); else rejected++;
    }
  }
  if (!found.length && mode !== 'page') { used = 'chart'; onStep('อ่านทั้งรูปเป็นผังเดียว'); const sq = padSquare(img); found.push({c: await readChart(sq), crop: sq, box: null, p: null}); }
  const charts = found.map(({c, crop, box, p}, i) => {
    const kind = KIND[c.centre[0]] || 'rasi', w = when && kind !== 'triyang' ? when : null;
    const {svg, P} = wheelSVG(c, `ผังที่ ${i + 1} · ${KIND_TH[kind]}`, w, kind);
    let eph = null, agree = null;
    if (P) {
      const read = {}; for (const [s, gl] of Object.entries(c.signs)) for (const g of gl) read[g] = +s;
      eph = Object.entries(P).map(([g, lon]) => ({glyph: g, name: NAME[g], real: fmt(lon), chart: g in read ? SIGNS[read[g]] : null, same: read[g] === Math.floor(lon / 30)}));
      agree = [eph.filter(e => e.same).length, eph.filter(e => e.chart).length];   // only glyphs the chart shows
    }
    return {n: i + 1, kind, kind_th: KIND_TH[kind], is_chart: c.is_chart, centre: c.centre, centre_conf: c.centre_conf, box, conf: p,
      signs: Object.entries(c.signs).sort((a, b) => a[0] - b[0]).map(([s, gl]) => ({sign: SIGNS[+s], glyphs: [...gl].map(g => ({g, name: NAME[g] || g}))})),
      glyphs: c.glyphs, crop: annotate(crop, c), svg, ephemeris: eph, agree};
  });
  return {used, rejected, ms: Math.round(performance.now() - t0), page: used === 'page' ? pageOverlay(img, charts.map(c => c.box)) : null, charts};
}
window.rasi = {run, positions, sector, backend, loadModels, MODEL, FILE, findCharts, readChart, squareCrop};
