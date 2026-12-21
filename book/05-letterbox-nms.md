# บทที่ 5: letterbox, NMS และการถอดผล

โมเดลรับ tensor ตัวเลขและคืน tensor ตัวเลข ระหว่างรูปกับกรอบที่ใช้ได้มีงานที่โค้ด JavaScript ต้องทำเองอยู่สี่อย่าง คือย่อรูปให้พอดีช่อง (letterbox) แปลง tensor ผลลัพธ์เป็นกรอบ ตัดกรอบที่ซ้อนกัน (NMS) และตัดรูปส่งให้โมเดลตัวที่สอง บทนี้อ่านโค้ดทั้งสี่ส่วนตามบรรทัดจริง

![เกณฑ์ที่ใช้ในแต่ละขั้น ค่า conf และ IoU ของโมเดลหาผังกับโมเดลอ่านตัวเลข](images/g05-thresholds.png)

## toTensor: จากรูปเป็น tensor

โค้ดอยู่ที่ app.js บรรทัด 62-79

```js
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
```

ฟังก์ชันรับรูปต้นทาง `src` ความกว้างความสูง `sw` `sh` ขนาดช่อง `N` และธง `letterbox` ถ้าเปิดธง มันคำนวณดังนี้

- `r = Math.min(N / sw, N / sh)` อัตราย่อที่ทำให้ด้านที่ยาวกว่าพอดี N พอดี รักษาสัดส่วนรูปไว้
- `w` และ `h` คือขนาดรูปหลังย่อ ปัดด้วย `Math.round(sw * r)` และ `Math.round(sh * r)`
- `dx` และ `dy` คือระยะเลื่อนจากมุมซ้ายบน `Math.round((N - w) / 2 - 0.1)` คือเอาที่ว่างมาแบ่งครึ่งให้รูปอยู่กลางช่อง ลบ 0.1 ก่อนปัดเศษ
- พื้นที่ที่เหลือถูกทาด้วยสีเทา `rgb(114,114,114)` ก่อน แล้ววาดรูปทับลงที่ `(dx, dy)` ขนาด `w` x `h`

ถ้าไม่เปิดธง ค่า `r = 1`, `dx = dy = 0`, `w = h = N` รูปถูกยืดเต็มช่องเลย เส้นทางนี้ใช้ตอนรูปเป็นสี่เหลี่ยมจัตุรัสอยู่แล้ว ซึ่งจะเห็นใน `readChart` ข้างล่าง

พอได้พิกเซลจาก `getImageData` ก็จัดเป็น tensor แบบ CHW คือไล่ช่องสีทีละช่องต่อกัน ช่อง R ทั้งช่อง แล้ว G แล้ว B ความยาว `3 * N * N` สำหรับ YOLO11 (บรรทัด 77) แต่ละค่าหารด้วย 255 เป็นช่วง 0 ถึง 1 ลำดับสี RGB

ส่วนสาขา YOLOX (`X` เป็นจริงเมื่อ `MODEL === 'yolox'`) ทำต่างกันสามอย่าง ตามบรรทัด 69 และ 76 คือ `w` กับ `h` ใช้ `Math.trunc` และไม่คำนวณ `dx` `dy` (เป็น 0 ทั้งคู่ รูปจึงชิดมุมซ้ายบน) ลำดับสีเป็น BGR และค่าไม่ถูกหารด้วย 255 อยู่ในช่วง 0-255 ผลที่คืนคือ `{t, r, dx, dy}` เพื่อให้ผู้เรียกแปลงพิกัดกลับได้

## detect: จาก tensor เป็นกรอบ

โค้ดที่บรรทัด 87-114

```js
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
```

ผลลัพธ์ของ YOLO11 มีรูปร่าง `[1, 4 + nc, n]` ตามที่เห็นในบทที่แล้ว ([บทที่ 4](04-two-models.md)) `rows` คือ `4 + nc` และ `n` คือจำนวนจุด (21504 หรือ 8400) ข้อมูลถูกวางเรียงต่อกันตามแถว ไม่ใช่ตามจุด ทุกค่าของ cx มาก่อน แล้วค่า cy แล้ว w แล้ว h แล้วคะแนนคลาสทีละคลาส ดังนั้นสำหรับจุดที่ `j`

- cx คือ `d[j]` cy คือ `d[n + j]` w คือ `d[2 * n + j]` h คือ `d[3 * n + j]`
- คะแนนคลาสที่ `k` คือ `d[(4 + k) * n + j]`

โค้ดบรรทัด 106-113 วนทุกจุด หาคลาสที่คะแนนสูงสุด (`best`, `cls`) ถ้า `best < conf` ข้ามไป ถ้าผ่านก็แปลง cx, cy, w, h เป็นมุมสองมุม `[cx - w/2, cy - h/2, cx + w/2, cy + h/2]` ใส่ลงรายการผู้สมัคร แล้วส่งให้ `nmsKeep` กรองต่อ พิกัดที่ได้อยู่ในหน่วยพิกเซลของช่อง N x N ยังไม่ได้แปลงกลับเป็นรูปเดิม

สาขา YOLOX (บรรทัด 92-104) รูปร่างผลลัพธ์เป็น `[1, n, 5 + nc]` คือวางทีละจุด แต่ละจุดมี cx, cy, w, h, objectness แล้วคะแนนคลาส คะแนนรวมคือ `obj * best` ตัวกรองทำสองชั้น คือ `obj < conf` ก่อน แล้ว `p < conf` หลังคูณ ส่วนที่เหลือเหมือนกัน

## iou และ nmsKeep: ตัดกรอบซ้อน

โมเดลมักเสนอกรอบหลายกรอบที่ชี้วัตถุเดียวกัน NMS เก็บกรอบที่คะแนนสูงสุดแล้วทิ้งกรอบที่ทับมันมากเกินไป app.js บรรทัด 81-85 คือ `iou`

```js
function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
  return u ? ix * iy / u : 0;
}
```

`ix` กับ `iy` คือความกว้างความสูงของส่วนที่ซ้อนกัน (ไม่ต่ำกว่า 0) `u` คือพื้นที่รวมของสองกรอบลบส่วนซ้อนที่นับซ้ำ ผลคือ ส่วนซ้อน หารด้วย พื้นที่รวม และคืน 0 ถ้า `u` เป็น 0 บรรทัด 116-124 คือ `nmsKeep`

```js
function nmsKeep(cand, iouT, agnostic) {
  cand.sort((a, b) => b.p - a.p);
  const keep = [];
  for (const c of cand) {
    if (keep.some(k => (agnostic || k.cls === c.cls) && iou(k.box, c.box) > iouT)) continue;
    keep.push(c); if (keep.length >= 300) break;
  }
  return keep;
}
```

ขั้นตอนคือเรียงผู้สมัครจากคะแนนมากไปน้อย แล้วไล่ทีละตัว ตัวไหนมี `keep` อยู่แล้วที่ IoU เกิน `iouT` ก็ข้าม ไม่ก็เก็บ และหยุดเมื่อเก็บครบ 300 กรอบ ตัวแปร `agnostic` เลือกว่าจะเทียบกับกรอบทุกคลาส (true) หรือเฉพาะกรอบคลาสเดียวกัน (false) ผู้เรียกในไฟล์นี้ใช้ต่างกัน ตัวหาผังเรียก `detect(PAGE, t, conf, 0.7, false)` เป็น class-wise ส่วนตัวอ่านตัวเลขเรียก `detect(GLYPH, t, conf, 0.5, true)` เป็น agnostic ซึ่งแปลว่าตัวเลขสองตัวที่กรอบทับกันเกิน 0.5 จะเหลือแค่ตัวที่มั่นใจกว่า แม้ทายเป็นคนละคลาส

## findCharts: หาผังในหน้า

โค้ดที่บรรทัด 138-145

```js
async function findCharts(img, conf = 0.4) {
  const N = 1024, {t, r, dx, dy} = toTensor(img, img.naturalWidth, img.naturalHeight, N, true);
  const dets = await detect(PAGE, t, conf, 0.7, false);
  const boxes = dets.map(d => ({p: d.p, box: [(d.box[0] - dx) / r, (d.box[1] - dy) / r, (d.box[2] - dx) / r, (d.box[3] - dy) / r]}));
  const H = img.naturalHeight;   // reading order: rows (15% page height), then x
  boxes.sort((a, b) => (Math.round((a.box[1] + a.box[3]) / 2 / (0.15 * H)) - Math.round((b.box[1] + b.box[3]) / 2 / (0.15 * H))) || a.box[0] - b.box[0]);
  return boxes;
}
```

- เรียก `toTensor` ด้วย N = 1024 และเปิด letterbox แล้ว `detect` ด้วย `conf = 0.4` (ค่าตั้งต้นของฟังก์ชัน) IoU 0.7 แบบ class-wise
- แปลงกรอบกลับเป็นพิกัดรูปเดิมด้วยการลบ `dx` `dy` แล้วหารด้วย `r` ตรงข้ามกับตอนใส่ลงช่อง
- เรียงลำดับการอ่าน แบ่งหน้าเป็นแถวสูงแถวละ 15% ของความสูงรูป ใช้ `Math.round(กลางแกน y / (0.15 * H))` เป็นเลขแถว กรอบที่เลขแถวเท่ากันเรียงจากซ้ายไปขวาตาม `box[0]` ผลคือผังอ่านจากบนลงล่าง แถวละซ้ายไปขวา ลำดับนี้คือหมายเลขผังที่หน้าเว็บแสดง

## squareCrop และ padSquare

ตัวอ่านตัวเลขรับรูปจัตุรัส ฟังก์ชันตัดรูปอยู่ที่บรรทัด 147-154

```js
// square crop around a box, 12% pad; outside the image is black (like PIL crop)
function squareCrop(img, b, pad = 0.12) {
  const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2, h = Math.max(b[2] - b[0], b[3] - b[1]) * (1 + pad) / 2;
  const x0 = Math.trunc(cx - h), y0 = Math.trunc(cy - h), s = Math.trunc(cx + h) - x0;
  const c = canvas(s, s), g = c.getContext('2d'); g.fillStyle = '#000'; g.fillRect(0, 0, s, s);
  g.drawImage(img, -x0, -y0);
  return c;
}
```

`squareCrop` หาจุดกึ่งกลางของกรอบ เอาด้านที่ยาวกว่าคูณ `1 + pad` (pad คือ 0.12 หรือ 12%) แล้วหารสอง ได้ครึ่งด้านของจัตุรัส ตัดรอบจุดกึ่งกลางด้วยครึ่งด้านนั้น ถ้ากรอบอยู่ชิดขอบรูป ส่วนที่ตัดเกินขอบจะเป็นสีดำ เพราะ canvas ถูกทาดำไว้ก่อนวาดรูป คอมเมนต์ในโค้ดเทียบกับ PIL crop

กรณีที่ทั้งรูปเป็นผังเดียว ไม่ต้องหากรอบ ใช้ `padSquare` ที่บรรทัด 156-160

```js
function padSquare(img) {   // whole image as one chart: pad to a white square
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, s = Math.max(w, h);
  const c = canvas(s, s), g = c.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, s, s);
  g.drawImage(img, (s - w) / 2, (s - h) / 2); return c;
}
```

ต่างจาก `squareCrop` ตรงที่ไม่ตัดอะไรทิ้ง แค่ต่อขอบให้รูปทั้งรูปอยู่กลางจัตุรัสสีขาวที่ด้านยาวเท่าด้านยาวของรูป `run` เรียกมันเมื่อหาผังในหน้าไม่เจอสักผัง และโหมดไม่ใช่ `page`

## readChart ส่ง letterbox เป็น false

บรรทัด 162-164 คือต้นของ `readChart`

```js
async function readChart(crop, conf = 0.30) {
  const N = 640, {t} = toTensor(crop, crop.width, crop.height, N, false);
  const dets = await detect(GLYPH, t, conf, 0.5, true);
```

ตรงนี้เรียก `toTensor(crop, crop.width, crop.height, N, false)` ปิด letterbox เพราะ crop ที่มาจาก `squareCrop` หรือ `padSquare` เป็นสี่เหลี่ยมจัตุรัสอยู่แล้ว ย่อให้เป็น 640x640 ตรง ๆ ได้โดยไม่เสียสัดส่วน และไม่มีขอบสีเทาให้โมเดลเห็น ค่าเกณฑ์ของขั้นนี้คือ `conf = 0.30` (ตัวตั้งต้นของ `readChart`) กับ IoU 0.5 แบบ agnostic ส่วนที่เหลือของ `readChart` คือการแปลงกรอบเป็นราศี ซึ่งเป็นเรื่องของ [บทที่ 6](06-sectors.md)
