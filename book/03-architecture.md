# บทที่ 3: แอปที่ไม่มีเซิร์ฟเวอร์

rasi-web ไม่มีโค้ดฝั่งเซิร์ฟเวอร์ ทั้งแอปคือไฟล์นิ่งที่ GitHub Pages ส่งให้เบราว์เซอร์ แล้วงานคิดทั้งหมดเกิดในเบราว์เซอร์ของคนใช้ บทนี้ดูว่าในที่เก็บมีอะไร ไฟล์โหลดตามลำดับไหน และ `run()` ทำอะไรบ้างตั้งแต่รับรูปจนส่งผลคืน

![ทั้งแอปคือไฟล์นิ่ง app.js 299 บรรทัด index.html 171 บรรทัด โมเดล ONNX 4 ไฟล์ และไม่มีบรรทัดโค้ดเซิร์ฟเวอร์](images/g03b-repo.png)

## ในที่เก็บมีอะไร

นับไฟล์ที่ git ติดตามอยู่ แยกตามโฟลเดอร์บนสุด

```text
$ git ls-files | sed 's#/.*##' | sort | uniq -c
   1 .gitignore
   1 .nojekyll
   1 app.js
   2 docs
   1 index.html
   1 LICENSE
   5 models
   1 README.md
   9 samples
   9 vendor
(exit 0 · 0.1 s)
```

อ่านตามบรรทัด

- `app.js` กับ `index.html` อย่างละไฟล์ คือตัวแอปทั้งหมด
- `models` 5 ไฟล์ คือโมเดล ONNX สี่ไฟล์กับ README หนึ่งไฟล์
- `vendor` 9 ไฟล์ คือไลบรารีที่คัดลอกมาไว้ในที่เก็บ (onnxruntime-web กับ astronomy-engine) ไม่ต้องโหลดจาก CDN
- `samples` 9 ไฟล์ คือรูปตัวอย่างกับสคริปต์ทำหน้าทดสอบ
- `docs` 2 ไฟล์ คือรูปที่ README ใช้
- `.nojekyll` ไฟล์ที่บอก GitHub Pages ให้ส่งไฟล์ตามที่เป็น ไม่ผ่าน Jekyll
- `LICENSE` กับ `.gitignore` กับ `README.md`

ไม่มีโฟลเดอร์ `server`, `api` หรือ `backend` ในรายการนี้เลย

## โค้ดมีกี่บรรทัด

```text
$ wc -l app.js index.html samples/make-multi-page.py
     299 app.js
     171 index.html
       6 samples/make-multi-page.py
     476 total
(exit 0 · 0.0 s)
```

app.js 299 บรรทัด ทำทั้งการรันโมเดล ตัดหน้า ถอดผล คำนวณดาว และวาดวงล้อ index.html 171 บรรทัด รวม CSS กับสคริปต์หน้าจอไว้ในไฟล์เดียว ส่วน `make-multi-page.py` 6 บรรทัดเป็นสคริปต์ Python ที่ทำรูปหน้าทดสอบสามผัง ไม่ได้รันตอนใช้แอป สามบรรทัดแรกของ app.js บอกขอบเขตไว้ว่า

```js
// rasi in the browser: two detectors (ONNX) + chart geometry + ephemeris + wheel. No server code.
// Default models: Ultralytics YOLO11s (AGPL-3.0), weights trained by us. ?model=yolox loads YOLOX-s files you place in models/ yourself (not in this repo).
// Port of scripts/decode.py, gen.sector, ephem.py and render.py.
```

### สามบรรทัดแรกบอกอะไร

บรรทัดที่ 2 บอกว่าโมเดลเริ่มต้นคือ YOLO11s และ `?model=yolox` ใช้ได้เฉพาะกับไฟล์ที่คุณวางเอง ตรงกับโค้ดบรรทัด 23 ที่ตั้ง `MODEL` เป็น `'yolo11'` เว้นแต่ใส่ `?model=yolox` และเว็บสาธารณะก็พิมพ์ `YOLO11s` ในบรรทัดสถานะ (คอมเมนต์รุ่นก่อนเขียนว่า YOLOX เป็นค่าเริ่มต้น ซึ่งไม่ตรงกับโค้ด จึงแก้ใน PR เดียวกับที่เพิ่มหนังสือเล่มนี้ ดู[บทที่ 12](12-how-we-got-here.md)) ส่วนบรรทัด 3 บอกที่มาของงานด้วยว่า โค้ดนี้พอร์ตมาจากสคริปต์ Python (`decode.py`, `gen.sector`, `ephem.py`, `render.py`) เป็น JavaScript จึงไม่ต้องมีเซิร์ฟเวอร์รัน Python อีก

## ขนาดไฟล์ที่ผู้ใช้ต้องโหลด

```text
$ ls -l models vendor samples | awk 'NF>=9{print $5, $9} /:$/{print}'
models:
18984935 glyph.fp16.onnx
37945269 glyph.onnx
19107357 page.fp16.onnx
38190484 page.onnx
873 README.md
samples:
43931 demo-person.jpg
323 make-multi-page.py
150018 multi-page.jpg
54424 p-12-1.jpg
61510 p-51-2.jpg
5052 thumb-demo.jpg
4253 thumb-multi.jpg
8208 thumb-p12-1.jpg
8740 thumb-p51-2.jpg
vendor:
116424 astronomy.browser.min.js
53457 ort-wasm-simd-threaded.asyncify.mjs
28747738 ort-wasm-simd-threaded.asyncify.wasm
47250 ort-wasm-simd-threaded.jsep.mjs
29520971 ort-wasm-simd-threaded.jsep.wasm
24738 ort-wasm-simd-threaded.mjs
14848852 ort-wasm-simd-threaded.wasm
371810 ort.min.js
53796 ort.wasm.min.js
(exit 0 · 0.0 s)
```

เลขหน้าคือขนาดเป็น byte

- โมเดลมีสองความละเอียด fp16 ไฟล์ละประมาณ 19 MB (`page.fp16.onnx` 19,107,357 และ `glyph.fp16.onnx` 18,984,935) ส่วน fp32 ใหญ่เป็นสองเท่า ราว 38 MB ต่อไฟล์ หน้าเว็บโหลด fp16 เป็นค่าเริ่มต้น รวมสองไฟล์ตรงกับ "~38 MB" ที่เขียนไว้ท้ายหน้า
- รูปตัวอย่างเล็กมาก ใหญ่สุดคือ `multi-page.jpg` ประมาณ 150 KB
- ใน `vendor` มีไฟล์ runtime ของ onnxruntime-web หลายแบบ ตัวที่ใหญ่ที่สุดคือ `ort-wasm-simd-threaded.jsep.wasm` 29,520,971 byte ซึ่งเป็นตัวที่เบราว์เซอร์ใช้เมื่อรันบน WebGPU ไฟล์นี้ไม่ได้อยู่ในตัวเลข 38 MB ของโมเดล

## ลำดับโหลดสคริปต์

index.html บรรทัด 106-108 โหลดสคริปต์สามตัวตามลำดับ

```html
<script src="vendor/ort.min.js"></script>
<script src="vendor/astronomy.browser.min.js"></script>
<script src="app.js"></script>
```

ลำดับนี้มีผล ตัวแรกสร้างตัวแปร `ort` ตัวที่สองสร้าง `Astronomy` แล้ว app.js ถึงเรียกใช้ทั้งสองได้ ซึ่ง app.js บรรทัด 5-6 ใช้ `ort.env` ทันทีที่โหลด ตั้งให้ wasm ใช้หนึ่งเธรด และชี้ที่อยู่ไฟล์ wasm ไปที่โฟลเดอร์ `vendor/` สคริปต์ inline ที่ตามมา (บรรทัด 109 เป็นต้นไป) ผูกปุ่มกับ `go()` ซึ่งเรียก `rasi.run`

![รูปหนึ่งรูปผ่านอะไรบ้างใน app.js: หาผัง ครอป อ่านเลข เป็นราศี วาด และถ้าไม่เจอผังก็อ่านทั้งรูปด้วย padSquare](images/g03-pipeline.png)

## `run()` ทำอะไร

ฟังก์ชัน `run(img, when, mode, onStep)` อยู่ใน app.js บรรทัด 271-298 รับรูป วันเวลา โหมด และฟังก์ชันรายงานขั้น แล้วคืนผลของทุกผัง

```js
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
```

ส่วนแรกนี้ (บรรทัด 271-283) แบ่งเป็นสี่ขั้น

- `loadModels(onStep)` เตรียมโมเดลทั้งสองตัวก่อน ถ้ายังไม่เคยโหลดก็ดึงมา เวลาที่ใช้ตรงนี้ไม่ถูกนับใน `ms` เพราะ `t0` เริ่มจับเวลาหลังบรรทัดนี้
- ถ้าโหมดไม่ใช่ `chart` ให้ `findCharts` หากรอบของผังในหน้า แต่ละกรอบถูก `squareCrop` ตัดเป็นสี่เหลี่ยมจัตุรัส (เผื่อขอบ 12% ตามค่า `pad = 0.12` ใน app.js บรรทัด 148) แล้ว `readChart` อ่านเลข
- ถ้า `is_chart` เป็นจริงเก็บเข้ารายการ ไม่ใช่ก็นับเป็น `rejected` ซึ่งไปโผล่ในบรรทัดสถานะว่า "ตัดวงกลมที่ไม่ใช่ผังออก"
- ถ้าหาไม่เจอสักผัง และโหมดไม่ใช่ `page` ให้ `padSquare` เติมรูปทั้งรูปให้เป็นสี่เหลี่ยมจัตุรัสสีขาวแล้วอ่านเป็นผังเดียว `used` เปลี่ยนเป็น `'chart'` ซึ่งเป็นสาเหตุของข้อความ "ไม่เจอผังในหน้า เลยอ่านทั้งรูปเป็นผังเดียว" ที่เห็นในบทที่ 1

ส่วนที่สองเปลี่ยนผลดิบให้เป็นผลที่หน้าจอใช้

```js
  const charts = found.map(({c, crop, box, p}, i) => {
    const kind = KIND[c.centre[0]] || 'rasi', w = when && kind !== 'triyang' ? when : null;
    const {svg, P} = wheelSVG(c, `ผังที่ ${i + 1} · ${KIND_TH[kind]}`, w, kind);
    let eph = null, agree = null;
    if (P) {
      const read = {}; for (const [s, gl] of Object.entries(c.signs)) for (const g of gl) read[g] = +s;
      eph = Object.entries(P).map(([g, lon]) => ({glyph: g, name: NAME[g], real: fmt(lon), chart: g in read ? SIGNS[read[g]] : null, same: read[g] === Math.floor(lon / 30)}));
      agree = [eph.filter(e => e.same).length, eph.length];
    }
    return {n: i + 1, kind, kind_th: KIND_TH[kind], is_chart: c.is_chart, centre: c.centre, centre_conf: c.centre_conf, box, conf: p,
      signs: Object.entries(c.signs).sort((a, b) => a[0] - b[0]).map(([s, gl]) => ({sign: SIGNS[+s], glyphs: [...gl].map(g => ({g, name: NAME[g] || g}))})),
      glyphs: c.glyphs, crop: annotate(crop, c), svg, ephemeris: eph, agree};
  });
  return {used, rejected, ms: Math.round(performance.now() - t0), page: used === 'page' ? pageOverlay(img, charts.map(c => c.box)) : null, charts};
}
```

บรรทัด 284-298 ทำต่อทีละผัง

- หา `kind` จากตัวอักษรตัวแรกของเลขกลางผัง ถ้าไม่มีให้เป็น `rasi` แล้วตัดสินใจว่าจะส่งวันเวลาให้วงล้อหรือไม่ (ผังตรียางศ์ไม่ส่ง)
- `wheelSVG` วาดวงล้อ และคืน `P` คือตำแหน่งจริงของดาวเมื่อมีวันเวลา
- ถ้ามี `P` ก็สร้างตารางเทียบ `eph` โดย `same` เป็นจริงเมื่อราศีที่ผังเขียนเท่ากับราศีของตำแหน่งจริง (`Math.floor(lon / 30)`) และ `agree` นับว่าตรงกี่ดวงจากดาวที่ผังเขียนไว้ (ดาวที่ผังไม่มี เช่นเกตุในผังคนตัวอย่าง ขึ้นว่า "ไม่มีในผัง" และไม่นับ) ตัวเลข "ตรงกัน 10/10" มาจากตรงนี้
- สุดท้ายรวมทุกอย่างเป็นอ็อบเจ็กต์ต่อผัง พร้อมภาพครอปที่วาดกรอบ (`annotate`) แล้วคืนผลรวมพร้อม `ms` ที่วัดด้วย `performance.now()`

ทุกขั้นที่เรียกใน `run()` เป็นฟังก์ชันในไฟล์เดียวกันหรือไลบรารีในโฟลเดอร์ `vendor` ไม่มีขั้นไหนเรียก `fetch` ไปที่อื่น นอกจากดึงไฟล์โมเดลและรูปตัวอย่างจากโดเมนเดียวกัน (app.js บรรทัด 34 และ index.html บรรทัด 125)

## ไม่มีเซิร์ฟเวอร์ แปลว่ารูปไม่ถูกอัปโหลด

ถ้าอยากรู้ว่าทำไมไม่มีเซิร์ฟเวอร์ถึงแปลว่าไม่มีการอัปโหลด ให้ดูว่ารูปของผู้ใช้เดินทางผ่านอะไรบ้าง

- ผู้ใช้เลือกไฟล์ เบราว์เซอร์ได้อ็อบเจ็กต์ `File` อยู่ในหน่วยความจำของหน้านั้น
- `go()` สร้าง object URL ชี้ไฟล์นั้นแล้วโหลดเป็น `Image` (index.html บรรทัด 139)
- `rasi.run` ส่ง `Image` เข้า canvas และโมเดล ซึ่งรันด้วย onnxruntime-web ในเครื่อง
- ผลเป็นข้อความกับภาพที่สร้างในหน้าเดียวกัน แล้ว `innerHTML` เอาไปแสดง

ฝั่งผู้ให้บริการ GitHub Pages มีแต่ไฟล์นิ่งให้ดึง ไม่มีที่ให้รับไฟล์ จึงไม่มีทางที่โค้ดชุดนี้จะส่งรูปขึ้นไปให้ใคร นอกจากโค้ดจะถูกแก้ให้ทำอย่างนั้น ซึ่งผู้ใช้ตรวจเองได้เพราะโค้ดมี 299 บรรทัดกับ 171 บรรทัด เปิดอ่านจบในรอบเดียว และดูแท็บ Network ของเบราว์เซอร์ได้ว่ามีอะไรออกไป

## ช่องให้เรียกจากภายนอก

บรรทัดสุดท้ายของ app.js (บรรทัด 299) เปิดทางให้สคริปต์อื่นในหน้าเรียกฟังก์ชันภายในได้ ผ่านตัวแปร `window.rasi`

```js
window.rasi = {run, positions, sector, backend, loadModels, MODEL, FILE, findCharts, readChart, squareCrop};
```

หน้า index.html ใช้ `rasi.run` กับ `rasi.backend` ส่วนที่เหลือเปิดไว้ให้เปิดคอนโซลเรียกเอง เช่น `rasi.positions('2000-01-01 12:00')` เพื่อดูตำแหน่งดาวจริงโดยไม่ต้องใส่รูป (ฟังก์ชัน `positions` รับสตริงวันเวลารูปแบบเดียวกับช่องในหน้า ตามบรรทัด 184-186)

บทที่ 4 เริ่มเปิดดูโมเดลสองตัวที่ `loadModels` ดึงมา
