# บทที่ 8: ความเร็ว แคช และ URL flags

แอปนี้ต้องโหลดโมเดลสองตัวรวมราว 38 MB และรันบนเครื่องของคนอ่านเอง คำถามที่ตามมามีสามข้อ คือโหลดครั้งเดียวพอไหม รันเร็วแค่ไหน และถ้าเครื่องไม่มี WebGPU จะเกิดอะไรขึ้น บทนี้ไล่ตามโค้ดใน `app.js` และตัวเลขที่วัดจริงจากเว็บที่เปิดให้ใช้

![การ์ดสรุปเวลาอ่านบนเว็บจริงจาก capture 0401 ผังเดียวบน WebGPU fp16 ใช้ 36-50 ms บน WebGPU fp32 ใช้ 15-27 ms บน wasm fp16 ใช้ 449-458 ms และหน้า 3 ผังบน WebGPU fp16 ใช้ 129-151 ms](images/g08-speed.png)

## แคชโมเดลด้วย Cache API

ฟังก์ชัน `modelBytes` (app.js บรรทัด 28-38) เป็นทางเดียวที่แอปใช้ขอไฟล์โมเดล

```js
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
```

โค้ดเปิด cache ชื่อ `rasi-models-v1` (ค่าคงที่ `CACHE` บรรทัด 22) แล้วหาด้วย URL ถ้าเจอก็ใช้เลย ถ้าไม่เจอจะแสดงข้อความว่ากำลังดาวน์โหลด แล้ว `fetch` ถ้าสถานะไม่ใช่ 2xx จะโยน error ที่มี URL กับรหัสสถานะ ถ้าได้ไฟล์ก็เก็บสำเนา (`res.clone()`) ลง cache ก่อนอ่านเป็นไบต์ ส่วน `try/catch` ครอบการเปิด cache ไว้ ถ้าเปิดไม่ได้ `cache` เป็น `null` แอปก็ยังโหลดจากเครือข่ายต่อได้ เพียงแต่ไม่เก็บ

## เลือกตัวรัน WebGPU แล้วค่อย wasm

ฟังก์ชัน `session` (บรรทัด 40-51) สร้าง `InferenceSession` ของ onnxruntime-web

```js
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
```

`WANT` (บรรทัด 21) เป็น `webgpu` เมื่อเบราว์เซอร์มี `navigator.gpu` ไม่เช่นนั้นเป็น `wasm` และ `?ep=wasm` บังคับให้เป็น wasm ลำดับที่ลองจึงเป็น WebGPU ก่อน ถ้าสร้างหรือรัน warm-up ไม่ผ่านก็ตกไป wasm ถ้าทั้งสองล้มจึงโยน error

บรรทัด warm-up รันโมเดลหนึ่งครั้งด้วยเทนเซอร์ศูนย์ ตามคอมเมนต์ในโค้ด เพราะการรัน WebGPU ครั้งแรกต้อง compile shader ถ้าไม่ warm-up ภาระนี้จะตกกับการอ่านผังจริงครั้งแรก ขนาด `N` คือ 1024 สำหรับโมเดลหาผัง และ 640 สำหรับโมเดลอ่านตัวเลข (บรรทัด 54-55) และ warm-up ยังเป็นด่านทดสอบด้วย ถ้า WebGPU สร้าง session ได้แต่รันไม่ได้ ก็จะตกไป wasm ได้ทัน

## ตั้งค่า wasm สองบรรทัดแรก

```js
ort.env.wasm.numThreads = 1;               // threads need cross-origin isolation; one thread works on any static host
ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
```

บรรทัด 5 ตั้ง `numThreads = 1` เหตุผลอยู่ในคอมเมนต์ว่า thread ต้องใช้ cross-origin isolation การใช้ thread เดียวทำให้แอปรันได้บน static host ทั่วไป ซึ่ง GitHub Pages ก็เป็นหนึ่งในนั้น บรรทัด 6 ให้ `wasmPaths` เป็น URL เต็มของโฟลเดอร์ `vendor/` คำนวณจาก `location.href` คือโฟลเดอร์ที่เก็บไฟล์ `.wasm` ของ onnxruntime-web

## URL flags

บรรทัด 19-26 อ่าน query string ของหน้า

```js
const Q = new URLSearchParams(location.search);
const PREC = Q.get('fp32') !== null ? '' : '.fp16';          // ?fp32 = full-precision models (for comparison)
const WANT = Q.get('ep') || (navigator.gpu ? 'webgpu' : 'wasm'); // ?ep=wasm forces the CPU path
const CACHE = 'rasi-models-v1';
const MODEL = Q.get('model') === 'yolox' ? 'yolox' : 'yolo11';  // public default: YOLO11 (AGPL-3.0); yolox only on request
const FILE = MODEL === 'yolox' ? {page: 'yolox-page', glyph: 'yolox-glyph'} : {page: 'page', glyph: 'glyph'};
if (Q.get('page')) FILE.page = Q.get('page');      // test hooks: ?page=<stem>&glyph=<stem> load models/<stem>[.fp16].onnx
if (Q.get('glyph')) FILE.glyph = Q.get('glyph');
```

| flag | ผล |
|---|---|
| `?ep=wasm` | ข้าม WebGPU ใช้ wasm อย่างเดียว |
| `?fp32` | โหลดไฟล์ที่ไม่มี `.fp16` ในชื่อ (ความละเอียดเต็ม) |
| `?model=yolox` | ใช้ชื่อไฟล์ `yolox-page` และ `yolox-glyph` และใช้เส้นทางถอดผลแบบ YOLOX |
| `?page=<stem>&glyph=<stem>` | เปลี่ยนชื่อไฟล์เป็น `models/<stem>[.fp16].onnx` |

โค้ดเลือก `yolo11` เมื่อไม่มี `?model=yolox` ถ้าเปิดเว็บแล้วดูข้อความสถานะจะเห็น `YOLO11s` ซึ่งมาจากฟังก์ชัน `backend()` (บรรทัด 57)

## วัดความเร็วจริง

capture ต่อไปนี้รันสคริปต์วัดผ่าน ego-browser บนหน้าเว็บที่เผยแพร่ แต่ละแถวคือภาพหนึ่งภาพ รันสามครั้งต่อเนื่อง ตัวเลขเป็นมิลลิวินาทีของการอ่าน (ไม่รวมโหลดโมเดล)

```text
$ ego-browser nodejs < book/tools/measure.js
(default) | คนตัวอย่าง | runs 38, 36, 46 ms | YOLO11s · webgpu · fp16
(default) | ผังลายมือจากตำรา | runs 45, 48, 50 ms | YOLO11s · webgpu · fp16
(default) | ผังนวางศ์ | runs 43, 45, 37 ms | YOLO11s · webgpu · fp16
(default) | หน้าที่มี 3 ผัง | runs 151, 129, 139 ms | YOLO11s · webgpu · fp16
?ep=wasm | คนตัวอย่าง | runs 454, 450, 449 ms | YOLO11s · wasm · fp16
?ep=wasm | ผังลายมือจากตำรา | runs 451, 458, 455 ms | YOLO11s · wasm · fp16
?ep=wasm | ผังนวางศ์ | runs 456, 457, 453 ms | YOLO11s · wasm · fp16
?ep=wasm | หน้าที่มี 3 ผัง | runs 2518, 2527, 2459 ms | YOLO11s · wasm · fp16
?fp32 | คนตัวอย่าง | runs 22, 17, 15 ms | YOLO11s · webgpu · fp32
?fp32 | ผังลายมือจากตำรา | runs 25, 19, 22 ms | YOLO11s · webgpu · fp32
?fp32 | ผังนวางศ์ | runs 27, 23, 20 ms | YOLO11s · webgpu · fp32
?fp32 | หน้าที่มี 3 ผัง | runs 88, 76, 75 ms | YOLO11s · webgpu · fp32
Cache API rasi-models-v1: /rasi-web/models/page.fp16.onnx  /rasi-web/models/glyph.fp16.onnx  /rasi-web/models/page.onnx  /rasi-web/models/glyph.onnx
[19 "rasi-web book captures" ready: p1 "อ่านผังดวงจากรูป · rasi"]
(exit 0 · 29.9 s)
```

อ่านแบบตรงไปตรงมา

- WebGPU กับ fp16 อ่านผังเดียวใช้ราว 36-50 ms และหน้าที่มี 3 ผัง 129-151 ms
- wasm (CPU หนึ่ง thread) ผังเดียวราว 449-458 ms และหน้า 3 ผัง 2459-2527 ms จึงช้ากว่า WebGPU fp16 มากในชุดนี้
- WebGPU กับ fp32 เร็วกว่า fp16 บนเครื่องนี้ ผังเดียว 15-27 ms หน้า 3 ผัง 75-88 ms

ข้อที่สามอาจสวนความเข้าใจที่ว่า fp16 ควรเร็วกว่า ตัวเลขนี้บอกว่าบนเครื่องที่วัด fp32 เร็วกว่า ข้อดีของ fp16 ที่เห็นในหนังสือเล่มนี้คือขนาดไฟล์ลดครึ่งหนึ่ง (ราว 19 MB ต่อโมเดล เทียบกับราว 38 MB) ผลนี้มาจากเครื่องเดียว (Mac ชิป Apple เบราว์เซอร์ตระกูล Chrome) และไม่รวมเวลาดาวน์โหลดโมเดล เครื่องอื่นหรือการ์ดจอแบบอื่นอาจให้ลำดับต่างออกไป ถ้าสนใจให้รันซ้ำบนเครื่องตัวเองด้วย `?fp32`

แถว `Cache API` ในผลลัพธ์ลิสต์ไฟล์ใน cache ได้สี่ไฟล์ คือ fp16 สองไฟล์กับ fp32 สองไฟล์ ซึ่งสอดคล้องกับที่การวัดนี้รันทั้งสองโหมด

## ผังเดียวกันทุกเส้นทาง

ความเร็วไม่มีความหมายถ้าคำตอบเปลี่ยน capture นี้เทียบราศีที่อ่านได้จากสามเส้นทาง (WebGPU fp16, wasm fp16, WebGPU fp32) บนภาพเดียวกัน

```text
$ ego-browser nodejs < book/tools/same-signs.js
คนตัวอย่าง: same on webgpu-fp16, wasm-fp16, webgpu-fp32
  เมษ:๗๕ กรกฎ:๘ ตุลย์:๒ พิจิก:๖ ธนู:๔๑ มังกร:๐ กุมภ์:๓ มีน:ล
ผังลายมือจากตำรา: same on webgpu-fp16, wasm-fp16, webgpu-fp32
  เมษ:๙ สิงห์:๘๓๔ กันย์:๑๖๗ล ตุลย์:๕ ธนู:๒ กุมภ์:๐
ผังนวางศ์: same on webgpu-fp16, wasm-fp16, webgpu-fp32
  พฤษภ:๕ เมถุน:๒ สิงห์:๗ กันย์:๓๘ล ตุลย์:๙ ธนู:๔ มังกร:๖๑ มีน:๐
หน้าที่มี 3 ผัง: same on webgpu-fp16, wasm-fp16, webgpu-fp32
  เมษ:๗๕ กรกฎ:๘ ตุลย์:๒ พิจิก:๖ ธนู:๔๑ มังกร:๐ กุมภ์:๓ มีน:ล | เมษ:๙ สิงห์:๘๓๔ กันย์:๑๖๗ล ตุลย์:๕ ธนู:๒ กุมภ์:๐ | พฤษภ:๕ เมถุน:๒ สิงห์:๗ กันย์:๓๘ล ตุลย์:๙ ธนู:๔ มังกร:๖๑ มีน:๐
[19 "rasi-web book captures" ready: p1 "อ่านผังดวงจากรูป · rasi"]
(exit 0 · 8.7 s)
```

ทั้งสี่ภาพได้ชุดราศีเหมือนกันทุกเส้นทาง บรรทัดใต้ชื่อภาพคือราศีตามด้วยตัวเลขที่อ่านได้ในราศีนั้น ดังนั้นการเลือก wasm หรือ fp16 เพื่อประหยัดเครื่องกับเครือข่ายไม่ได้เปลี่ยนผลอ่านในชุดทดสอบนี้ ซึ่งมีแค่สามภาพกับหนึ่งหน้า

## ขนาดไฟล์บนเว็บที่เผยแพร่

```text
$ for p in '' app.js models/page.fp16.onnx models/glyph.fp16.onnx vendor/ort-wasm-simd-threaded.jsep.wasm models/yolox-page.fp16.onnx; do curl -s -o /dev/null -w "%{http_code} %{size_download} /rasi-web/$p\n" https://soul-brews-studio.github.io/rasi-web/$p; done
200 15247 /rasi-web/
200 19100 /rasi-web/app.js
200 19107357 /rasi-web/models/page.fp16.onnx
200 18984935 /rasi-web/models/glyph.fp16.onnx
200 29520971 /rasi-web/vendor/ort-wasm-simd-threaded.jsep.wasm
404 9379 /rasi-web/models/yolox-page.fp16.onnx
(exit 0 · 11.4 s)
```

หน้าเว็บ (`index.html`) 15 KB และ `app.js` 19 KB ส่วนโมเดล fp16 สองไฟล์รวม 19,107,357 กับ 18,984,935 ไบต์ ตรงกับที่หน้าเว็บบอกว่าราว 38 MB ไฟล์ runtime `ort-wasm-simd-threaded.jsep.wasm` ที่ WebGPU ใช้หนัก 29,520,971 ไบต์ ซึ่งไม่ได้อยู่ใน cache ของแอป (`modelBytes` เก็บเฉพาะไฟล์โมเดล) บรรทัดสุดท้ายคือ 404 เพราะเว็บที่เผยแพร่ไม่มีไฟล์ `yolox-page.fp16.onnx` ดังนั้นการเปิด `?model=yolox` บนเว็บนั้นจะเจอข้อความ error

![หน้าเว็บแสดงสถานะ อ่านไม่สำเร็จ: โหลด models/yolox-page.fp16.onnx ไม่ได้ (404) เมื่อเปิดด้วย model=yolox](images/s09-yolox-404.png)

ข้อความ `โหลด models/yolox-page.fp16.onnx ไม่ได้ (404)` ตรงกับ `throw new Error` ใน `modelBytes` และ `index.html` เติมคำนำหน้า `อ่านไม่สำเร็จ: ` ให้ (บรรทัด 141) เส้นทาง `?model=yolox` ยังอยู่ในโค้ดสำหรับคนที่นำไฟล์ของตัวเองมาวางเอง ดูบทที่ [9](09-run-your-own.md)

## จุดที่ควรจำ

- ครั้งแรกโหลดโมเดล fp16 สองไฟล์ ครั้งต่อไปอ่านจาก Cache API
- WebGPU มาก่อน wasm จะเป็นตัวสำรองเมื่อ WebGPU ใช้ไม่ได้
- ตัวเลขเวลาในบทนี้มาจากเครื่องเดียว ไม่รวมดาวน์โหลด และ fp32 เร็วกว่า fp16 บนเครื่องนั้น

![แผนภาพสี่ขั้นที่โมเดลมาถึงเบราว์เซอร์ คือ Cache API, fetch ครั้งแรกครั้งเดียว, สร้าง session กับ warm-up บน WebGPU และ wasm เมื่อ WebGPU ใช้ไม่ได้](images/g08b-session.png)
