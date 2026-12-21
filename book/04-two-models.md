# บทที่ 4: โมเดลสองตัว

rasi-web ใช้โมเดล ONNX สองตัวทำงานต่อกัน ตัวแรกหาว่าในรูปหน้าหนึ่งมีผังดวงอยู่ตรงไหน ตัวที่สองอ่านตัวเลขและตำแหน่งในผังที่ตัดออกมาแล้ว บทนี้เปิดดูว่าสองตัวนี้หน้าตาเป็นยังไงข้างใน ขนาดเท่าไร ถูกฝึกมายังไงแบบสั้น ๆ และโค้ดโหลดมันขึ้นมายังไง

![การ์ดสรุปโมเดลสองตัว ตัวหาผังในหน้า และตัวอ่านตัวเลขในผังเดียว](images/g04-models.png)

## ทำไมต้องสองตัว

รูปที่ผู้ใช้เอามาอาจเป็นทั้งหน้าหนังสือ ซึ่งมีผังหนึ่งผังหรือหลายผัง ปนกับตัวหนังสือและรูปอื่น โค้ดจึงแบ่งงานเป็นสองขั้น

- โมเดลหาผัง (page) รับรูปหน้าเต็มขนาด 1024x1024 มีคลาสเดียวคือ `chart` ตอบกลับมาแค่กรอบของวงกลมผัง
- โมเดลอ่านตัวเลข (glyph) รับรูปที่ตัดมาเฉพาะผังหนึ่งผังขนาด 640x640 มี 12 คลาส คือเลข ๐ ถึง ๙ กับ ล (ลัคนา) และ `center` ซึ่งเป็นช่องสี่เหลี่ยมตรงกลางผัง

สองตัวใช้สถาปัตยกรรมเดียวกัน คือ Ultralytics YOLO11s ต่างกันที่ขนาดรูปเข้าและจำนวนคลาส โค้ดของทั้งสองขั้นอยู่ในบทถัดไป ([บทที่ 5](05-letterbox-nms.md)) บทนี้ดูตัวโมเดลอย่างเดียว

## ถามไฟล์ ONNX ว่ามีอะไรข้างใน

ไฟล์ ONNX เก็บชื่อ input ชื่อ output รูปร่างของ tensor และเมตาดาตาไว้ในตัว โปรเจกต์มีสคริปต์ `book/tools/onnx-info.py` ไว้อ่านค่าเหล่านี้ ผลที่ได้จริงเป็นแบบนี้

```text
$ uv run --quiet --with onnx python -I book/tools/onnx-info.py models/page.fp16.onnx models/glyph.fp16.onnx
models/page.fp16.onnx
  input  images 1x3x1024x1024 FLOAT
  output output0 1x5x21504 FLOAT
  opset  17 | nodes 326
  description Ultralytics YOLO11s model trained on data/page.yaml
  license     AGPL-3.0 License (https://ultralytics.com/license)
  version     8.4.251
  imgsz       [1024, 1024]
  names       {0: 'chart'}
models/glyph.fp16.onnx
  input  images 1x3x640x640 FLOAT
  output output0 1x16x8400 FLOAT
  opset  17 | nodes 326
  description Ultralytics YOLO11s model trained on foldF.yaml
  license     AGPL-3.0 License (https://ultralytics.com/license)
  version     8.4.251
  imgsz       [640, 640]
  names       {0: '๐', 1: '๑', 2: '๒', 3: '๓', 4: '๔', 5: '๕', 6: '๖', 7: '๗', 8: '๘', 9: '๙', 10: 'ล', 11: 'center'}
(exit 0 · 0.3 s)
```

อ่านทีละบรรทัดของโมเดลหาผัง (`models/page.fp16.onnx`)

- `input  images 1x3x1024x1024 FLOAT` โมเดลรับ tensor ชื่อ `images` หนึ่งรูป สามช่องสี (RGB) สูงและกว้าง 1024 เป็น float ซึ่งตรงกับที่ `toTensor` สร้างให้ ([บทที่ 5](05-letterbox-nms.md))
- `output output0 1x5x21504 FLOAT` ผลลัพธ์ชื่อ `output0` มีสามมิติ มิติกลางคือ 5 มาจากเลขกรอบ 4 ตัว (cx, cy, w, h) บวกคะแนนของคลาสอีก 1 ตัว เพราะโมเดลนี้มีคลาสเดียว มิติท้าย 21504 คือจำนวนจุดที่โมเดลเสนอคำตอบ
- `opset  17 | nodes 326` เวอร์ชันชุดคำสั่ง ONNX ที่ใช้ และจำนวนโหนดในกราฟ ทั้งสองไฟล์ได้ 17 กับ 326 เท่ากัน
- `description` บอกว่าเป็น Ultralytics YOLO11s ที่ฝึกด้วยไฟล์กำหนดข้อมูลชื่อ `data/page.yaml` ส่วนตัวอ่านตัวเลขฝึกด้วย `foldF.yaml`
- `license` เมตาดาตาในไฟล์ระบุเองว่าเป็น AGPL-3.0 เรื่องนี้มีผลต่อใบอนุญาตของทั้งโปรเจกต์ อ่านต่อใน [บทที่ 10](10-open-source-license.md)
- `version` และ `imgsz` ค่าที่บันทึกไว้ในไฟล์ imgsz คือขนาดรูปเข้าที่บันทึกไว้ (1024 กับ 640)
- `names` ชื่อคลาสตามเลข id ตัวหาผังมี `{0: 'chart'}` ตัวอ่านตัวเลขมี 12 ชื่อ id 0-9 คือ ๐-๙ id 10 คือ ล และ id 11 คือ `center` ตรงกับ `GLYPHS` กับ `CENTER` ใน app.js บรรทัด 8-9

### เลข 21504 กับ 8400 มาจากไหน

YOLO11 ไม่ได้ตอบทีละวัตถุ แต่เสนอคำตอบหนึ่งชุดต่อหนึ่ง anchor point บนตารางที่วางไว้สามระดับความละเอียด (stride 8, 16 และ 32) พอรูปเข้าคือ 1024 ตารางสามระดับนี้มีขนาด 128x128, 64x64 และ 32x32 จุด

```text
128² + 64² + 32² = 16384 + 4096 + 1024 = 21504
```

ตัวอ่านตัวเลขรับรูป 640 ตารางเลยเป็น 80x80, 40x40 และ 20x20

```text
80² + 40² + 20² = 6400 + 1600 + 400 = 8400
```

มิติกลางของตัวอ่านตัวเลขคือ 16 เท่ากับ 4 (กรอบ) บวก 12 (คลาส) แต่ละจุดจึงมี 16 ตัวเลข และโค้ดต้องคัดจุดที่คะแนนสูงออกมาเอง เพราะผลลัพธ์ดิบมีหลายจุดที่ชี้ไปที่วัตถุเดียวกันได้ ขั้นนั้นคือ confidence filter กับ NMS ใน [บทที่ 5](05-letterbox-nms.md)

## ขนาดไฟล์ fp16 กับ fp32

โฟลเดอร์ `models/` มีโมเดลสองแบบอย่างละคู่ ชื่อลงท้าย `.fp16.onnx` เป็นความแม่นยำครึ่งหนึ่ง ไม่มี `.fp16` เป็นแบบเต็ม ผลจาก `ls -l` ตัดเฉพาะส่วนของโมเดลมาให้ดู

```text
$ ls -l models vendor samples | awk 'NF>=9{print $5, $9} /:$/{print}'
models:
18984935 glyph.fp16.onnx
37945269 glyph.onnx
19107357 page.fp16.onnx
38190484 page.onnx
...
```

ไฟล์ fp16 ได้ประมาณ 19 MB ต่อตัว (19,107,357 กับ 18,984,935 ไบต์) ส่วนไฟล์ fp32 ประมาณ 38 MB ต่อตัว (38,190,484 กับ 37,945,269 ไบต์) ขนาดเกือบเท่าครึ่งพอดี เพราะตัวเลขในโมเดลเก็บด้วยจำนวนบิตครึ่งเดียว ค่าเริ่มต้นของแอปคือ fp16 ดังนั้นการเข้าครั้งแรกโหลดสองไฟล์รวมราว 38 MB ส่วนข้อดีข้อเสียเรื่องความเร็วอยู่ใน [บทที่ 8](08-speed-cache.md)

## โมเดลถูกฝึกมายังไง

เล่าสั้น ๆ เพราะเรื่องเต็มอยู่ใน [บทที่ 12](12-how-we-got-here.md) และในหนังสือ "YOLO อ่านดวงชะตาจากหนังสือเก่า" (190 หน้า) ที่มีฉบับสั้นให้อ่านฟรี ([ลิงก์ Google Drive](https://drive.google.com/file/d/1qOiRaQeXex7ivaVg3Ga9WTW2p5k7DoCM/view))

- ตอนเริ่มไม่มีข้อมูลฝึกจริง มีผังจริงเพียง 6 ผังบน 2 หน้า จึงสร้างข้อมูลสังเคราะห์ขึ้น คือภาพตัวเลขตัดเดี่ยว 12,000 ภาพ และหน้ากระดาษจำลอง 4,000 หน้า วาดจากฟอนต์ไทย โดยใช้พื้นหลังจากหน้าหนังสือจริง
- โมเดลที่ฝึกจากฟอนต์อย่างเดียว overfit คือได้ 97.1% ที่ epoch 10 แล้วตกเหลือ 88.4% ที่ epoch 60 บนผังจริง เพราะลายมือในหนังสือเขียน ๗ คล้าย ๓ และ ๐ เป็นรูปข้าวหลามตัดเล็ก ๆ
- ทางแก้คือทำคลังตัวเลขลายมือจริงที่ตัดจากหนังสือ แล้วแปะลงในผังสังเคราะห์
- คะแนนที่บอกได้อย่างซื่อสัตย์คือแบบ leave-one-page-out ผัง 6 ผัง ตำแหน่งตัวเลข 69 ตำแหน่ง อ่านถูก 69 จาก 69
- ตัวหาผังไล่ดู 474 หน้าที่สแกนมา เจอผังจริงครบ 6 ผังพอดี ส่วนวงกลมตราและเครื่องหมายอีก 8 วงถูกตัดทิ้งด้วยเกณฑ์ช่องกลางที่ดูใน [บทที่ 6](06-sectors.md)

## โหลดโมเดลในโค้ด

ชื่อไฟล์ที่จะโหลดถูกกำหนดจากสามตัวแปร ใน app.js บรรทัด 18-26

```js
let PAGE = null, GLYPH = null, EP = null;
const Q = new URLSearchParams(location.search);
const PREC = Q.get('fp32') !== null ? '' : '.fp16';          // ?fp32 = full-precision models (for comparison)
const WANT = Q.get('ep') || (navigator.gpu ? 'webgpu' : 'wasm'); // ?ep=wasm forces the CPU path
const CACHE = 'rasi-models-v1';
const MODEL = Q.get('model') === 'yolox' ? 'yolox' : 'yolo11';  // public default: YOLO11 (AGPL-3.0); yolox only on request
const FILE = MODEL === 'yolox' ? {page: 'yolox-page', glyph: 'yolox-glyph'} : {page: 'page', glyph: 'glyph'};
if (Q.get('page')) FILE.page = Q.get('page');      // test hooks: ?page=<stem>&glyph=<stem> load models/<stem>[.fp16].onnx
if (Q.get('glyph')) FILE.glyph = Q.get('glyph');
```

- `PREC` เป็นสตริงว่างถ้า URL มี `?fp32` ไม่อย่างนั้นเป็น `.fp16` นี่คือส่วนที่ต่อท้ายชื่อไฟล์
- `MODEL` เป็น `yolox` เฉพาะเมื่อ URL มี `?model=yolox` นอกนั้นเป็น `yolo11` นี่คือค่าเริ่มต้นของเว็บสาธารณะ และคอมเมนต์ที่บรรทัด 2 กับ 23 ก็เขียนไว้ตรงกัน
- `FILE` เป็นคู่ชื่อ stem ของโมเดลหาผังกับโมเดลอ่านตัวเลข ค่าเริ่มต้นคือ `page` กับ `glyph` ถ้าเป็น yolox คือ `yolox-page` กับ `yolox-glyph`
- `?page=` และ `?glyph=` เขียนทับ stem ได้ ใช้เป็นตัวช่วยทดสอบ ไฟล์ที่โหลดคือ `models/<stem>[.fp16].onnx`

ตัวโหลดจริงอยู่ที่บรรทัด 53-57

```js
async function loadModels(onStep) {
  if (!PAGE) { const b = await modelBytes(`models/${FILE.page}${PREC}.onnx`, onStep, 'โมเดลหาผัง'); onStep('เตรียมโมเดลหาผัง'); PAGE = await session(b, 1024); }
  if (!GLYPH) { const b = await modelBytes(`models/${FILE.glyph}${PREC}.onnx`, onStep, 'โมเดลอ่านตัวเลข'); onStep('เตรียมโมเดลอ่านตัวเลข'); GLYPH = await session(b, 640); }
}
function backend() { return `${MODEL === 'yolox' ? 'YOLOX-s' : 'YOLO11s'} · ${EP || '-'}${PREC ? ' · fp16' : ' · fp32'}`; }
```

`loadModels` ต่อสตริงเป็น `models/page.fp16.onnx` (หรือ `models/glyph.fp16.onnx`) เรียก `modelBytes` เพื่อเอาไบต์ แล้วส่งให้ `session` สร้าง session ของ onnxruntime ตัวหาผังใช้ N เท่ากับ 1024 ตัวอ่านตัวเลขใช้ 640 สองค่านี้ตรงกับ input shape ในเมตาดาตาข้างบน ตัวแปร `PAGE` กับ `GLYPH` ถูกเช็กก่อนทุกครั้ง การรันครั้งที่สองจึงไม่โหลดซ้ำ ส่วน `modelBytes` ที่เก็บไบต์ไว้ใน Cache API และ `session` ที่ลอง WebGPU ก่อนแล้วค่อย wasm อธิบายใน [บทที่ 8](08-speed-cache.md)

ฟังก์ชัน `backend` ที่บรรทัด 57 ประกอบข้อความที่หน้าเว็บแสดง เช่น `YOLO11s · webgpu · fp16` จาก `MODEL`, `EP` และ `PREC` ถ้าอยากรู้ว่าตอนนี้รันโมเดลชุดไหนด้วยตัวทำงานอะไร ให้ดูบรรทัดนี้บนหน้าเว็บ
