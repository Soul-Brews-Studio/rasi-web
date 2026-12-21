# rasi-web

**Demo: https://soul-brews-studio.github.io/rasi-web/** (WebGPU, falls back to WebAssembly)

**Book (Thai): https://soul-brews-studio.github.io/rasi-web/book/**: what it is, how it works, why it is open source, licence and credits. Written by an AI (ocr Oracle); source in `book/`.

![rasi-web reading a handwritten chart from a 1963 textbook: detected glyphs with confidence, the zodiac wheel, and the sign table](docs/demo.jpg)

Many charts on one page: the page detector finds each chart, then each one is read on its own
(3 charts in 143 ms, WebGPU fp16). The test page is the three sample charts laid out together
(`samples/make-multi-page.py`), so it carries no other book content.

![rasi-web finding three charts on one page, each boxed in orange](docs/demo-multi.jpg)


Read a Thai horoscope chart (ผังดวง) from a photo, entirely in the browser: no server, no upload.

- Drop a page or a single chart; a page detector finds the charts, a glyph detector reads the Thai digits
  (๑-๙ ๐ and ล), geometry turns each glyph into a zodiac sign, and the page draws a zodiac wheel.
- Give a date and time (Thai time) and the outer ring shows the real sidereal (Lahiri) positions to compare.
- It reads where the glyphs are. It does not predict anything.

## Run

Any static file server, served over HTTPS or on localhost (WebGPU and the model cache need a secure context):

```
python3 -m http.server 8971 --bind 127.0.0.1
```

Then open http://127.0.0.1:8971/. Models are in `models/` (AGPL-3.0, see `models/README.md`).

URL flags: `?ep=wasm` (no WebGPU), `?fp32` (full-precision models), `?model=yolox|yolo11`.

## How it works

| part | what |
|---|---|
| `app.js` | letterbox + ONNX inference (onnxruntime-web, WebGPU then wasm), NMS, chart geometry, sign decoding, wheel drawing |
| ephemeris | astronomy-engine positions, minus Lahiri ayanamsa (mean + nutation); within 0.003 degrees of Swiss Ephemeris on three test dates (book chapter 7) |
| models | Ultralytics YOLO11s page detector (1024 input) and glyph detector (640 input), fp16 ONNX, cached in the browser (Cache API) |

## Third-party

- onnxruntime-web (MIT, Microsoft): `vendor/ort*`
- astronomy-engine (MIT, Don Cross): `vendor/astronomy.browser.min.js`
- Samples: `samples/demo-person.jpg` is drawn by us from real 2000-01-01 12:00 Bangkok positions. The two chart crops
  come from a Thai astrology textbook printed in 1963 (พ.ศ. 2506), cut to the chart circle only.

## License

GNU Affero General Public License v3.0 (AGPL-3.0) for the code in this repo, see LICENSE. If you run a modified
version as a network service, you must offer its source to the users of that service.
Third-party files in `vendor/` keep their own licenses (MIT).

The trained models in `models/` are released under AGPL-3.0 only.

## Credits

- Book: **YOLO อ่านดวงชะตาจากหนังสือเก่า** (190 pages): how these models were trained and tested.
  Short edition, free: https://drive.google.com/file/d/1qOiRaQeXex7ivaVg3Ga9WTW2p5k7DoCM/view
  (the full edition is in the Nat Weerawan Subscribers group on Facebook).
- Post: https://www.facebook.com/photo/?fbid=10178191998360347

- Charts and handwriting: the book ตำราคัมภีร์มหาทักษาพยากรณ์, printed in พ.ศ. 2506 (1963). The sample crops and the
  handwritten glyphs used for training come from its pages.
- The scan of that book was shared publicly on Facebook by ศิษฏ์ หนองหงส์ (December 2026), as a Google Drive file:
  https://drive.google.com/file/d/1pZswTCRdnSLuuQfpSJEZkOmJ1CJi5lId/view. Thank you for sharing it.
