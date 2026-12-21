# models

Released under AGPL-3.0 only, like the rest of this repo.

| file | what | input |
|---|---|---|
| `page.onnx` / `page.fp16.onnx` | page detector: finds each chart circle on a page (1 class) | 1x3x1024x1024 |
| `glyph.onnx` / `glyph.fp16.onnx` | glyph detector: Thai digits ๐-๙, ล and the centre square (12 classes) | 1x3x640x640 |

- Architecture: Ultralytics YOLO11s (AGPL-3.0). Weights trained by us on synthetic charts (generated pages + a bank of
  handwritten glyphs cut from the source textbook), then exported to ONNX; fp16 versions keep fp32 inputs/outputs.
- Test: leave-one-page-out on 6 charts / 69 glyph placements; the final models read all 69.
- Only AGPL-3.0 models are published here. `?model=yolox` loads YOLOX-s models (`yolox-page*.onnx`, `yolox-glyph*.onnx`)
  if you place them in this folder yourself; they are not part of this repo.
