# models

The ONNX models are not in git yet.

- `yolox-page.fp16.onnx` / `yolox-glyph.fp16.onnx` (YOLOX-s, Apache-2.0 code, weights trained by us) will be added
  once they pass the leave-one-page-out test (69/69).
- The older YOLO11 models (`page*.onnx`, `glyph*.onnx`) were trained with Ultralytics YOLO11, which is AGPL-3.0 and
  says that covers trained weights, so they are NOT committed here. `?model=yolo11` only works where those files are
  placed locally.
