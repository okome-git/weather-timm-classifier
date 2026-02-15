# Weather classification with timm (Colab-ready)

This repo replaces Ultralytics YOLOv11 *classification* with a pure PyTorch + timm pipeline.

## Dataset format (ImageFolder)
```
data/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg   # optional (will split from train if missing)
  test/<class_name>/*.jpg  # optional
```

## Colab
Run `notebooks/weather_timm_colab.ipynb`.

## Outputs
- `outputs/best.pth`
- `outputs/metrics.json`
- `outputs/confusion_matrix_val.png` and `outputs/report_val.json`

## License note
`timm` is Apache-2.0, but **pretrained weights can have separate terms**.
If you have strict constraints, set `model.pretrained: false` in the config.
