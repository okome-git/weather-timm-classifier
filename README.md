# Weather TIMM Classifier

`timm` ベースの画像分類パイプラインで、空画像の天気クラス分類を行うリポジトリです。  
Ultralytics 依存を使わず、**PyTorch + timm** で学習・評価・推論を一通り実行できます。

## 特徴

- `ImageFolder` 形式のデータセットにそのまま対応
- `val/` が無い場合は `train/` から自動分割（設定でON/OFF可）
- クラス不均衡に配慮した `WeightedRandomSampler` を使用
- `best.pth`、評価レポート、混同行列画像を保存
- Colab ノートブック付き（`notebooks/weather_timm_colab.ipynb`）

## ディレクトリ構成

```text
weather-timm-classifier/
├─ configs/default.yaml
├─ src/weather_timm/
│  ├─ train.py
│  ├─ eval.py
│  └─ predict.py
├─ notebooks/weather_timm_colab.ipynb
└─ data/
   ├─ train/<class_name>/*.jpg
   ├─ val/<class_name>/*.jpg      # 任意（無ければ train から分割可能）
   └─ test/<class_name>/*.jpg     # 任意
```

## セットアップ

### 1. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 2. データ配置

`data/` 配下を `torchvision.datasets.ImageFolder` 形式で配置します。

```text
data/
  train/
    sunny/
    cloudy/
    rainy/
  val/        # 任意
  test/       # 任意
```

## 使い方

> 以下の例では、リポジトリ直下で実行し、`PYTHONPATH=src` を付けています。

### 学習

```bash
PYTHONPATH=src python -m weather_timm.train --config configs/default.yaml
```

### 評価（val）

```bash
PYTHONPATH=src python -m weather_timm.eval \
  --config configs/default.yaml \
  --weights outputs/best.pth \
  --split val
```

### 評価（test）

```bash
PYTHONPATH=src python -m weather_timm.eval \
  --config configs/default.yaml \
  --weights outputs/best.pth \
  --split test
```

### 1枚推論

```bash
PYTHONPATH=src python -m weather_timm.predict \
  --weights outputs/best.pth \
  --image path/to/image.jpg \
  --topk 3 \
  --unknown_threshold 0.0
```

## 設定ファイル（`configs/default.yaml`）

主な調整ポイント：

- `model.name`: timm のモデル名（例: `convnext_tiny`）
- `model.pretrained`: 事前学習重みの利用有無
- `model.img_size`: 入力画像サイズ
- `train.epochs`, `train.batch_size`, `train.lr`
- `train.save_best_metric`: ベスト重みの選定指標（例: `macro_f1`）
- `data.make_val_split_if_missing`: `val/` 不在時の自動分割
- `augment.*`: AutoAugment / Random Erasing / crop scale など

## 出力物

学習・評価後に `output_dir`（既定: `outputs/`）へ以下を保存します。

- `best.pth`: ベストモデル重み
- `metrics.json`: 検証指標
- `history.json`: 学習履歴
- `report_val.json` / `report_test.json`: 分類レポート
- `confusion_matrix_val.png` / `confusion_matrix_test.png`: 混同行列

## Colab で試す

`notebooks/weather_timm_colab.ipynb` を開いて順に実行してください。

## ライセンス・重みに関する注意

`timm` 本体は Apache-2.0 ですが、**各 pretrained weight は個別ライセンス条件**を持つ場合があります。  
ライセンス制約がある場合は `model.pretrained: false` の設定を検討してください。
