"""
export_weights.py
-----------------
学習済み Keras モデル（mnist_mlp.keras）から重みを抽出し、
JavaScript でそのまま読み込める JSON 形式で保存する。

TensorFlow.js への依存なし。

出力: nn_weights.json
  {
    "layers": [
      { "name": "hidden1", "units": 128, "activation": "relu",
        "kernel": [[...] × 784], "bias": [...] },
      ...
    ]
  }
"""

import json
from pathlib import Path
from tensorflow import keras

MODEL_PATH  = Path("mnist_mlp.keras")
OUTPUT_PATH = Path("nn_weights.json")

print(f"モデルを読み込み中: {MODEL_PATH}")
model = keras.models.load_model(MODEL_PATH)
model.summary()

config = {"layers": []}

for layer in model.layers:
    weights = layer.get_weights()
    if not weights:
        continue  # Input 層など重みなし層はスキップ

    kernel, bias = weights  # Dense 層は必ず [kernel, bias]
    layer_cfg = layer.get_config()

    config["layers"].append({
        "name":       layer.name,
        "units":      int(layer_cfg["units"]),
        "activation": layer_cfg["activation"],
        "kernel":     kernel.tolist(),   # shape [in_dim, units]
        "bias":       bias.tolist(),     # shape [units]
    })
    print(f"  {layer.name}: kernel {kernel.shape}, bias {bias.shape}")

with open(OUTPUT_PATH, "w") as f:
    json.dump(config, f, separators=(",", ":"))  # compact JSON

size_kb = OUTPUT_PATH.stat().st_size / 1024
print(f"\n{OUTPUT_PATH} を保存しました（{size_kb:.1f} KB, {len(config['layers'])} 層）")
