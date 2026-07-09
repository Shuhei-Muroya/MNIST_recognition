"""
train_nn.py
-----------
MNIST データを用いて MLP（多層パーセプトロン）を学習し、
JavaScript 推論用の重みを JSON で保存する。
TensorFlow.js への依存なし。

出力:
  mnist_mlp.keras    ← Keras ネイティブ形式（再学習不要のバックアップ）
  nn_weights.json    ← JS 推論用（export_weights.py と同等）
  training_history.pdf
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # GUI 不要
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

# ── 設定 ───────────────────────────────────────────────────
HIDDEN_UNITS  = [128, 64]
EPOCHS        = 15
BATCH_SIZE    = 128
MODEL_PATH    = Path("mnist_mlp.keras")
WEIGHTS_PATH  = Path("nn_weights.json")
HISTORY_PATH  = Path("training_history.pdf")

print(f"TensorFlow: {tf.__version__}")

# ── データ読み込み ──────────────────────────────────────────
print("Loading MNIST...")
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

n_features = X_train.shape[1] * X_train.shape[2]   # 784
n_classes  = int(y_train.max()) + 1                  # 10

X_train = X_train.reshape(-1, n_features).astype("float32") / 255.0
X_test  = X_test.reshape(-1, n_features).astype("float32") / 255.0

y_train_cat = keras.utils.to_categorical(y_train, n_classes)
y_test_cat  = keras.utils.to_categorical(y_test,  n_classes)

print(f"Train: {X_train.shape}  Test: {X_test.shape}")

# ── モデル構築 ─────────────────────────────────────────────
layers = [keras.layers.Input(shape=(n_features,))]
for i, units in enumerate(HIDDEN_UNITS):
    layers.append(keras.layers.Dense(units, activation="relu", name=f"hidden{i+1}"))
layers.append(keras.layers.Dense(n_classes, activation="softmax", name="output"))

model = keras.Sequential(layers, name="mnist_mlp")
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ── 学習 ───────────────────────────────────────────────────
print("\nTraining...")
history = model.fit(
    X_train, y_train_cat,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    verbose=1,
)

# ── テスト精度 ─────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nTest accuracy: {acc:.4f}  ({acc * 100:.2f}%)")
print(f"Test loss:     {loss:.4f}")

# ── Keras 形式で保存 ───────────────────────────────────────
model.save(MODEL_PATH)
print(f"\nSaved: {MODEL_PATH}")

# ── JS 推論用 JSON に書き出し ──────────────────────────────
config = {"layers": []}
for layer in model.layers:
    weights = layer.get_weights()
    if not weights:
        continue
    kernel, bias = weights
    layer_cfg = layer.get_config()
    config["layers"].append({
        "name":       layer.name,
        "units":      int(layer_cfg["units"]),
        "activation": layer_cfg["activation"],
        "kernel":     kernel.tolist(),
        "bias":       bias.tolist(),
    })
    print(f"  {layer.name}: kernel {kernel.shape}, bias {bias.shape}")

with open(WEIGHTS_PATH, "w") as f:
    json.dump(config, f, separators=(",", ":"))

size_kb = WEIGHTS_PATH.stat().st_size / 1024
print(f"Saved: {WEIGHTS_PATH} ({size_kb:.1f} KB, {len(config['layers'])} layers)")

# ── 学習曲線を PDF 保存 ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

epochs_range = range(1, EPOCHS + 1)

axes[0].plot(epochs_range, history.history["accuracy"],     label="Train")
axes[0].plot(epochs_range, history.history["val_accuracy"], label="Val")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_range, history.history["loss"],     label="Train")
axes[1].plot(epochs_range, history.history["val_loss"], label="Val")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.suptitle(f"MLP Training History  (test acc={acc:.4f})", fontsize=12)
fig.tight_layout()
fig.savefig(HISTORY_PATH)
plt.close(fig)
print(f"Saved: {HISTORY_PATH}")
