"""
train_nn.py
-----------
MNIST データを用いて MLP（多層パーセプトロン）を学習し、
TensorFlow.js 形式でエクスポートする。

アーキテクチャ:
  Input(784) → Dense(128, relu) → Dense(64, relu) → Dense(10, softmax)

出力:
  mnist_mlp.keras  ← Keras ネイティブ形式（バックアップ）
  model.json       ← TF.js 用アーキテクチャ
  *.bin            ← TF.js 用重みファイル
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

print(f"TensorFlow バージョン: {tf.__version__}")

# ── データ読み込み ──────────────────────────────────────────
print("MNIST データを読み込み中...")
(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

# 784 次元に展開 & 0-1 正規化
X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 784).astype("float32") / 255.0

# ラベルを one-hot エンコーディング
y_train_cat = keras.utils.to_categorical(y_train, 10)
y_test_cat  = keras.utils.to_categorical(y_test,  10)

print(f"訓練: {X_train.shape}  テスト: {X_test.shape}")

# ── モデル構築 ─────────────────────────────────────────────
model = keras.Sequential(
    [
        keras.layers.Input(shape=(784,)),
        keras.layers.Dense(128, activation="relu",    name="hidden1"),
        keras.layers.Dense(64,  activation="relu",    name="hidden2"),
        keras.layers.Dense(10,  activation="softmax", name="output"),
    ],
    name="mnist_mlp",
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ── 学習 ───────────────────────────────────────────────────
print("\nニューラルネットワークを学習中...")
history = model.fit(
    X_train, y_train_cat,
    epochs=15,
    batch_size=128,
    validation_split=0.1,
    verbose=1,
)

# ── テスト精度 ─────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nテスト精度: {acc:.4f}  ({acc * 100:.2f}%)")
print(f"テスト損失: {loss:.4f}")

# ── Keras 形式で保存（バックアップ）───────────────────────
model.save("mnist_mlp.keras")
print("\nmnist_mlp.keras を保存しました")

# ── TensorFlow.js 形式へ変換 ───────────────────────────────
try:
    import tensorflowjs as tfjs
    tfjs.converters.save_keras_model(model, ".")
    print("model.json / *.bin を保存しました（TF.js 形式）")

except ImportError:
    print(
        "\ntensorflowjs がインストールされていません。\n"
        "以下のコマンドで手動変換してください:\n\n"
        "  pip install tensorflowjs\n"
        "  tensorflowjs_converter --input_format=keras mnist_mlp.keras .\n"
    )
