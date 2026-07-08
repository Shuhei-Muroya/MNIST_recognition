"""
train_logistic.py
-----------------
MNIST データを用いて多項ロジスティック回帰を学習し、
JavaScript から推論できる JSON 形式でエクスポートする。

出力: logistic.json
  {
    "coef":      [[784個の係数] × 10クラス],  # shape (10, 784)
    "intercept": [10個のバイアス]             # shape (10,)
  }
"""

import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from tensorflow.keras.datasets import mnist  # データ取得だけに使用

# ── データ読み込み ──────────────────────────────────────────
print("MNIST データを読み込み中...")
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# 784 次元に展開 & 0-1 正規化
X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 784).astype("float32") / 255.0

print(f"訓練: {X_train.shape}  テスト: {X_test.shape}")

# ── モデル学習 ─────────────────────────────────────────────
print("ロジスティック回帰を学習中（数分かかる場合があります）...")
model = LogisticRegression(
    multi_class="multinomial",
    solver="lbfgs",
    max_iter=1000,
    C=0.1,            # 正則化（L2）
    random_state=42,
    verbose=1,
)
model.fit(X_train, y_train)

# ── テスト精度 ─────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nテスト精度: {acc:.4f}  ({acc * 100:.2f}%)")

# ── JSON エクスポート ───────────────────────────────────────
output = {
    "coef":      model.coef_.tolist(),       # shape (10, 784)
    "intercept": model.intercept_.tolist(),  # shape (10,)
}

with open("logistic.json", "w") as f:
    json.dump(output, f, separators=(",", ":"))  # compact

print(f"\nlogistic.json を保存しました")
print(f"  coef shape:      {model.coef_.shape}")
print(f"  intercept shape: {model.intercept_.shape}")
