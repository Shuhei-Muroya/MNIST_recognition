# MNIST 手書き数字認識デモ

ブラウザ上でマウス（またはタッチ）を使って数字を描き、
**多層パーセプトロン（MLP）** と **多項ロジスティック回帰** の 2 モデルで
リアルタイムに判別するデモアプリです。

TensorFlow.js 不要 — 推論は純粋な JavaScript で実装しています。

---

## ディレクトリ構成

```
mnist_demo/
├── train_logistic.py      # ロジスティック回帰の学習スクリプト
├── train_nn.py            # ニューラルネットワークの学習スクリプト
├── export_weights.py      # Keras モデルから重みを JSON へ書き出す
├── logistic.json          # ★ 学習後に生成される（LR 係数）
├── nn_weights.json        # ★ export_weights.py 実行後に生成される（MLP 重み）
├── mnist_mlp.keras        # ★ 学習後に生成される（Keras モデル本体）
├── index.html             # メインページ
├── style.css              # スタイルシート
└── script.js              # 推論ロジック（JavaScript）
```

★ の付いたファイルは Python スクリプトを実行すると生成されます。

---

## 必要な Python ライブラリ

```bash
pip install tensorflow scikit-learn
```

| ライブラリ | 用途 |
|---|---|
| tensorflow | Keras による MLP 学習・MNIST データ取得 |
| scikit-learn | ロジスティック回帰の学習 |

---

## Step 1: ロジスティック回帰の学習

```bash
cd mnist_demo
python train_logistic.py
```

完了すると `logistic.json` が生成されます。
テスト精度の目安: **約 92.6%**

---

## Step 2: ニューラルネットワークの学習

```bash
python train_nn.py
```

完了すると `mnist_mlp.keras` と `training_history.pdf` が生成されます。
テスト精度の目安: **約 97.4%**

---

## Step 3: NN 重みを JSON へ書き出す

```bash
python export_weights.py
```

完了すると `nn_weights.json` が生成されます。
TensorFlow.js への変換は不要です。

---

## Step 4: デモの実行

**`index.html` をダブルクリックでは動きません。**
ブラウザのセキュリティ制約（CORS）により、ローカルサーバー経由で開く必要があります。

```bash
cd mnist_demo
python -m http.server 8000
```

ブラウザで http://localhost:8000 を開いてください。

---

## 使い方

1. ブラウザでデモページを開く
2. キャンバスにマウス（またはタッチ）で数字を描く
3. 「判別する」ボタンをクリック
4. MLP とロジスティック回帰それぞれの予測結果と確率分布が表示される
5. 「消去」で描き直せる

---

## 前処理の仕組み（JavaScript）

キャンバス画像は以下のように MNIST 形式へ変換されます:

1. **バウンディングボックス検出** — 描画済みピクセルの矩形範囲を取得
2. **パディング & 正方形クロップ** — 余白を加え、縦横の長辺に合わせる
3. **28×28 へリサイズ** — オフスクリーン Canvas で縮小
4. **反転** — 白背景・黒ストローク → 黒背景・白字（MNIST 形式）
5. **正規化** — ピクセル値を 0〜1 にスケール

---

## 推論の仕組み

### NN（純 JavaScript MLP フォワードパス）

`nn_weights.json` に保存された各層の `kernel`・`bias` を使い、
JavaScript で行列積 → ReLU → Softmax を手計算します。TF.js は不要です。

```
for each layer:
    out_j = Σ_i (x_i * kernel[i][j]) + bias[j]
    apply relu (hidden) or softmax (output)
```

### ロジスティック回帰（純 JavaScript）

```
z_c = W_c · x + b_c       （c = 0, 1, ..., 9）
p_c = exp(z_c) / Σ exp(z_j)  （Softmax）
```

係数 `W`（10×784）と切片 `b`（10）は `logistic.json` から読み込みます。
