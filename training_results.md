# 学習結果メモ

## ニューラルネットワーク（MLP）

- アーキテクチャ: Input(784) → Dense(128, relu) → Dense(64, relu) → Dense(10, softmax)
- エポック数: 15 / バッチサイズ: 128
- テスト精度: **0.9742（97.42%）**
- テスト損失: 0.1117
- 出力ファイル: `mnist_mlp.keras`, `training_history.pdf`, `mnist_savedmodel/`
- TF.js 変換: `tensorflowjs_converter --input_format=tf_saved_model mnist_savedmodel .`

---

## 多項ロジスティック回帰

- 訓練データ: (60000, 784)
- テストデータ: (10000, 784)
- テスト精度: **0.9259（92.59%）**
- 出力ファイル: `logistic.json`
  - `coef` shape: (10, 784)
  - `intercept` shape: (10,)
