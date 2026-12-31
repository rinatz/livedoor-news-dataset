"""livedoor ニュースコーパスの記事をカテゴリに分類するモデルを学習する"""

import keras
import MeCab
import numpy as np

import livedoor_news

(x_train, y_train), (x_test, y_test) = livedoor_news.load_data()
label_names = livedoor_news.get_label_names()

# 前処理: 文章を MeCab で単語に分け、長さを 1 にそろえた TF-IDF ベクトルにする
tagger = MeCab.Tagger("-Owakati")
vectorizer = keras.layers.TextVectorization(
    max_tokens=20000,
    standardize=None,
    split="whitespace",
    output_mode="tf_idf",
)
normalize = keras.layers.UnitNormalization()


def split_words(texts):
    """文章ごとに、単語を空白で区切った文字列にする"""
    return [tagger.parse(text) for text in texts]


def preprocess(texts):
    return normalize(vectorizer(split_words(texts)))


# 語彙と IDF は学習データだけから計算する
vectorizer.adapt(split_words(x_train))

# 学習中に繰り返さないように、前処理は先に済ませておく
train_vectors = preprocess(x_train)
test_vectors = preprocess(x_test)

# 学習
model = keras.Sequential([
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(len(label_names), activation="softmax"),
])
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(
    train_vectors,
    y_train,
    batch_size=32,
    epochs=10,
    validation_data=(test_vectors, y_test),
)

# 予測
text = "人工知能が進化して、社会や仕事に与える影響は計り知れません。"
prediction = model.predict(preprocess([text]))
print(f"予測されたカテゴリ: {label_names[np.argmax(prediction)]}")
