"""livedoor ニュースコーパスの記事をカテゴリに分類するモデルを学習する"""

import keras
import MeCab
import numpy as np

import livedoor_news

VOCAB_SIZE = 20000
BATCH_SIZE = 32
EPOCHS = 10
SEED = 42


def split_words(texts):
    """文章ごとに、単語を空白で区切った文字列にする"""
    tagger = MeCab.Tagger("-Owakati")
    return [tagger.parse(text) for text in texts]


def build_vectorizer(texts):
    """texts から語彙と IDF を計算し、TF-IDF に変換する層を返す"""
    vectorizer = keras.layers.TextVectorization(
        max_tokens=VOCAB_SIZE,
        standardize=None,
        split="whitespace",
        output_mode="tf_idf",
    )
    vectorizer.adapt(split_words(texts))
    return vectorizer


def preprocess(texts, vectorizer):
    """文章を、長さを 1 にそろえた TF-IDF ベクトルにする"""
    return keras.layers.UnitNormalization()(vectorizer(split_words(texts)))


def train_model(train_vectors, train_labels, test_vectors, test_labels, num_classes):
    """新しいモデルを作って学習し、学習済みのモデルを返す"""
    # 同じ入力なら同じ結果になるように、乱数のシードを固定する
    keras.utils.set_random_seed(SEED)

    model = keras.Sequential([
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_vectors,
        train_labels,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(test_vectors, test_labels),
    )
    return model


def predict_labels(texts, vectorizer, model, label_names):
    """文章ごとに、予測したカテゴリ名を返す"""
    predictions = model.predict(preprocess(texts, vectorizer), verbose=0)
    return [label_names[index] for index in np.argmax(predictions, axis=-1)]


def main():
    (x_train, y_train), (x_test, y_test) = livedoor_news.load_data()
    label_names = livedoor_news.get_label_names()

    # 語彙と IDF は学習データだけから計算する
    vectorizer = build_vectorizer(x_train)

    # 学習中に繰り返さないように、前処理は先に済ませておく
    model = train_model(
        preprocess(x_train, vectorizer),
        y_train,
        preprocess(x_test, vectorizer),
        y_test,
        num_classes=len(label_names),
    )

    text = "人工知能が進化して、社会や仕事に与える影響は計り知れません。"
    [label] = predict_labels([text], vectorizer, model, label_names)
    print(f"予測されたカテゴリ: {label}")


if __name__ == "__main__":
    main()
