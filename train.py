"""livedoor ニュースコーパスの記事をカテゴリに分類するモデルを学習する"""

import keras
import MeCab
import numpy as np

import livedoor_news


def split_words(texts):
    """文章ごとに、単語を空白で区切った文字列にする"""
    tagger = MeCab.Tagger("-Owakati")
    return [tagger.parse(text) for text in texts]


def build_vectorizer(texts, vocab_size=20000):
    """texts から語彙と IDF を計算し、TF-IDF に変換する層を返す"""
    vectorizer = keras.layers.TextVectorization(
        max_tokens=vocab_size,
        standardize=None,
        split="whitespace",
        output_mode="tf_idf",
    )
    vectorizer.adapt(split_words(texts))
    return vectorizer


def preprocess(texts, vectorizer):
    """文章を正規化した TF-IDF ベクトルにする"""
    # 長い記事ほど値が大きくなるので、正規化して記事の長さの影響を抑える
    return keras.layers.UnitNormalization()(vectorizer(split_words(texts)))


def train_model(
    train_vectors,
    train_labels,
    test_vectors,
    test_labels,
    num_classes,
    batch_size=32,
    epochs=10,
    seed=42,
):
    """モデルを学習して返す"""
    keras.utils.set_random_seed(seed)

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
        batch_size=batch_size,
        epochs=epochs,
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

    # テストデータの情報が学習に混ざらないように、学習データだけを使う
    vectorizer = build_vectorizer(x_train)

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
