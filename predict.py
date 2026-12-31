"""学習済みのモデルを使って、文章のカテゴリを予測する"""

import argparse

import keras
import numpy as np

import livedoor_news
from tokenizer import split_words


def predict_probabilities(texts, classifier):
    """文章ごとに、カテゴリごとの確率を番号順に並べた配列を返す"""
    # Keras の predict() は文字列型の配列を受け取れないので、object 型にする
    words = np.array(split_words(texts), dtype=object)
    return classifier.predict(words, verbose=0)


def predict_labels(texts, classifier, label_names):
    """文章ごとに、予測したカテゴリ名を返す"""
    probabilities = predict_probabilities(texts, classifier)
    return [label_names[index] for index in np.argmax(probabilities, axis=-1)]


def main(model_path="model.keras"):
    parser = argparse.ArgumentParser(description="文章のカテゴリを予測する")
    parser.add_argument("text", help="カテゴリを予測する文章")
    args = parser.parse_args()

    classifier = keras.saving.load_model(model_path)
    [label] = predict_labels([args.text], classifier, livedoor_news.get_label_names())
    print(label)


if __name__ == "__main__":
    main()
