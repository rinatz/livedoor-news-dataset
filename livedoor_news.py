"""livedoor ニュースコーパスを読み込む"""

from pathlib import Path

import keras
import numpy as np

URL = "https://www.rondhuit.com/download/ldcc-20140209.tar.gz"
SHA256 = "b17606ed8c670013a3809100a9e6104701baab62cc019abc262111bd2acf1063"

LABEL_NAMES = {
    "dokujo-tsushin": "独女通信",
    "it-life-hack": "ITライフハック",
    "kaden-channel": "家電チャンネル",
    "livedoor-homme": "livedoor HOMME",
    "movie-enter": "MOVIE ENTER",
    "peachy": "Peachy",
    "smax": "エスマックス",
    "sports-watch": "Sports Watch",
    "topic-news": "トピックニュース",
}


def load_data(test_split=0.2, seed=42):
    """記事の文章とラベルを (x_train, y_train), (x_test, y_test) の形で返す

    初回だけコーパスをダウンロードし、2回目以降は ~/.keras/datasets のデータを使う。
    x は文章の配列、y は get_label_names() の番号の配列になる。
    """
    extracted_dir = keras.utils.get_file(
        "ldcc-20140209", origin=URL, file_hash=SHA256, extract=True
    )

    texts, labels = [], []
    for label, dir_name in enumerate(LABEL_NAMES):
        article_dir = Path(extracted_dir, "text", dir_name)
        # LICENSE.txt は記事ではないので、フォルダ名で始まるファイルだけを読む
        for path in sorted(article_dir.glob(f"{dir_name}-*.txt")):
            texts.append(path.read_text(encoding="utf-8"))
            labels.append(label)

    # 記事はカテゴリ順に並んでいるので、シャッフルしてから分ける
    indices = np.random.default_rng(seed).permutation(len(texts))
    x = np.array(texts, dtype=object)[indices]
    y = np.array(labels)[indices]

    split = int(len(x) * (1 - test_split))
    return (x[:split], y[:split]), (x[split:], y[split:])


def get_label_names():
    """ラベルの番号に対応するカテゴリ名を返す"""
    return tuple(LABEL_NAMES.values())
