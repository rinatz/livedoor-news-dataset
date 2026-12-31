"""文章を単語に分ける"""

import MeCab


def split_words(texts):
    """文章ごとに、単語を空白で区切った文字列にする"""
    tagger = MeCab.Tagger("-Owakati")
    return [tagger.parse(text) for text in texts]
