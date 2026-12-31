# Livedoor ニュースコーパスを使った記事の分類

[Livedoor ニュースコーパス] を使って、記事のカテゴリを予測する機械学習モデルを作ります。

[uv] をインストールしてから、次のコマンドを実行してください。

```sh
# モデルを学習して model.keras に保存する
uv run train.py

# 保存したモデルで文章のカテゴリを予測する
uv run predict.py "人工知能が進化して、社会や仕事に与える影響は計り知れません。"

# 文章のカテゴリを推測する画面をブラウザで開く
uv run streamlit run app.py
```

- `livedoor_news.py`: コーパスをダウンロードして読み込みます。
- `train.py`: 記事を TF-IDF ベクトルに変換し、モデルを学習して保存します。
- `predict.py`: 保存したモデルを読み込み、文章のカテゴリを予測します。
- `app.py`: 保存したモデルを読み込み、文章のカテゴリと確率を画面に表示します。
- `tokenizer.py`: 文章を MeCab で単語に分けます。学習と予測の両方で使います。

```python
import livedoor_news

(x_train, y_train), (x_test, y_test) = livedoor_news.load_data()
label_names = livedoor_news.get_label_names()
```

[Livedoor ニュースコーパス]: http://www.rondhuit.com/download.html#ldcc
[uv]: https://docs.astral.sh/uv/
