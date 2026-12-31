# Livedoor ニュースコーパスを使った記事の分類

[Livedoor ニュースコーパス] を使って、記事のカテゴリを予測する機械学習モデルを作ります。

[uv] をインストールしてから、次のコマンドを実行してください。コーパスのダウンロード、前処理、学習、予測までを順に行います。

```sh
uv run train.py
```

- `livedoor_news.py`: コーパスをダウンロードして読み込みます。`keras.datasets` と似た形で使えます。
- `train.py`: 記事を TF-IDF ベクトルに変換し、モデルを学習します。

```python
import livedoor_news

(x_train, y_train), (x_test, y_test) = livedoor_news.load_data()
label_names = livedoor_news.get_label_names()
```

[Livedoor ニュースコーパス]: http://www.rondhuit.com/download.html#ldcc
[uv]: https://docs.astral.sh/uv/
