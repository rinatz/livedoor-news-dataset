"""文章のカテゴリを推測する画面を表示する"""

from pathlib import Path

import altair as alt
import keras
import pandas as pd
import streamlit as st

import livedoor_news
from predict import predict_probabilities


@st.cache_resource(show_spinner="モデルを読み込んでいます")
def load_classifier(model_path):
    """学習済みのモデルを読み込む"""
    return keras.saving.load_model(model_path)


def rank_categories(probabilities, label_names):
    """カテゴリ名と確率の組を、確率が高い順に並べて返す"""
    return sorted(
        zip(label_names, probabilities.tolist(), strict=True),
        key=lambda category: category[1],
        reverse=True,
    )


def build_chart(ranking, bar_color="#0f766e", text_color="#1f2a2a"):
    """カテゴリごとの確率を表す横棒グラフを返す"""
    data = pd.DataFrame(ranking, columns=["category", "probability"])
    base = alt.Chart(data).encode(
        x=alt.X("probability:Q", axis=None, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y(
            "category:N",
            # 順番を指定しないと、2回目以降の推測でも最初の並び順のまま表示される
            sort=[name for name, _ in ranking],
            title=None,
            axis=alt.Axis(labelLimit=200, labelFontSize=14, ticks=False, domain=False),
        ),
    )
    bars = base.mark_bar(cornerRadius=5, height=20, color=bar_color)
    values = base.mark_text(align="left", dx=6, fontSize=14, color=text_color).encode(
        text=alt.Text("probability:Q", format=".1%")
    )
    return (bars + values).properties(height=320)


def disable_submit_while_empty():
    """入力欄が空の間、フォームのボタンを押せないようにする"""
    # 入力中の文章はサーバーに届かず、disabled では入力してもボタンが有効にならないので、
    # ブラウザ側の CSS で切り替える
    st.html("""
        <style>
        [data-testid="stForm"]:has(textarea:placeholder-shown)
        [data-testid="stFormSubmitButton"] button {
            opacity: 0.4;
            pointer-events: none;
        }
        </style>
    """)


def show_form():
    """入力欄を表示し、ボタンが押されたら入力された文章を返す"""
    disable_submit_while_empty()
    with st.form("article"):
        st.subheader("記事の文章")
        text = st.text_area(
            "記事の文章",
            height=360,
            placeholder="ここに記事の文章を入力してください",
            required=True,
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            "カテゴリを推測する",
            type="primary",
            icon=":material/search:",
            width="stretch",
        )
    return text if submitted else None


def show_result(ranking):
    """推測したカテゴリと、カテゴリごとの確率を表示する"""
    name, probability = ranking[0]
    name_column, probability_column = st.columns([2, 1])
    name_column.metric("カテゴリ", name)
    probability_column.metric("確率", f"{probability:.1%}")
    st.altair_chart(build_chart(ranking), width="stretch")


def main(model_path="model.keras"):
    st.set_page_config(
        page_title="ニュース記事のカテゴリ分類",
        page_icon=":material/newspaper:",
        layout="wide",
    )
    label_names = livedoor_news.get_label_names()

    st.title("ニュース記事のカテゴリ分類")
    st.caption(
        "記事の文章を入力すると、livedoor ニュースの"
        f"{len(label_names)}カテゴリから近いものを推測します。"
    )

    if not Path(model_path).exists():
        st.error(
            "学習済みのモデルがありません。`uv run train.py` を実行してから、"
            "このページを再読み込みしてください。"
        )
        return
    classifier = load_classifier(model_path)

    form_column, result_column = st.columns(2, gap="large")
    with form_column:
        text = show_form()
    with result_column, st.container(border=True):
        st.subheader("推測したカテゴリ")
        if text:
            [probabilities] = predict_probabilities([text], classifier)
            show_result(rank_categories(probabilities, label_names))
        else:
            st.caption("文章を入力してボタンを押すと、ここに結果が表示されます。")


if __name__ == "__main__":
    main()
