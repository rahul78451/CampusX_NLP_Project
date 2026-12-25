import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from nlp_functions import (
    build_ngram_chart,
    classify_custom,
    detect_emotions,
    detect_overall_sentiment_avg,
    show_wordcloud,
    summarize_large_text,
)
from text_cleaner import clean_text, clean_text_spacy

st.set_page_config(page_title="Interactive text analysis", layout="wide")
st.title("INTERACTIVE TEXT ANALYSIS PLATFORM")
st.divider()

mode = st.sidebar.radio("Input mode", ["Text input", "CSV file"])
run_summary = st.sidebar.checkbox("Generate summary", value=True)


def run_analysis(raw_text, ngram_n=2, show_cleaned=False):
    cleaned = clean_text(raw_text)
    tokens = clean_text_spacy(cleaned)

    if show_cleaned:
        st.subheader("Cleaned and lemmatized text")
        st.write(" ".join(tokens) if tokens else "No meaningful tokens extracted.")
        st.divider()

    # Word cloud
    st.subheader("Word cloud")
    wc_fig = show_wordcloud(tokens)
    if wc_fig is not None:
        st.pyplot(wc_fig)
        plt.close(wc_fig)
    else:
        st.info("Not enough words to build a word cloud.")
    st.divider()

    # N-gram chart
    st.subheader("N-gram analysis")
    ngram_fig = build_ngram_chart(tokens, gram_n=ngram_n)
    if ngram_fig is not None:
        st.plotly_chart(ngram_fig)
    else:
        st.info(f"Not enough words to generate {ngram_n}-grams.")
    st.divider()

    # Emotion detection
    st.subheader("Emotion detection")
    with st.spinner("Detecting emotions..."):
        emotions_df = detect_emotions(raw_text)

    if emotions_df.empty:
        st.info("Could not detect emotions from the provided text.")
    else:
        top_row = emotions_df.loc[emotions_df["Score"].idxmax()]
        st.write(
            f"Predicted emotion: **{top_row['Emotion']}** "
            f"({top_row['Score'] * 100:.1f}% confidence)"
        )
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("Top 5 emotions")
            st.dataframe(emotions_df, hide_index=True)
        with col2:
            fig = px.bar(
                emotions_df,
                x="Emotion",
                y="Score",
                color="Emotion",
                text_auto=".3f",
                template="plotly_white",
                height=300,
            )
            st.plotly_chart(fig)
    st.divider()

    # Sentiment analysis
    st.subheader("Sentiment detection")
    with st.spinner("Analyzing sentiment..."):
        sentiment = detect_overall_sentiment_avg(raw_text)

    if "error" in sentiment:
        st.error(f"Sentiment analysis failed: {sentiment['error']}")
    else:
        st.write(f"Overall sentiment: **{sentiment['overall_sentiment']}**")
        sentiment_df = pd.DataFrame(
            list(sentiment["average_scores"].items()),
            columns=["Sentiment", "Score"],
        )
        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(sentiment_df, hide_index=True)
        with col2:
            fig = px.bar(
                sentiment_df,
                x="Sentiment",
                y="Score",
                color="Sentiment",
                text_auto=".3f",
                template="plotly_white",
                height=260,
            )
            st.plotly_chart(fig)
    st.divider()

    # Tone classification
    st.subheader("Tone of speech classification")
    with st.spinner("Classifying tone..."):
        tone = classify_custom(raw_text)

    if tone is None:
        st.info("Could not classify tone from the provided text.")
    else:
        top_cats = tone["all_categories"][:5]
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"Predicted: **{tone['predicted_category']}** "
                f"(score: {tone['score'] * 100:.1f}%)"
            )
            st.markdown("Top 5 categories")
            for label, score in top_cats:
                st.write(f"- {label}: {score * 100:.1f}%")
        with col2:
            tone_df = pd.DataFrame(top_cats, columns=["Category", "Score"])
            fig = px.bar(
                tone_df,
                x="Category",
                y="Score",
                color="Category",
                title="Top 5 predicted categories",
                text_auto=".3f",
                template="plotly_white",
                height=380,
            )
            st.plotly_chart(fig)
    st.divider()

    # Summary
    if run_summary:
        st.subheader("Summary")
        with st.spinner("Generating summary..."):
            summary = summarize_large_text(raw_text)
        st.write(summary)


if mode == "Text input":
    st.header("Input your text")
    text = st.text_area("Enter your text", height=160)
    ngram_n = st.selectbox("N-gram size", [2, 3], index=0)

    if st.button("Analyze"):
        if not text.strip():
            st.warning("Please enter some text first.")
        else:
            run_analysis(text, ngram_n=ngram_n, show_cleaned=False)

else:
    st.header("Upload your CSV file")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Could not read CSV file: {e}")
            st.stop()

        st.success("File uploaded successfully.")
        st.divider()

        st.header("Filtering options")
        filter_col = st.selectbox("Column to filter by", df.columns)
        unique_vals = df[filter_col].dropna().unique()
        selected_vals = st.multiselect(
            f"Select value(s) from '{filter_col}'",
            unique_vals,
        )
        text_col = st.selectbox("Column to analyze", df.columns)
        ngram_n = st.selectbox("N-gram size", [2, 3], index=1)

        if selected_vals:
            filtered = df[df[filter_col].isin(selected_vals)][text_col]
            st.subheader("Filtered data")
            st.dataframe(filtered)

            if st.button("Analyze filtered text"):
                combined_text = " ".join(filtered.dropna().astype(str)).strip()
                if not combined_text:
                    st.warning("No non-empty text found in the selected rows.")
                else:
                    st.divider()
                    run_analysis(combined_text, ngram_n=ngram_n, show_cleaned=True)

