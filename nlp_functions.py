from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from nltk.util import ngrams
from wordcloud import WordCloud

from text_cleaner import get_spacy_model

EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"
ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
SUMMARY_MODEL = "facebook/bart-large-cnn"

TONE_LABELS = [
    "factual",
    "opinion",
    "question",
    "command",
    "emotion",
    "personal experience",
    "suggestion",
    "story",
    "prediction",
    "warning",
    "instruction",
    "definition",
    "narrative",
    "news",
    "argument",
]

SENTIMENT_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive",
}


# Lazy-load and cache transformer pipelines so app startup stays fast
@st.cache_resource(show_spinner="Loading emotion model...")
def get_emotion_classifier():
    from transformers import pipeline

    return pipeline(
        "text-classification",
        model=EMOTION_MODEL,
        tokenizer=EMOTION_MODEL,
        top_k=None,
    )


@st.cache_resource(show_spinner="Loading sentiment model...")
def get_sentiment_classifier():
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model=SENTIMENT_MODEL,
        tokenizer=SENTIMENT_MODEL,
        top_k=None,
    )


@st.cache_resource(show_spinner="Loading classification model...")
def get_zero_shot_classifier():
    from transformers import pipeline

    return pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL)


@st.cache_resource(show_spinner="Loading summarization model...")
def get_summarizer():
    from transformers import pipeline

    return pipeline("summarization", model=SUMMARY_MODEL)


def show_wordcloud(tokens):
    if isinstance(tokens, str):
        text = tokens.strip()
    else:
        text = " ".join(t for t in tokens if t and t.strip())

    if not text:
        return None

    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0)
    return fig


def build_ngram_chart(tokens, gram_n=2, top_n=15):
    if not tokens or len(tokens) < gram_n:
        return None

    ngram_counts = Counter(ngrams(tokens, gram_n)).most_common(top_n)
    if not ngram_counts:
        return None

    labels = [" ".join(item) for item, _ in ngram_counts]
    counts = [count for _, count in ngram_counts]

    names = {1: "Unigrams", 2: "Bigrams", 3: "Trigrams"}
    title_name = names.get(gram_n, f"{gram_n}-grams")

    fig = go.Figure(
        data=[go.Bar(x=labels, y=counts, text=counts, textposition="outside")]
    )
    fig.update_layout(
        height=450,
        title=f"Top {len(labels)} {title_name}",
        xaxis_title="Phrase",
        yaxis_title="Frequency",
        template="plotly_white",
    )
    return fig


def split_into_chunks_spacy(text, max_length=500):
    if not text or not text.strip():
        return []

    nlp = get_spacy_model()
    doc = nlp(text)
    chunks = []
    current_chunk = ""

    for sent in doc.sents:
        sentence = sent.text.strip()
        if not sentence:
            continue

        # Break up single sentences longer than max_length so models don't choke
        if len(sentence) > max_length:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""
            words = sentence.split()
            part = ""
            for word in words:
                if len(part) + len(word) + 1 <= max_length:
                    part = f"{part} {word}".strip()
                else:
                    if part:
                        chunks.append(part)
                    part = word
            if part:
                chunks.append(part)
            continue

        if len(current_chunk) + len(sentence) + 1 <= max_length:
            current_chunk = f"{current_chunk} {sentence}".strip()
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def detect_emotions(text):
    chunks = split_into_chunks_spacy(text)
    if not chunks:
        return pd.DataFrame(columns=["Emotion", "Score"])

    classifier = get_emotion_classifier()
    emotion_totals = defaultdict(float)
    emotion_counts = defaultdict(int)

    for chunk in chunks:
        results = classifier(chunk, truncation=True)[0]
        for res in results:
            label = res["label"]
            emotion_totals[label] += res["score"]
            emotion_counts[label] += 1

    averages = {
        label: emotion_totals[label] / emotion_counts[label]
        for label in emotion_totals
    }
    top_5 = sorted(averages.items(), key=lambda x: x[1], reverse=True)[:5]
    return pd.DataFrame(top_5, columns=["Emotion", "Score"])


def detect_overall_sentiment_avg(text):
    try:
        chunks = split_into_chunks_spacy(text)
        if not chunks:
            return {"error": "No valid text to analyze."}

        classifier = get_sentiment_classifier()
        score_total = {"Negative": 0.0, "Neutral": 0.0, "Positive": 0.0}

        for chunk in chunks:
            results = classifier(chunk, truncation=True)[0]
            for res in results:
                label = SENTIMENT_MAP[res["label"]]
                score_total[label] += res["score"]

        avg_scores = {
            label: total / len(chunks) for label, total in score_total.items()
        }
        overall = max(avg_scores, key=avg_scores.get)
        return {
            "overall_sentiment": overall,
            "average_scores": avg_scores,
        }
    except Exception as e:
        return {"error": str(e)}


def classify_custom(text):
    if not text or not text.strip():
        return None

    classifier = get_zero_shot_classifier()
    result = classifier(text, candidate_labels=TONE_LABELS, truncation=True)
    return {
        "text": text,
        "predicted_category": result["labels"][0],
        "score": result["scores"][0],
        "all_categories": list(zip(result["labels"], result["scores"])),
    }


def summarize_large_text(text):
    cleaned = text.strip()
    if not cleaned:
        return "No text provided to summarize."

    word_count = len(cleaned.split())
    if word_count < 30:
        return cleaned

    summarizer = get_summarizer()
    chunks = split_into_chunks_spacy(cleaned, max_length=1000)

    chunk_summaries = []
    for chunk in chunks:
        n_words = len(chunk.split())
        if n_words < 20:
            chunk_summaries.append(chunk)
            continue

        max_len = min(180, max(30, int(n_words * 0.7)))
        min_len = min(max_len - 5, max(15, int(n_words * 0.3)))
        out = summarizer(
            chunk,
            max_length=max_len,
            min_length=min_len,
            do_sample=False,
        )
        chunk_summaries.append(out[0]["summary_text"])

    combined = " ".join(chunk_summaries)
    if len(chunk_summaries) == 1 or len(combined.split()) < 60:
        return combined

    n_words = len(combined.split())
    max_len = min(200, max(40, int(n_words * 0.7)))
    min_len = min(max_len - 10, max(20, int(n_words * 0.3)))
    final = summarizer(
        combined,
        max_length=max_len,
        min_length=min_len,
        do_sample=False,
    )
    return final[0]["summary_text"]
