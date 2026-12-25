# Interactive Text Analysis Platform

A Streamlit web app for exploring and analyzing raw text or CSV datasets using spaCy, NLTK, WordCloud, Plotly, and Hugging Face Transformer models.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?logo=streamlit&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![spaCy](https://img.shields.io/badge/spaCy-3.8-09A3D5?logo=spacy&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://rahul78451-campusx-nlp-project-app-7xp0rp.streamlit.app)

## Live Demo

Try the deployed app here: **[Interactive Text Analysis Platform](https://rahul78451-campusx-nlp-project-app-7xp0rp.streamlit.app)**

> First analysis on a cold start may take a moment while the Hugging Face models load.

## Features

- **Two input modes**: Paste plain text directly or upload a CSV file, filter rows by any column, and analyze the combined text.
- **Text cleaning & lemmatization**: Strips URLs, emails, HTML tags, mentions, hashtags, non-ASCII characters, and repeated letters, then lemmatizes tokens with spaCy while removing stopwords and punctuation.
- **Word cloud & N-gram analysis**: Generates a word cloud and interactive Plotly bar charts for top bigrams or trigrams.
- **Emotion detection**: Scores text chunks with `j-hartmann/emotion-english-distilroberta-base` and displays the top 5 emotions in a table and bar chart.
- **Sentiment analysis**: Computes average Negative, Neutral, and Positive scores across chunks using `cardiffnlp/twitter-roberta-base-sentiment`.
- **Tone of speech classification**: Zero-shot classification across 15 categories (factual, opinion, question, warning, narrative, etc.) using `facebook/bart-large-mnli`.
- **Text summarization**: Optional toggle in the sidebar to summarize longer passages in chunks using `facebook/bart-large-cnn`.
- **Lazy model caching**: Transformer models load only when first needed and stay cached across reruns via `@st.cache_resource`.

## How It Works

```mermaid
flowchart LR
    A[Text Input / CSV File] --> B[Clean & Lemmatize]
    B --> C[Word Cloud & N-Grams]
    A --> D[Sentence Chunking]
    D --> E[Emotion Detection]
    D --> F[Sentiment Analysis]
    D --> G[Tone Classification]
    D --> H[Summarization]
```

## Project Structure

```text
CampusX_NLP_Project/
├── app.py              # Streamlit UI and shared analysis flow
├── nlp_functions.py    # Cached models, charts, chunking, and NLP tasks
├── text_cleaner.py     # Regex cleaning and spaCy lemmatization
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

## Screenshots

> Add your screenshots inside an `assets/` folder (for example, `assets/text_mode.png` and `assets/csv_mode.png`) and uncomment the lines below.

```markdown
<!--
### Text Input Mode
![Text Input Mode](assets/text_mode.png)

### CSV Analysis Mode
![CSV Analysis Mode](assets/csv_mode.png)
-->
```

## Models Used

| Task | Model |
| :--- | :--- |
| Emotion detection | `j-hartmann/emotion-english-distilroberta-base` |
| Sentiment analysis | `cardiffnlp/twitter-roberta-base-sentiment` |
| Zero-shot tone classification | `facebook/bart-large-mnli` |
| Summarization | `facebook/bart-large-cnn` |
| Tokenization & lemmatization | `en_core_web_sm` (spaCy) |

> **Note:** On the first run, Hugging Face downloads the model weights automatically and caches them locally.

## Getting Started

1. **Clone the repository**

   ```bash
   git clone https://github.com/rahul78451/CampusX_NLP_Project.git
   cd CampusX_NLP_Project
   ```

2. **Create and activate a virtual environment**

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies and the spaCy model**

   ```powershell
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

4. **Run the app**

   ```powershell
   python -m streamlit run app.py
   ```

## Author

Built by [rahul78451](https://github.com/rahul78451) as a CampusX NLP project.
