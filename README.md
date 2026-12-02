# NLP Embeddings Playground

A Streamlit application demonstrating Word2Vec, GloVe, FastText, and OpenAI text embeddings.

## Setup (Windows PowerShell)

```powershell
cd C:\Users\heman\Desktop\nn
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, then add your own OpenAI API key:

```text
OPENAI_API_KEY=your_actual_key
```

Run:

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## Methods

- Word2Vec: trains a small demonstration model on an included sample corpus.
- GloVe: downloads pretrained `glove-wiki-gigaword-50` vectors on first use.
- FastText: trains a small demonstration model with character n-grams.
- OpenAI API: calls `text-embedding-3-small` to create semantic text embeddings.

Note: OpenAI text embeddings are semantic text-level vectors, not token-level BERT contextual embeddings. Word2Vec and FastText are trained on a small teaching corpus, so they are for learning and demonstration rather than production-quality evaluation.
