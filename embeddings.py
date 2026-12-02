import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec, FastText
import gensim.downloader as api
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_CORPUS = [
    "the cat sits on the mat",
    "the dog plays in the garden",
    "a kitten is a young cat",
    "a puppy is a young dog",
    "dogs and cats are common pets",
    "machine learning helps computers learn patterns",
    "deep learning uses neural networks",
    "natural language processing works with text",
    "word embeddings represent words as vectors",
    "python is a programming language",
    "artificial intelligence is changing technology",
    "the student studies machine learning",
    "the teacher explains natural language processing",
    "semantic search finds text with similar meaning",
    "vectors can be compared using cosine similarity",
    "fasttext uses character n grams",
    "glove uses word co occurrence statistics",
    "word2vec learns from surrounding words",
]

CORPUS_FILE = Path(__file__).resolve().parent / "data" / "corpus.txt"


def load_corpus():
    if CORPUS_FILE.exists():
        corpus = [
            line.strip()
            for line in CORPUS_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if corpus:
            return corpus
    return DEFAULT_CORPUS


CORPUS = load_corpus()

def tokenize(text):
    return re.findall(r"[a-zA-Z]+", text.lower())

@lru_cache(maxsize=1)
def word2vec_model():
    sentences = [tokenize(s) for s in CORPUS]
    return Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=1,
        workers=1,
        sg=1,
        epochs=100,
        seed=42,
    )

@lru_cache(maxsize=1)
def fasttext_model():
    sentences = [tokenize(s) for s in CORPUS]
    return FastText(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=1,
        workers=1,
        sg=1,
        min_n=3,
        max_n=6,
        epochs=100,
        seed=42,
    )

@lru_cache(maxsize=1)
def glove_model():
    # Downloads pretrained 50-dimensional GloVe vectors on first use.
    return api.load("glove-wiki-gigaword-50")

def average_word_vectors(tokens, model, allow_oov=False):
    vectors = []
    missing = []
    keyed_vectors = getattr(model, "wv", model)
    for token in tokens:
        try:
            vectors.append(keyed_vectors[token])
        except KeyError:
            missing.append(token)
    if not vectors:
        raise ValueError(
            "No words from this text were found in the model vocabulary. "
            "Try a simple English sentence using common words."
        )
    return np.mean(vectors, axis=0).astype(float), missing

def get_word2vec_embedding(text):
    tokens = tokenize(text)
    if not tokens:
        raise ValueError("Please enter some English words.")
    model = word2vec_model()
    vector, missing = average_word_vectors(tokens, model)
    note = f"Trained Word2Vec on a small demonstration corpus. Missing words: {missing or 'None'}."
    return vector.tolist(), note

def get_glove_embedding(text):
    tokens = tokenize(text)
    if not tokens:
        raise ValueError("Please enter some English words.")
    model = glove_model()
    vector, missing = average_word_vectors(tokens, model)
    note = f"Pretrained GloVe (Wikipedia + Gigaword), 50 dimensions. Ignored out-of-vocabulary words: {missing or 'None'}."
    return vector.tolist(), note

def get_fasttext_embedding(text):
    tokens = tokenize(text)
    if not tokens:
        raise ValueError("Please enter some English words.")
    model = fasttext_model()
    # FastText can create vectors for many unseen word forms using character n-grams.
    vector = np.mean([model.wv[token] for token in tokens], axis=0).astype(float)
    return vector.tolist(), "FastText trained on the demonstration corpus; character n-grams help represent unseen word forms."

def get_openai_embedding(text):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "paste_your_api_key_here":
        raise ValueError("OPENAI_API_KEY is missing. Add your key to the .env file.")
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text.strip(),
    )
    vector = response.data[0].embedding
    return vector, f"OpenAI text-embedding-3-small. Returned {len(vector)} dimensions."

def cosine_similarity(vector_a, vector_b):
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Cosine similarity expects one-dimensional vectors.")
    if a.size != b.size:
        raise ValueError("Cannot compare vectors with different dimensions.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Vectors must contain only finite values.")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)
