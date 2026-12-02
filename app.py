import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from embeddings import (
    get_word2vec_embedding,
    get_glove_embedding,
    get_fasttext_embedding,
    get_openai_embedding,
    cosine_similarity,
)

st.set_page_config(page_title="NLP Embeddings Playground", page_icon="🧠", layout="wide")

st.title("🧠 NLP Embeddings Playground")
st.caption("Explore Word2Vec, GloVe, FastText and OpenAI semantic text embeddings.")

with st.sidebar:
    st.header("Choose embedding method")
    method = st.selectbox(
        "Embedding technique",
        ["Word2Vec", "GloVe", "FastText", "OpenAI API"]
    )
    st.markdown("---")
    st.markdown("**How this demo works**")
    st.write("Enter one or two sentences. The app creates vectors and can compare their cosine similarity.")

examples = {
    "Sentence 1": "The cat is sitting on the mat",
    "Sentence 2": "A kitten is resting on a rug",
}
col1, col2 = st.columns(2)
with col1:
    text_a = st.text_area("Text A", examples["Sentence 1"], height=120)
with col2:
    text_b = st.text_area("Text B", examples["Sentence 2"], height=120)

st.info({
    "Word2Vec": "Learns word vectors from nearby words in a training corpus.",
    "GloVe": "Uses global word co-occurrence statistics. First use downloads pretrained vectors.",
    "FastText": "Learns word vectors using character n-grams, which helps with unseen word forms.",
    "OpenAI API": "Creates semantic text embeddings using text-embedding-3-small. Requires your API key in .env.",
}[method])

if st.button("Generate embeddings", type="primary", use_container_width=True):
    if not text_a.strip():
        st.error("Please enter Text A.")
        st.stop()

    try:
        with st.spinner(f"Generating {method} embeddings..."):
            if method == "Word2Vec":
                vec_a, info_a = get_word2vec_embedding(text_a)
                vec_b, info_b = get_word2vec_embedding(text_b) if text_b.strip() else (None, None)
            elif method == "GloVe":
                vec_a, info_a = get_glove_embedding(text_a)
                vec_b, info_b = get_glove_embedding(text_b) if text_b.strip() else (None, None)
            elif method == "FastText":
                vec_a, info_a = get_fasttext_embedding(text_a)
                vec_b, info_b = get_fasttext_embedding(text_b) if text_b.strip() else (None, None)
            else:
                vec_a, info_a = get_openai_embedding(text_a)
                vec_b, info_b = get_openai_embedding(text_b) if text_b.strip() else (None, None)

        st.success("Embedding generated successfully.")

        m1, m2, m3 = st.columns(3)
        m1.metric("Method", method)
        m2.metric("Vector dimensions", len(vec_a))
        m3.metric("Text A words", len(text_a.split()))

        st.subheader("Text A embedding")
        st.write(info_a)
        st.code(np.array2string(np.asarray(vec_a), precision=5, threshold=30))

        if vec_b is not None:
            st.subheader("Text similarity")
            similarity = cosine_similarity(vec_a, vec_b)
            st.metric("Cosine similarity", f"{similarity:.4f}")
            st.caption("A higher score indicates that the two vectors point in a more similar direction.")

            st.subheader("Text B embedding")
            st.write(info_b)
            st.code(np.array2string(np.asarray(vec_b), precision=5, threshold=30))

        st.subheader("Vector values (first 30 dimensions)")
        df = pd.DataFrame({
            "Dimension": list(range(1, min(30, len(vec_a)) + 1)),
            "Value": np.asarray(vec_a)[:30]
        })
        fig = px.bar(df, x="Dimension", y="Value", title=f"{method} vector preview")
        st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Text A vector as CSV",
            pd.DataFrame({"dimension": range(len(vec_a)), "value": vec_a}).to_csv(index=False),
            file_name=f"{method.lower().replace(' ', '_')}_embedding.csv",
            mime="text/csv",
        )

    except Exception as exc:
        st.error(f"Could not generate embedding: {exc}")
        st.markdown(
            "For OpenAI API mode, check that your API key is valid and has API billing/credits. "
            "For GloVe, check your internet connection because pretrained vectors download on first use."
        )

st.markdown("---")
st.subheader("Understand the difference")
st.markdown("""
| Method | Main idea | Vector type |
|---|---|---|
| Word2Vec | Predicts nearby words | Static word vector |
| GloVe | Uses global co-occurrence | Static word vector |
| FastText | Uses character n-grams | Static word vector |
| OpenAI API | Represents the meaning of input text | Semantic text vector |
""")
st.warning(
    "Terminology note: OpenAI text embeddings are context-aware semantic representations of the input text, "
    "but they are not token-level BERT contextual embeddings. This demo focuses on sentence/text comparison."
)
