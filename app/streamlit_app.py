import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from src.preprocessing import preprocess_text
from src.tfidf_extractor import extract_keywords_tfidf
from src.bert_extractor import extract_keywords_bert

st.set_page_config(page_title="Keyword Extraction NLP", layout="wide")
st.title("🔑 Keyword Extraction for Digital Marketing")

st.markdown(
    """
    This app extracts **important keywords** from marketing text using:
    - **TF-IDF** (Statistical baseline)
    - **BERT embeddings** (Context-aware Transformer)
    """
)

text = st.text_area("✍️ Enter marketing text:", height=200)

method = st.radio(
    "Choose Keyword Extraction Method:",
    ("TF-IDF", "BERT (Transformer)")
)

top_n = st.slider("Number of Keywords", 5, 20, 10)

if st.button("🚀 Extract Keywords"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        tokens = preprocess_text(text)

        if method == "TF-IDF":
            keywords = extract_keywords_tfidf(tokens, top_n)
            st.subheader("📊 TF-IDF Keywords")
            for word, score in keywords:
                st.write(f"**{word}** → {round(score, 4)}")

        else:
            # Use unique tokens as keyword candidates
            candidates = list(set(tokens))
            keywords = extract_keywords_bert(candidates, top_n)
            st.subheader("🧠 BERT Keywords (Context-Aware)")
            for word, score in keywords:
                st.write(f"**{word}** → {round(score, 4)}")
