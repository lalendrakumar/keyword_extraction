from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

def extract_keywords_bert(candidates, top_n=10):
    embeddings = model.encode(candidates)
    scores = np.linalg.norm(embeddings, axis=1)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]
