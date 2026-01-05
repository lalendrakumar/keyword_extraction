from sklearn.feature_extraction.text import TfidfVectorizer

def extract_keywords_tfidf(tokens, top_n=10):
    text = " ".join(tokens)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform([text])
    scores = zip(
        vectorizer.get_feature_names_out(),
        tfidf.toarray()[0]
    )
    sorted_keywords = sorted(scores, key=lambda x: x[1], reverse=True)
    return sorted_keywords[:top_n]
