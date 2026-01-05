import re
import spacy

nlp = spacy.load("en_core_web_sm")

def preprocess_text(text:str):
    text = text.lower()
    text = re.sub(r"http\S+|[^a-z\s]", "", text)
    doc = nlp(text)
    token = [
        token.lemma_
        for token in doc
        if token.is_alpha and not token.is_stop
        
    ]
    return token

if __name__ == "__main__":
    with open("data/sample_texts.txt", 'r', encoding='utf-8') as f:
        text=f.read()


    tokens = preprocess_text(text)
    print(tokens)

