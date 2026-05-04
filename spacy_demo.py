import spacy
from spacy import displacy
import pandas as pd
import time

nlp_sm = spacy.load("en_core_web_sm")
nlp_md = spacy.load("en_core_web_md")

texts = [
    "Apple announced a new AI model in California on Monday.",
    "Microsoft invested in OpenAI to improve artificial intelligence products.",
    "The University of Illinois hosted a conference on natural language processing."
]

def analyze_text(text):
    doc = nlp_sm(text)

    print("Named Entities:")
    for ent in doc.ents:
        print(ent.text, ent.label_)

    print("\nPOS Tagging and Dependency Parsing:")
    rows = []
    for token in doc:
        rows.append({
            "Token": token.text,
            "POS": token.pos_,
            "Tag": token.tag_,
            "Dependency": token.dep_,
            "Head": token.head.text
        })

    df = pd.DataFrame(rows)
    print(df)

def compare_similarity(text1, text2):
    doc1 = nlp_md(text1)
    doc2 = nlp_md(text2)
    return doc1.similarity(doc2)

for text in texts:
    print("=" * 50)
    print("Input:", text)
    analyze_text(text)

print("=" * 50)
s1 = "Apple released a new smartphone."
s2 = "The company launched a new iPhone."
print("Similarity:", compare_similarity(s1, s2))

runtime_texts = [
    "Apple announced a new AI model in California on Monday.",
    "Microsoft invested in OpenAI to improve artificial intelligence products.",
    "The University of Illinois hosted a conference on natural language processing.",
    "Google released a new search feature for users in Europe.",
    "Amazon expanded its cloud computing services in Seattle."
]

start = time.time()

for text in runtime_texts:
    doc = nlp_sm(text)

end = time.time()

print("=" * 50)
print("Runtime Evaluation")
print("Number of texts:", len(runtime_texts))
print("Total runtime:", end - start)
print("Average runtime per text:", (end - start) / len(runtime_texts))