
import re
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# ==========================================
# TASK 3: CLASSICAL NLP AND EMBEDDINGS
# ==========================================

# 1. CREATE DATASET (300 TEXTS)

products = [
    "mobile phone", "laptop", "headphones",
    "camera", "keyboard", "mouse",
    "tablet", "smartwatch", "charger", "speaker"
]

positive_templates = [
    "I really love this {}",
    "The {} is excellent",
    "Very happy with the {}",
    "Amazing quality of this {}",
    "The {} works perfectly",
    "I am satisfied with this {}",
    "Great experience with the {}",
    "This {} is wonderful",
    "The {} is very useful",
    "Absolutely fantastic {}",
    "I recommend this {}",
    "The {} exceeded my expectations",
    "Very good performance from the {}",
    "Best purchase, love this {}",
    "The {} is worth the money"
]

negative_templates = [
    "I really hate this {}",
    "The {} is terrible",
    "Very disappointed with the {}",
    "Poor quality of this {}",
    "The {} does not work properly",
    "I am unhappy with this {}",
    "Bad experience with the {}",
    "This {} is useless",
    "The {} is very poor",
    "Absolutely horrible {}",
    "I do not recommend this {}",
    "The {} failed my expectations",
    "Very bad performance from the {}",
    "Worst purchase, hate this {}",
    "The {} is not worth the money"
]

texts = []
labels = []

for product in products:
    for template in positive_templates:
        texts.append(template.format(product))
        labels.append("Positive")

    for template in negative_templates:
        texts.append(template.format(product))
        labels.append("Negative")

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

print("Total Dataset:", len(df))
print("\nDataset Samples:")
print(df.head())


# 2. TEXT PREPROCESSING

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_text"] = df["text"].apply(clean_text)

def tokenize(text):
    return text.split()

df["tokens"] = df["clean_text"].apply(tokenize)

print("\nCleaned Text:")
print(df[["text", "clean_text"]].head())


# 3. TRAIN AND TEST SPLIT

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. TF-IDF + LOGISTIC REGRESSION

print("\nTRAINING TF-IDF MODEL...")

start_time = time.time()

tfidf = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

tfidf_train_time = time.time() - start_time

y_pred = model.predict(X_test_tfidf)


# 5. EVALUATION

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Negative", "Positive"]
)

print("\nTF-IDF RESULTS")

print("Accuracy:", accuracy)
print("Macro F1:", macro_f1)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))



# 6. TOP 10 IMPORTANT WORDS FOR EACH CLASS

print("\nTOP 10 IMPORTANT WORDS")

feature_names = np.array(tfidf.get_feature_names_out())

# Binary classification has one coefficient row.
coefficients = model.coef_[0]

# Positive class: highest coefficients
positive_indices = np.argsort(coefficients)[-10:][::-1]

print("\nClass: Positive")

for index in positive_indices:
    print(feature_names[index], coefficients[index])

# Negative class: lowest coefficients
negative_indices = np.argsort(coefficients)[:10]

print("\nClass: Negative")

for index in negative_indices:
    print(feature_names[index], coefficients[index])




# 7. LOAD GLOVE WORD EMBEDDINGS
# If download fails, use Word2Vec as fallback.

print("\nLOADING WORD EMBEDDINGS...")

try:
    # Compatibility fix for some SciPy versions
    import scipy.linalg
    if not hasattr(scipy.linalg, "triu"):
        scipy.linalg.triu = np.triu

    import gensim.downloader as api

    word_vectors = api.load("glove-wiki-gigaword-50")

    embedding_type = "GloVe"

    print("GloVe loaded successfully!")

except Exception as e:

    print("GloVe download failed. Using Word2Vec.")
    print("Reason:", str(e)[:200])

    from gensim.models import Word2Vec

    training_sentences = df["tokens"].tolist()

    # Additional analogy examples for vocabulary
    analogy_sentences = [
        ["king", "man", "queen", "woman"],
        ["king", "queen", "man", "woman"],
        ["man", "woman", "king", "queen"]
    ] * 30

    training_sentences += analogy_sentences

    w2v = Word2Vec(
        sentences=training_sentences,
        vector_size=50,
        window=5,
        min_count=1,
        workers=1,
        seed=42,
        epochs=100
    )

    word_vectors = w2v.wv
    embedding_type = "Word2Vec"

print("Embedding Type:", embedding_type)


# 8. FIND 5 NEAREST WORDS TO TWO WORDS

print("\nNEAREST WORDS")

for word in ["good", "bad"]:

    if word in word_vectors:
        print("\nWord:", word)

        print(word_vectors.most_similar(word, topn=5))

    else:
        print(word, "not found in vocabulary")


# 9. WORD ANALOGY
# king - man + woman = queen

print("\nWORD ANALOGY")

try:
    if all(w in word_vectors for w in ["king", "man", "woman"]):

        result = word_vectors.most_similar(
            positive=["king", "woman"],
            negative=["man"],
            topn=1
        )

        print("king - man + woman =", result[0][0])

    else:
        print("Analogy words not available in vocabulary")

except Exception as e:
    print("Analogy could not be calculated:", e)


# 10. CREATE SENTENCE VECTORS

def sentence_vector(sentence):

    words = sentence.split()

    vectors = [
        word_vectors[word]
        for word in words
        if word in word_vectors
    ]

    if len(vectors) == 0:
        return np.zeros(50)

    return np.mean(vectors, axis=0)


X_train_vectors = np.array([
    sentence_vector(text) for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text) for text in X_test
])


# 11. LOGISTIC REGRESSION USING SENTENCE VECTORS

print("\nTRAINING SENTENCE VECTOR MODEL...")

embedding_model = LogisticRegression(max_iter=1000)

embedding_model.fit(X_train_vectors, y_train)

embedding_predictions = embedding_model.predict(
    X_test_vectors
)

embedding_accuracy = accuracy_score(
    y_test,
    embedding_predictions
)

embedding_f1 = f1_score(
    y_test,
    embedding_predictions,
    average="macro"
)


# 12. COMPARE ACCURACY

print("\nMODEL COMPARISON")

print("TF-IDF Accuracy:", accuracy)
print("TF-IDF Macro F1:", macro_f1)

print("Embedding Accuracy:", embedding_accuracy)
print("Embedding Macro F1:", embedding_f1)

print("\nTASK 3 COMPLETED!")
