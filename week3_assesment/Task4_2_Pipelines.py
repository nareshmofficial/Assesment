
from transformers import pipeline

# ==================================
# TASK 4 - STEP 2
# SENTIMENT ANALYSIS AND NER
# ==================================

# 1. Sentiment Analysis Pipeline

print("LOADING SENTIMENT MODEL...")

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    device=-1
)

sentences = [
    "I really love this product!",
    "The service was very disappointing.",
    "The quality is excellent."
]

print("\nSENTIMENT ANALYSIS RESULTS")

for sentence in sentences:

    result = sentiment(sentence)

    print("\nSentence:", sentence)
    print("Result:", result)


# 2. Named Entity Recognition Pipeline

print("\nLOADING NER MODEL...")

ner = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple",
    device=-1
)

ner_sentences = [
    "Elon Musk works at Tesla.",
    "Google is located in California.",
    "Sundar Pichai is the CEO of Google."
]

print("\nNAMED ENTITY RECOGNITION RESULTS")

for sentence in ner_sentences:

    result = ner(sentence)

    print("\nSentence:", sentence)
    print("Entities:", result)


print("\nTASK 4 STEP 2 COMPLETED!")
