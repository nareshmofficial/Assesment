
from transformers import AutoTokenizer

# Load DistilBERT tokenizer
model_name = "distilbert-base-uncased"

print("Loading DistilBERT Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

# Two sample sentences
sentences = [
    "I love this product. It is amazing!",
    "The customer service is very poor."
]

print("\nDISTILBERT TOKENIZER OUTPUT")

for sentence in sentences:

    # Tokenization
    tokens = tokenizer.tokenize(sentence)

    # Convert tokens into IDs
    input_ids = tokenizer.convert_tokens_to_ids(tokens)

    # Get attention mask
    result = tokenizer(
        sentence,
        return_tensors="pt"
    )

    attention_mask = result["attention_mask"]

    print("\nSentence:", sentence)
    print("Tokens:", tokens)
    print("Input IDs:", input_ids)
    print("Attention Mask:", attention_mask.tolist())

print("\nTOKENIZER TASK COMPLETED!")
