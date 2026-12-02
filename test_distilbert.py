
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
import time

# --------------------------------------------------
# 1. MODEL PATH
# --------------------------------------------------

MODEL_PATH = Path("saved_data/DistilBERT_Womens_Sentiment")

# --------------------------------------------------
# 2. LOAD TOKENIZER AND MODEL
# --------------------------------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Loading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model.eval()

print("\nModel loaded successfully!")

# --------------------------------------------------
# 3. SENTIMENT PREDICTION FUNCTION
# --------------------------------------------------

def predict_sentiment(text):

    if not text.strip():
        raise ValueError("Please enter some review text.")

    start_time = time.time()

    # Convert text into tokens
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    # Predict without calculating gradients
    with torch.inference_mode():
        outputs = model(**inputs)

    # Convert logits into probabilities
    probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    # Get predicted class
    predicted_id = torch.argmax(probabilities).item()

    sentiment = model.config.id2label[predicted_id]
    confidence = probabilities[predicted_id].item() * 100

    inference_time = time.time() - start_time

    return {
        "review": text,
        "sentiment": sentiment,
        "confidence": round(confidence, 2),
        "probabilities": {
            model.config.id2label[i]: round(
                probabilities[i].item() * 100, 2
            )
            for i in range(len(probabilities))
        },
        "inference_time": round(inference_time, 4)
    }


# --------------------------------------------------
# 4. TEST CUSTOM REVIEWS
# --------------------------------------------------

test_reviews = [
    "I absolutely love this dress. The quality is amazing!",
    "The material is poor and the fitting is terrible.",
    "The product is okay. Nothing special about it.",
    "Beautiful design but the fabric is uncomfortable."
]

print("\n" + "=" * 55)
print("DISTILBERT SENTIMENT PREDICTIONS")
print("=" * 55)

for review in test_reviews:

    result = predict_sentiment(review)

    print("\nReview:", result["review"])
    print("Predicted Sentiment:", result["sentiment"])
    print("Confidence:", result["confidence"], "%")
    print("Class Probabilities:", result["probabilities"])
    print("Inference Time:", result["inference_time"], "seconds")

    print("-" * 55)
