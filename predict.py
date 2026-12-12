import re
import argparse
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "models" / "sentiment_model.pkl")
vectorizer = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_sentiment(text):
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    return "Positive" if prediction == 1 else "Negative"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Twitter Sentiment Predictor")
    parser.add_argument("text", nargs="+", help="Tweet text to classify")
    args = parser.parse_args()

    tweet = " ".join(args.text)
    print("Tweet:", tweet)
    print("Sentiment:", predict_sentiment(tweet))
