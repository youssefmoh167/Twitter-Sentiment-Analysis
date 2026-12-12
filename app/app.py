import streamlit as st
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from predict import predict_sentiment

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="centered"
)

st.title("🐦 Twitter Sentiment Analysis")
st.write("Enter a tweet and let the ML model predict its sentiment.")

tweet = st.text_area(
    "Your tweet",
    placeholder="I am having an amazing day!"
)

if st.button("Analyze Sentiment", type="primary"):
    if not tweet.strip():
        st.warning("Please enter a tweet first.")
    else:
        result = predict_sentiment(tweet)

        if result == "Positive":
            st.success("😊 Positive sentiment")
        else:
            st.error("😞 Negative sentiment")

st.divider()
st.caption("Powered by TF-IDF and Logistic Regression | Sentiment140")
