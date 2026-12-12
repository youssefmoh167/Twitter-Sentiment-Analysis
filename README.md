# Twitter Sentiment Analysis

A machine learning project that classifies tweets as **positive** or
**negative** using Natural Language Processing (NLP).

## Project Overview

This project uses the Sentiment140 dataset, containing 1.6 million
tweets, to train and evaluate sentiment classification models.

The final model uses:
- TF-IDF for text feature extraction.
- Unigrams and bigrams (ngram_range = (1, 2)).
- Logistic Regression for sentiment classification.

## Dataset

Sentiment140 contains 1.6 million tweets:
- 800,000 negative tweets.
- 800,000 positive tweets.

The dataset does not contain a neutral class.

Download it from:
https://www.kaggle.com/datasets/kazanova/sentiment140

See `data/README.md` for instructions.

## Workflow

1. Data collection and exploration.
2. Text cleaning and preprocessing.
3. Train/test splitting.
4. TF-IDF feature extraction.
5. Model training and comparison.
6. Model evaluation.
7. Error analysis.
8. Stop-word experiment.
9. Unigram vs. bigram experiment.
10. Saving the final model and vectorizer.

## Final Model Results

| Metric | Result |
|---|---:|
| Accuracy | 80.55% |
| Macro F1-score | 0.81 |
| Test samples | 320,000 |

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 126,868 | 33,132 |
| Positive | 29,106 | 130,894 |

The model correctly classified 257,762 out of 320,000 test tweets.

## Experiments

- Removing stop words reduced performance in the tested setup.
- Using unigrams and bigrams improved performance compared with unigrams alone.
- Error analysis showed that sarcasm, ambiguity, and contextual language
  can make sentiment classification difficult.

## Project Structure

```text
Twitter-Sentiment-Analysis/
├── app/
│   └── app.py
├── data/
│   └── README.md
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
├── notebooks/
│   └── sentiment_analysis.ipynb
├── predict.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Twitter-Sentiment-Analysis
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Make a Prediction

```bash
python predict.py "I absolutely love this!"
```

## Run the Web Application

```bash
streamlit run app/app.py
```

## Limitations

- The model predicts only positive or negative sentiment.
- It does not classify neutral sentiment.
- Sarcasm and context-dependent expressions may be misclassified.
- Dataset labels are automatically generated and may contain noise.
- The reported evaluation applies to the held-out test split.

## Future Improvements

- Experiment with advanced word embeddings.
- Evaluate transformer-based models such as BERT.
- Improve sarcasm and context understanding.
- Extend classification to neutral sentiment.

## Author

Youssef Mohammed Ali

A hands-on NLP and machine learning project.
