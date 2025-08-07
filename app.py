import streamlit as st
import pandas as pd
import numpy as np
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Download NLTK resources (only needed once)
nltk.download('stopwords')
nltk.download('punkt')

# Load stopwords
stop_words = set(stopwords.words('english'))

# Text preprocessing function
def preprocessing_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Load and preprocess the dataset (cached to avoid reloading)
@st.cache_data
def load_model():
    df = pd.read_csv('IMDB Dataset.csv')
    df['cleaned_review'] = df['review'].apply(preprocessing_text)

    vectorizer = CountVectorizer(binary=True)
    X = vectorizer.fit_transform(df['cleaned_review'])
    y = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)

    model = LogisticRegression()
    model.fit(X, y)
    
    return model, vectorizer

# Load model and vectorizer
model, vectorizer = load_model()

# Streamlit UI
st.title("🎬 IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review below, and the model will predict the sentiment.")

user_input = st.text_area("Enter your movie review here:")

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a review.")
    else:
        cleaned = preprocessing_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        sentiment = "😊 Positive" if prediction == 1 else "😔 Negative"
        st.success(f"Predicted Sentiment: {sentiment}")