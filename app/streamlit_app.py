import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import sys
import os

# Add parent directory to path

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..')
    )
)

from src.preprocess import clean_text

# Load model and vectorizer

model = joblib.load('models/sentiment_model.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

# Streamlit UI

st.set_page_config(
    page_title='Sentiment Dashboard',
    layout='wide'
)

st.title('Social Media Sentiment Analysis Dashboard')

st.write(
    'Analyze social media comments instantly using NLP and Machine Learning.'
)

# CSV Upload

st.header('Bulk CSV Prediction')

uploaded_file = st.file_uploader(
    'Upload CSV File',
    type=['csv']
)

# Process CSV

if uploaded_file is not None:

    # Read CSV
    df = pd.read_csv(uploaded_file)

    # Clean text
    df['cleaned_text'] = df['text'].apply(clean_text)

    # Transform text
    transformed = vectorizer.transform(df['cleaned_text'])

    # Predict sentiment
    df['predicted_sentiment'] = model.predict(transformed)

    # Show dataframe
    st.subheader('Prediction Results')

    st.dataframe(df.head())

    # Sentiment counts
    sentiment_counts = (
        df['predicted_sentiment']
        .value_counts()
        .reset_index()
    )

    sentiment_counts.columns = ['Sentiment', 'Count']

    # Pie Chart
    pie_chart = px.pie(
        sentiment_counts,
        names='Sentiment',
        values='Count',
        title='Sentiment Distribution'
    )

    st.plotly_chart(pie_chart)

    # Bar Chart
    bar_chart = px.bar(
        sentiment_counts,
        x='Sentiment',
        y='Count',
        title='Sentiment Count'
    )

    st.plotly_chart(bar_chart)