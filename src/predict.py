import joblib

from preprocess import clean_text

# Load model and vectorizer

model = joblib.load('models/sentiment_model.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')


def predict_sentiment(text):
    cleaned = clean_text(text)

    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]

    return prediction

if __name__ == '__main__':
    user_input = input('Enter text: ')

    result = predict_sentiment(user_input)

    print(f'Predicted Sentiment: {result}')