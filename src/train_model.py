import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from preprocess import clean_text

# -----------------------------------
# Dataset Column Names
# -----------------------------------

columns = [
    'target',
    'id',
    'date',
    'flag',
    'user',
    'text'
]

# -----------------------------------
# Load Dataset
# -----------------------------------

df = pd.read_csv(
    'data/raw/social_media_sentiment.csv',
    encoding='latin-1',
    names=columns
)

# -----------------------------------
# Keep Required Columns
# -----------------------------------

df = df[['target', 'text']]

# -----------------------------------
# Convert Labels
# 0 -> negative
# 4 -> positive
# -----------------------------------

df['sentiment'] = df['target'].replace({
    0: 'negative',
    4: 'positive'
})

# -----------------------------------
# Drop Old Target Column
# -----------------------------------

df.drop('target', axis=1, inplace=True)

# -----------------------------------
# Use Smaller Sample for Faster Training
# -----------------------------------

df = df.sample(5000, random_state=42)

# -----------------------------------
# Clean Text
# -----------------------------------

df['cleaned_text'] = df['text'].apply(clean_text)

# -----------------------------------
# Features and Labels
# -----------------------------------

X = df['cleaned_text']
y = df['sentiment']

# -----------------------------------
# TF-IDF Vectorization
# -----------------------------------

vectorizer = TfidfVectorizer(max_features=5000)

X_vectorized = vectorizer.fit_transform(X)

# -----------------------------------
# Train-Test Split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------------
# Train Logistic Regression Model
# -----------------------------------

model = LogisticRegression()

model.fit(X_train, y_train)

# -----------------------------------
# Predictions
# -----------------------------------

y_pred = model.predict(X_test)

# -----------------------------------
# Accuracy
# -----------------------------------

accuracy = accuracy_score(y_test, y_pred)

print(f'Model Accuracy: {accuracy * 100:.2f}%')

# -----------------------------------
# Save Model and Vectorizer
# -----------------------------------

joblib.dump(
    model,
    'models/sentiment_model.pkl'
)

joblib.dump(
    vectorizer,
    'models/tfidf_vectorizer.pkl'
)

print('Model training completed successfully.')