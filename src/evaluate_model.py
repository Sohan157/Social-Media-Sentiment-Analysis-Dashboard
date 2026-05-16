import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from preprocess import clean_text

# Load dataset

df = pd.read_csv('data/raw/social_media_sentiment.csv')

# Clean text

df['cleaned_text'] = df['text'].apply(clean_text)
X = df['cleaned_text']
y = df['sentiment']

# Load vectorizer

vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

X_vectorized = vectorizer.transform(X)

# Split

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Load model

model = joblib.load('models/sentiment_model.pkl')

# Predictions

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title('Confusion Matrix')
plt.colorbar()
plt.savefig('images/confusion_matrix.png')

print('Evaluation completed.')