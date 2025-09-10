# sentiment_analysis.py
# Sentiment Analysis on Amazon Product Reviews

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


# Step 1: Load dataset

df = pd.read_csv("amazon_reviews_large.csv")


print("🔹 Dataset Shape:", df.shape)
print("\n🔹 Sample Data:\n", df.head())


# Step 2: Split Data

X = df["review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)



# Step 3: Vectorization (TF-IDF)

vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)



# Step 4: Train Model

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)


# Step 5: Predictions

y_pred = model.predict(X_test_tfidf)

print("\n🔹 Classification Report:\n", classification_report(y_test, y_pred))


# Step 6: Confusion Matrix

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=model.classes_, yticklabels=model.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# Step 7: Test Custom Review

test_review = ["The product is awesome, I really liked it!"]
test_vec = vectorizer.transform(test_review)
prediction = model.predict(test_vec)
print(f"\n🔹 Custom Review: {test_review[0]}")
print(f"Predicted Sentiment: {prediction[0]}")
