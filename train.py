import os
import re
import string
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    """Clean raw news text so the model focuses on meaningful words."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"^.*?\(Reuters\)\s*-\s*", "", text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    print("1. Loading datasets...")
    fake_df = pd.read_csv("data/Fake.csv")
    true_df = pd.read_csv("data/True.csv")

    fake_df["label"] = 0  # 0 = Fake
    true_df["label"] = 1  # 1 = Real

    df = pd.concat([fake_df, true_df], ignore_index=True)
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df[["content", "label"]].sample(frac=1, random_state=42).reset_index(drop=True)

    print("2. Cleaning text (~10-20 seconds)...")
    df["clean_content"] = df["content"].apply(clean_text)
    df = df[df["clean_content"].str.len() > 20]

    # Split: 80% for studying (train), 20% for exam (test)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_content"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    print("3. Converting words to numbers (TF-IDF)...")
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=20000,
        ngram_range=(1, 2),
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("4. Training the Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Evaluate on the hidden 20% test set
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred))

    # Save the trained model and vectorizer so our website can use them
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/fake_news_model.pkl")
    joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")
    print("\nDone! Saved model files inside the 'model/' folder.")


if __name__ == "__main__":
    main()