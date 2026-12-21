import re
import string
import joblib
import streamlit as st

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered",
)


def clean_text(text: str) -> str:
    """Apply the exact same cleaning steps used during training."""
    text = re.sub(r"^.*?\(Reuters\)\s*-\s*", "", text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_artifacts():
    """Load the saved model and vectorizer once so the app stays fast."""
    model = joblib.load("model/fake_news_model.pkl")
    vectorizer = joblib.load("model/tfidf_vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_artifacts()

st.title("📰 Fake News Detector")
st.write(
    "Paste a news headline or full article below to check whether the "
    "model classifies it as **Real** or **Fake**."
)

news_text = st.text_area(
    "News Article or Headline",
    height=200,
    placeholder="Paste the news text here...",
)

if st.button("Analyze News", type="primary"):
    if not news_text.strip():
        st.warning("Please enter some news text first.")
    elif len(news_text.split()) < 8:
        st.info("Tip: Paste a full sentence or paragraph for a more reliable prediction.")
    else:
        cleaned = clean_text(news_text)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        confidence = probabilities[prediction] * 100

        st.divider()
        if prediction == 1:
            st.success(f"### Prediction: LIKELY REAL ({confidence:.1f}% confidence)")
        else:
            st.error(f"### Prediction: LIKELY FAKE ({confidence:.1f}% confidence)")

        st.progress(int(confidence))
        st.caption(
            f"Probability breakdown — Fake: {probabilities[0]*100:.1f}% | "
            f"Real: {probabilities[1]*100:.1f}%"
        )

st.divider()
st.caption(
    "⚠️ Educational project disclaimer: This model detects linguistic patterns "
    "from its training dataset and does not fact-check claims against live sources."
)