import streamlit as st
import pickle
import re
import io
from docx import Document
import spacy
from sklearn.base import BaseEstimator, TransformerMixin
nlp = spacy.load('en_core_web_sm', disable=["parser", "ner"])


# --- Wrapping SentenceTransformer to work inside sklearn Pipeline ---
class SentenceTransformerWrapper(BaseEstimator, TransformerMixin):
    def __init__(self, model):
        self.model = model

    def fit(self):
        return self  # nothing to train — model is already pre-trained

    def transform(self, X):
        return self.model.encode(list(X), batch_size=32, show_progress_bar=True)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Resume Category Classifier",
    page_icon="📄",
    layout="centered",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fb; }

    .title-block {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 60%, #0f3460 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem 1.5rem;
        margin-bottom: 2rem;
        color: white;
    }
    .title-block h1 { margin: 0; font-size: 2rem; font-weight: 700; }
    .title-block p  { margin: 0.4rem 0 0; opacity: 0.75; font-size: 0.95rem; }

    .result-card {
        background: white;
        border-left: 5px solid #0f3460;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-top: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.07);
    }
    .result-card .label {
        font-size: 0.78rem; text-transform: uppercase;
        letter-spacing: 1px; color: #888; font-weight: 600;
    }
    .result-card .category {
        font-size: 2rem; font-weight: 800;
        color: #0f3460; margin-top: 0.2rem;
    }

    div[data-testid="stFileUploader"] {
        border: 2px dashed #d0d5dd;
        border-radius: 12px; padding: 1rem; background: white;
    }
    div.stButton > button {
        background: linear-gradient(135deg, #0f3460, #533483);
        color: white; border: none; border-radius: 10px;
        padding: 0.65rem 2.5rem; font-size: 1rem; font-weight: 600;
        width: 100%; margin-top: 1rem; cursor: pointer;
        transition: opacity .2s;
    }
    div.stButton > button:hover { opacity: 0.88; }
    .upload-hint { color: #999; font-size: 0.85rem; margin-top: 0.3rem; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
  <h1>📄 Resume Category Classifier</h1>
  <p>Upload a resume in <strong>.docx</strong> format and the ML model will predict its job category.</p>
</div>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paragraphs.append(cell.text.strip())
    return " ".join(paragraphs)

'''
Function that cleans the text, removes uneccesary content from the text extracted from the document
'''
def clean_text(text: str) -> str:
    text = ' '.join(re.findall(r'\w+', text))
    doc = nlp(text)
    
    cleaned_tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop
        and not token.is_punct
        and not token.is_digit
        and not token.is_bracket
        and not token.is_currency
        and not token.like_email
        and not token.like_url
        and len(token.lemma_) > 2
        # and token.lemma_.lower() not in labels_to_remove
    ]

    return " ".join(cleaned_tokens)


@st.cache_resource
def load_model(path):
    return pickle.load(open(path, "rb"))
    

# ── Load model once at startup ────────────────────────────────────────────────
model_path = "Notebooks/svm_pipeline_model.pkl"
try:
    model = load_model(model_path)
except FileNotFoundError:
    st.error(f"❌ {model_path} not found. Place it in the same directory as this script and restart.")
    st.stop()

# ── File uploader ─────────────────────────────────────────────────────────────
resume_file = st.file_uploader(
    "📎 Upload Resume (.docx)",
    type=["docx"],
    help="Only .docx files are accepted.",
)
st.markdown('<p class="upload-hint">Your file is processed locally and never stored.</p>',
            unsafe_allow_html=True)

submit_btn = st.button("🔍 Classify Resume")

# ── Prediction ────────────────────────────────────────────────────────────────
if submit_btn:
    if not resume_file:
        st.warning("⚠️ Please upload a resume (.docx) before submitting.")
    else:
        with st.spinner("Analysing resume…"):
            try:
                raw_text = extract_text_from_docx(resume_file.read())

                if not raw_text.strip():
                    st.error("The uploaded .docx appears to be empty or has no readable text.")
                    st.stop()

                cleaned = clean_text(raw_text)

                # Support sklearn Pipeline OR (vectorizer, classifier) tuple
                if isinstance(model, tuple) and len(model) == 2:
                    vectorizer, clf = model
                    features        = vectorizer.transform([cleaned])
                    prediction      = clf.predict(features)[0]
                    confidence      = None
                    if hasattr(clf, "predict_proba"):
                        proba      = clf.predict_proba(features)[0]
                        confidence = round(max(proba) * 100, 1)
                else:
                    prediction = model.predict([cleaned])[0]
                    confidence = None
                    if hasattr(model, "predict_proba"):
                        proba      = model.predict_proba([cleaned])[0]
                        confidence = round(max(proba) * 100, 1)

                conf_html = (
                    f'<p style="color:#555;margin-top:.3rem;font-size:.9rem;">'
                    f'Confidence: <strong>{confidence}%</strong></p>'
                    if confidence is not None else ""
                )

                st.markdown(f"""
                <div class="result-card">
                    <div class="label">Predicted Category</div>
                    <div class="category">🏷️ {prediction}</div>
                    {conf_html}
                </div>
                """, unsafe_allow_html=True)

                with st.expander("📝 Extracted text preview"):
                    st.text_area("", raw_text[:3000] + ("…" if len(raw_text) > 3000 else ""),
                                 height=200, disabled=True)

            except Exception as e:
                st.error(f"❌ An error occurred: {e}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#bbb;font-size:.8rem;">'
    "Resume Classifier · powered by SVM · no data is stored"
    "</p>",
    unsafe_allow_html=True,
)