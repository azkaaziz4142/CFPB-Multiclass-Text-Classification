"""
Consumer Financial Complaint Product Classification
Streamlit web application (loads the saved model; never retrains).
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from preprocessing import clean_text   # same cleaning function used in the notebook

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

LOW_CONFIDENCE = 0.60   # below this, show a caution message

CATEGORY_INFO = {
    "Bank account or service": "Checking/savings accounts, deposits, withdrawals, account management.",
    "Consumer Loan": "Personal, auto and other consumer loans and leases.",
    "Credit card": "Credit card billing, interest rates, credit lines, applications.",
    "Credit reporting": "Incorrect information or disputes on credit reports.",
    "Debt collection": "Collection attempts, debts not owed, false statements by collectors.",
    "Money transfers": "Sending money, international transfers, transfer problems.",
    "Mortgage": "Home loans: modification, foreclosure, servicing, escrow.",
    "Student loan": "Student loan repayment, servicing, and related problems.",
}

EXAMPLES = {
    "Loan modification, collection, foreclosure": "Loan modification, collection, foreclosure",
    "Incorrect information on credit report": "Incorrect information on credit report",
    "Repaying your loan": "Repaying your loan",
    "Deposits and withdrawals": "Deposits and withdrawals",
}

st.set_page_config(page_title="CFPB Complaint Classifier", page_icon="🏦", layout="wide")


@st.cache_resource
def load_artifacts():
    """Load the trained model and TF-IDF vectorizer once (cached)."""
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def set_example(text):
    st.session_state["user_text"] = text
    st.session_state["result"] = None


def clear_all():
    st.session_state["user_text"] = ""
    st.session_state["result"] = None


def predict(text, model, vectorizer):
    """Same steps as in the notebook: clean -> TF-IDF -> predict_proba."""
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])
    known_terms = int(features.nnz)                       # how many known TF-IDF terms were found
    probs = pd.Series(model.predict_proba(features)[0], index=model.classes_)
    probs = probs.sort_values(ascending=False)
    return cleaned, known_terms, probs


def plot_probabilities(probs):
    data = probs.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#1f77b4" if label == probs.index[0] else "#b8c7d9" for label in data.index]
    ax.barh(data.index, data.values * 100, color=colors)
    for i, v in enumerate(data.values * 100):
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Probability (%)")
    ax.set_title("Predicted probability for each product category")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- state
st.session_state.setdefault("user_text", "")
st.session_state.setdefault("result", None)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About the project")
    st.write(
        "An NLP multiclass text classifier that predicts the **financial product** "
        "of a consumer complaint from the text of its **issue**."
    )
    st.markdown(
        "**Dataset:** CFPB Consumer Complaints  \n"
        "**Input:** `issue` text  \n"
        "**Target:** `product` (8 classes)  \n"
        "**Features:** TF-IDF (unigrams + bigrams)  \n"
        "**Models compared:** Multinomial Naive Bayes, Logistic Regression  \n"
        "**Deployed model:** Logistic Regression"
    )
    st.divider()
    st.subheader("Try an example")
    for label, text in EXAMPLES.items():
        st.button(label, key=f"ex_{label}", on_click=set_example, args=(text,), width="stretch")
    st.divider()
    st.caption(
        "The model was trained on short, standardized CFPB issue phrases. "
        "Free-written text with unfamiliar wording may give unreliable results."
    )

# ---------------------------------------------------------------- main
st.title("🏦 Consumer Financial Complaint Classifier")
st.write(
    "Enter the **issue** of a consumer complaint (for example *Incorrect information on credit report*) "
    "and the model will predict which financial product it relates to."
)

try:
    model, vectorizer = load_artifacts()
except Exception as err:   # missing or incompatible files
    st.error(
        "Could not load the saved model files. Make sure `best_model.pkl` and `tfidf_vectorizer.pkl` "
        "are in the same folder as `app.py` and were created with the same scikit-learn version."
    )
    st.exception(err)
    st.stop()

user_text = st.text_area(
    "Complaint issue text",
    key="user_text",
    height=120,
    placeholder="e.g. Loan servicing, payments, escrow account",
)

col_a, col_b, _ = st.columns([1, 1, 4])
predict_clicked = col_a.button("Predict", type="primary", width="stretch")
col_b.button("Clear", on_click=clear_all, width="stretch")

if predict_clicked:
    if not user_text or not user_text.strip():
        st.session_state["result"] = None
        st.warning("Please enter some text before clicking Predict.")
    else:
        try:
            st.session_state["result"] = predict(user_text, model, vectorizer)
        except Exception as err:
            st.session_state["result"] = None
            st.error("Something went wrong while making the prediction.")
            st.exception(err)

result = st.session_state.get("result")
if result:
    cleaned, known_terms, probs = result
    top_label, top_prob = probs.index[0], probs.iloc[0]

    st.subheader("Result")
    if known_terms == 0:
        st.warning(
            "None of the words in your text were seen during training, so the model has almost no "
            "information to work with. The prediction below is unreliable."
        )

    left, right = st.columns([1, 1.4])
    with left:
        st.metric("Predicted product", top_label)
        st.metric("Confidence", f"{top_prob * 100:.1f}%")
        if known_terms > 0 and top_prob < LOW_CONFIDENCE:
            st.info("Low confidence: the model is unsure. Treat this prediction with caution.")
        st.caption(f"Cleaned text used by the model: `{cleaned}`")
        st.caption(
            "Confidence is the probability estimated by Logistic Regression (`predict_proba`). "
            "It shows how strongly the model favours a class, not a guarantee of correctness."
        )
    with right:
        fig = plot_probabilities(probs)
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Show all probabilities"):
        table = (probs * 100).round(2).rename("Probability (%)").reset_index()
        table.columns = ["Product", "Probability (%)"]
        st.dataframe(table, hide_index=True, width="stretch")

st.divider()
with st.expander("About the 8 product categories"):
    for name in sorted(CATEGORY_INFO):
        st.markdown(f"**{name}**: {CATEGORY_INFO[name]}")
    unknown = [c for c in model.classes_ if c not in CATEGORY_INFO]
    if unknown:
        st.write("Other classes in the model:", ", ".join(unknown))

st.caption(
    "NLP Semester Project: Multiclass Text Classification and Deployment | "
    "Python, scikit-learn, Streamlit | Data: Consumer Financial Protection Bureau"
)
