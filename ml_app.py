import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.metrics import classification_report

MODEL_PATH = Path(__file__).parent / "random_forest_tuned_model.pkl"

st.set_page_config(page_title="Ransomware Detector", page_icon="===", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()
FEATURES = list(model.feature_names_in_)  # the 28 columns the pipeline was trained on

st.title("=== Ransomware vs. Goodware Event Classifier")
st.caption(
    "Tuned Random Forest trained on the SILRAD dataset. "
    "Input rows must already be fastText-encoded, exactly like the training CSV."
)

with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Ransomware threshold", 0.05, 0.95, 0.50, 0.05,
        help="Lower = catch more ransomware (higher recall) but more false alarms.",
    )
    with st.expander("Expected columns"):
        st.write(FEATURES)

file = st.file_uploader("Upload a CSV of encoded events", type="csv")

if file is None:
    st.info("Upload a CSV with the 28 feature columns. A `class` column is optional.")
    st.stop()

df = pd.read_csv(file)
missing = [c for c in FEATURES if c not in df.columns]
if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

X = df[FEATURES].apply(pd.to_numeric, errors="coerce")  # same order as training
proba = model.predict_proba(X)[:, 1]
pred = (proba >= threshold).astype(int)

out = df.copy()
out["ransomware_probability"] = proba.round(4)
out["prediction"] = pd.Series(pred).map({0: "Goodware", 1: "Ransomware"}).values

c1, c2, c3 = st.columns(3)
c1.metric("Events scored", f"{len(out):,}")
c2.metric("Flagged as ransomware", f"{int(pred.sum()):,}")
c3.metric("Flagged share", f"{pred.mean():.1%}")

st.subheader("Predictions")
st.dataframe(out.sort_values("ransomware_probability", ascending=False), use_container_width=True)

if "class" in df.columns:
    st.subheader("Evaluation against the `class` column")
    st.code(classification_report(
        df["class"], pred, labels=[0, 1],
        target_names=["Goodware", "Ransomware"], zero_division=0,
    ))

st.download_button("Download results", out.to_csv(index=False), "predictions.csv", "text/csv")
