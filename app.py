"""
Streamlit app for AI Disease Prediction System

Features:
- Checkbox for each symptom
- Predict Disease button
- Shows predicted disease and probability

Usage:
    streamlit run app.py

"""
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------
# Page configuration
# ---------------------------
st.set_page_config(
    page_title="AI Disease Prediction System",
    page_icon="🩺",
    layout="wide",
)

# ---------------------------
# Custom CSS styling
# ---------------------------
st.markdown(
    """
    <style>
    /* Background and font */
    :root {
        --bg-color: #f6fbfb;
        --card-bg: #ffffff;
        --muted: #64748b;
        --accent: #0ea5a3;
        --accent-dark: #059669;
        --danger: #ef4444;
        --warning: #f59e0b;
    }
    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg-color);
        font-family: 'Segoe UI', Roboto, sans-serif;
    }
    /* Title */
    .title {
        font-size: 28px;
        font-weight: 800;
        color: #0f1724;
        margin-bottom: 0;
    }
    .subtitle {
        color: var(--muted);
        margin-top: 4px;
        margin-bottom: 18px;
        font-size: 14px;
    }
    /* Card */
    .card {
        background: var(--card-bg);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 6px 18px rgba(15,23,42,0.06);
    }
    /* Prediction box */
    .result-card {
        border-radius: 12px;
        padding: 16px;
        color: #0f1724;
    }
    .result-label {
        font-size: 18px;
        font-weight: 700;
    }
    .result-value {
        font-size: 22px;
        font-weight: 800;
        margin-top: 6px;
    }
    /* Button */
    .big-button .stButton>button {
        background: linear-gradient(90deg, #06b6d4, #0ea5a3);
        color: white;
        font-weight: 700;
        padding: 12px 18px;
        border-radius: 10px;
        border: none;
        box-shadow: 0 6px 12px rgba(14,165,163,0.18);
    }
    .big-button .stButton>button:hover {
        filter: brightness(0.95);
    }
    /* Small helpers */
    .muted { color: var(--muted); font-size: 13px; }
    .gap { height: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------
# Helper functions
# ---------------------------
@st.cache_data
def load_model(path="saved_model/model.pkl"):
    """
    Load the saved model. The pickle may contain either:
     - a dict with keys: 'model', 'label_encoder', 'features'
     - or a raw model object (less likely). The function handles dict case primarily.
    Returns: (model, label_encoder, features_list)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at: {path}")

    with open(path, "rb") as f:
        data = pickle.load(f)

    # If saved as a dict (recommended)
    if isinstance(data, dict):
        model = data.get("model")
        le = data.get("label_encoder", None)
        features = data.get("features", None)
    else:
        # If a raw model was saved directly, try to extract attributes.
        model = data
        le = None
        features = None

    # Fallback feature names: keep same order as training expectation (must match)
    if features is None:
        features = [
            "fever", "cough", "headache", "fatigue", "nausea",
            "vomiting", "sore_throat", "chest_pain", "runny_nose", "body_pain"
        ]

    # If label encoder not present but model has classes_, create a pseudo encoder
    if le is None:
        class SimpleLE:
            def __init__(self, classes):
                self.classes_ = np.array(classes)

            def inverse_transform(self, arr):
                return np.array(self.classes_)[arr]

        if hasattr(model, "classes_"):
            le = SimpleLE(model.classes_)
        else:
            # As last resort, create numeric class labels
            le = SimpleLE([str(i) for i in range(10)])

    return model, le, features


def build_header():
    """Render the modern title/header section."""
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:14px">
            <div style="background:linear-gradient(135deg,#06b6d4,#0ea5a3); padding:14px 16px; border-radius:10px; display:flex; align-items:center; justify-content:center; width:56px; height:56px;">
                <div style="font-size:22px; color:white;">🩺</div>
            </div>
            <div>
                <div class="title">AI Disease Prediction System</div>
                <div class="subtitle">Enter your symptoms to predict possible diseases using Machine Learning</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_sidebar():
    """Render the sidebar content including About and Tech stack."""
    st.sidebar.header("About Project")
    st.sidebar.write(
        "This AI system predicts possible diseases based on symptoms using a Decision Tree machine learning model."
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Tech stack")
    st.sidebar.write(
        "- Python\n- Scikit-learn\n- Streamlit\n- Machine Learning"
    )
    st.sidebar.markdown("---")
    st.sidebar.write("Tip: Use the symptom checkboxes and click Predict Disease.")


def build_inputs(features, preset=None):
    """
    Render symptom checkboxes in 3 columns.
    features: list of feature names (snake_case)
    preset: optional dict mapping feature->bool to set defaults
    Returns a dict mapping feature->bool
    """
    st.markdown("")  # spacing
    st.write("### Symptoms")
    cols = st.columns(3)
    inputs = {}
    for i, feat in enumerate(features):
        label = feat.replace("_", " ").title()
        default = False
        if preset and feat in preset:
            default = bool(preset[feat])
        with cols[i % 3]:
            inputs[feat] = st.checkbox(label, value=default)
    return inputs


def render_result_card(pred_label, top_prob):
    """Render a colored result card with predicted disease and probability."""
    pct = top_prob * 100
    # choose color by confidence
    if pct >= 70:
        color = "#059669"  # green
        bg = "#ecfdf5"
    elif pct >= 40:
        color = "#f59e0b"  # amber
        bg = "#fff7ed"
    else:
        color = "#ef4444"  # red
        bg = "#fff1f2"

    html = f"""
    <div class="card result-card" style="background:{bg};">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <div class="result-label">Predicted Disease</div>
                <div class="result-value" style="color:{color};">{pred_label}</div>
            </div>
            <div style="text-align:right;">
                <div class="muted">Probability</div>
                <div style="font-size:18px; font-weight:800">{pct:.1f}%</div>
            </div>
        </div>
        <div style="margin-top:12px; background:#f1f5f9; height:10px; border-radius:8px; overflow:hidden;">
            <div style="width:{pct:.1f}%; height:10px; background:{color};"></div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def make_prediction(model, le, features, inputs):
    """
    Convert inputs into model features, run prediction and return:
    - top_label (string)
    - top_prob (float)
    - prob_series (pd.Series indexed by class label)
    """
    x = np.array([1 if inputs[f] else 0 for f in features]).reshape(1, -1)

    # Try to get probability distribution
    try:
        probs = model.predict_proba(x)[0]
        # Determine class labels
        if hasattr(le, "inverse_transform"):
            # le may expect integer indices; create range indices
            # If label encoder stores classes_, use those
            if hasattr(le, "classes_"):
                classes = list(le.classes_)
            else:
                # fallback numeric labels
                classes = [str(i) for i in range(len(probs))]
        else:
            classes = [str(i) for i in range(len(probs))]
    except Exception:
        # Model does not support predict_proba -> fallback to hard prediction
        pred = model.predict(x)
        probs = np.zeros((len(pred), len(pred)))  # just placeholder
        # assign 100% to predicted class
        if hasattr(le, "inverse_transform"):
            classes = list(le.classes_)
            pred_label = le.inverse_transform(pred)[0]
            probs = np.array([1.0 if c == pred_label else 0.0 for c in classes])
        else:
            classes = [str(i) for i in range(len(pred))]
            probs = np.array([1.0 if i == pred[0] else 0.0 for i in range(len(classes))])

    # normalize in case of tiny numerical issues
    probs = np.array(probs, dtype=float)
    if probs.sum() > 0:
        probs = probs / probs.sum()

    # classes alignment: if le has classes_ attribute use it
    if hasattr(le, "classes_"):
        class_labels = list(le.classes_)
    else:
        class_labels = [str(i) for i in range(len(probs))]

    # Create a series for plotting and ranking
    prob_series = pd.Series(probs, index=class_labels)

    # Get top prediction
    top_idx = prob_series.idxmax()
    top_prob = float(prob_series.max())

    return top_idx, top_prob, prob_series


# ---------------------------
# Main UI layout
# ---------------------------
def main():
    model, le, features = load_model()

    build_sidebar()
    build_header()

    st.markdown("<div class='gap'></div>", unsafe_allow_html=True)

    # Three sections: Header (already built), Symptom Input Section, Prediction Result Section
    # We'll display the input and result side-by-side on wide layout
    input_col, result_col = st.columns([1, 1])

    # Input section
    with input_col:
        with st.container():
            st.markdown('<div class="card">', unsafe_allow_html=True)
            # Optionally provide a preset quick-select area
            st.markdown('**Quick presets**', unsafe_allow_html=True)
            preset_selected = st.selectbox(
                "Choose an example (optional)",
                options=["None", "Flu", "Common Cold", "Migraine", "Food Poisoning", "COVID-19"],
                index=0,
            )
            preset_map = {
                "Flu": {"fever": 1, "cough": 1, "headache": 0, "fatigue": 1, "nausea": 0, "vomiting": 0, "sore_throat": 1, "chest_pain": 0, "runny_nose": 1, "body_pain": 1},
                "Common Cold": {"fever": 0, "cough": 1, "headache": 0, "fatigue": 0, "nausea": 0, "vomiting": 0, "sore_throat": 1, "chest_pain": 0, "runny_nose": 1, "body_pain": 0},
                "Migraine": {"fever": 0, "cough": 0, "headache": 1, "fatigue": 0, "nausea": 0, "vomiting": 0, "sore_throat": 0, "chest_pain": 0, "runny_nose": 0, "body_pain": 0},
                "Food Poisoning": {"fever": 0, "cough": 0, "headache": 0, "fatigue": 1, "nausea": 1, "vomiting": 1, "sore_throat": 0, "chest_pain": 0, "runny_nose": 0, "body_pain": 1},
                "COVID-19": {"fever": 1, "cough": 1, "headache": 1, "fatigue": 1, "nausea": 0, "vomiting": 0, "sore_throat": 1, "chest_pain": 0, "runny_nose": 1, "body_pain": 1},
            }
            preset = None if preset_selected == "None" else preset_map.get(preset_selected, None)

            inputs = build_inputs(features, preset=preset)

            st.markdown("<div class='gap'></div>", unsafe_allow_html=True)

            # Prediction button (large)
            st.markdown('<div class="big-button">', unsafe_allow_html=True)
            predict = st.button("Predict Disease", key="predict_btn")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

    # Result section
    with result_col:
        with st.container():
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.write("### Prediction Result")
            placeholder = st.empty()
            chart_placeholder = st.empty()
            st.markdown("</div>", unsafe_allow_html=True)

    # When predict button clicked -> run prediction and display
    if predict:
        # Keep a spinner for UX
        with st.spinner("Running prediction..."):
            try:
                top_label, top_prob, prob_series = make_prediction(model, le, features, inputs)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                return

        # Render result card
        with result_col:
            render_result_card(top_label, top_prob)

            # Show probabilities as a bar chart
            prob_df = pd.DataFrame({"probability": prob_series})
            # style index for display
            prob_df["probability_percent"] = (prob_df["probability"] * 100).round(1)
            chart_placeholder.write("#### Probability distribution")
            # st.bar_chart works directly with DataFrame
            st.bar_chart(prob_df["probability"])

            st.markdown("<div class='gap'></div>", unsafe_allow_html=True)

            # Show input symptoms list
            st.write("**Input symptoms:**")
            present = [k.replace("_", " ").title() for k, v in inputs.items() if v]
            if present:
                st.write(", ".join(present))
            else:
                st.write("_No symptoms selected_")

            # Small help text
            st.markdown("<div class='gap'></div>", unsafe_allow_html=True)
            st.markdown('<div class="muted">Note: This is a demo app using a pre-trained Decision Tree model. For production usage, use a validated dataset and appropriate clinical review.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
