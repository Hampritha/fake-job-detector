# job.py
# Streamlit Fake Job Detector — ONNX DistilBERT inference (if available) + fallback SVM pipeline
# Works on Windows + Python 3.12 (no PyTorch, no TensorFlow).
#
# Required pip packages:
# pip install streamlit pandas numpy scikit-learn joblib onnxruntime transformers

import os
import re
import json
import base64
import joblib
import tempfile
from hashlib import sha256
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

import streamlit as st
from PIL import Image

import streamlit as st
from PIL import Image





# Optional: tokenizer + onnxruntime (only required if you want ONNX inference)
try:
    from transformers import AutoTokenizer
    import onnxruntime as ort
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

    

# ---------------------------
# Config / paths
# ---------------------------
st.set_page_config(page_title="Fake Job Detector (ONNX + SVM fallback)", layout="wide")
MODEL_DIR = "models"
ONNX_PATH = os.path.join(MODEL_DIR, "distilbert.onnx")   # place your ONNX model here
TOKENIZER_NAME = "distilbert-base-uncased"               # tokenizer to use with ONNX model
SVM_PIPELINE_PATH = os.path.join(MODEL_DIR, "svm_pipeline.pkl")
os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------------------
# Small CSS
# ---------------------------
# --------------------------
# GLOBAL DARK UI CSS (FINAL)
# --------------------------

st.markdown("""
<style>

html, body {
    background-color: #0d0f12 !important;
}

.block-container {
    padding-top: 1rem !important;
    margin-top: 0 !important;
}

header, .css-18e3th9, .css-1d391kg {
    background: transparent !important;
}

.css-1kyxreq {
    padding-top: 0 !important;
}

.logo-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    margin-top: 0px;
}

.logo-img {
    width: 50px;
    margin-bottom: 0;
}

.app-title {
    text-align: center;
    font-size: 32px;
    font-weight: 700;
    color: white;
    margin-top: 10px;
    margin-bottom: 20px;
}

/* Remove unwanted blank boxes Streamlit creates */
div[data-testid="stVerticalBlock"] > div:empty {
    display: none !important;
}
            
</style>
""", unsafe_allow_html=True)


import streamlit as st
from PIL import Image
import base64

# --------------------------
# CONFIGURE LOGO SIZE HERE
# --------------------------
logo_width = 200  # adjust width in pixels
logo_height = 100 # adjust height in pixels

# Load image and convert to base64
def get_base64_image(image_path):
    with open(image_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

img_base64 = get_base64_image("logo.png")

# Display logo centered with fixed width and height
st.markdown(f"""
<div style="text-align:center;">
    <img src="data:image/png;base64,{img_base64}" width="{logo_width}" height="{logo_height}">
    <h1 style="margin-top: 10px;">Job Application Scam Detector</h1>
</div>
""", unsafe_allow_html=True)

# ---------------------------
# Utilities (cleaning, gibberish detection)
# ---------------------------
USERS_FILE = "users.json"
FEEDBACK_FILE = "feedback.csv"

def hash_pass(password):
    return sha256(password.encode()).hexdigest()

def load_users():
    try:
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    except:
        return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

def save_feedback(row):
    df = pd.DataFrame([row])
    try:
        if not os.path.exists(FEEDBACK_FILE):
            df.to_csv(FEEDBACK_FILE, index=False)
        else:
            df.to_csv(FEEDBACK_FILE, mode="a", header=False, index=False)
    except Exception as e:
        st.warning(f"Unable to save feedback: {e}")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def detect_gibberish(text):
    text_alpha = re.sub(r'[^a-z]', '', text.lower())
    if len(text_alpha) < 3:
        return True
    vowels = sum(1 for c in text_alpha if c in "aeiou")
    if len(text_alpha) > 0 and (vowels / len(text_alpha) < 0.14):
        return True
    if re.search(r"(.)\1{4,}", text_alpha):
        return True
    return False

# ---------------------------
# Auth UI (simple)
# ---------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "show_register" not in st.session_state:
    st.session_state.show_register = False

def show_login():
    users = load_users()
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔐 Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Login"):
            if username in users and users[username]["password_hash"] == hash_pass(password):
                st.success("Logged in successfully!")
                st.session_state.logged_in = True
                st.session_state.username = username
            else:
                st.error("❌ Invalid username or password")
    with col2:
        if st.button("Register"):
            st.session_state.show_register = True
    st.markdown('</div>', unsafe_allow_html=True)

def show_register():
    users = load_users()
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🆕 Register")
    new_user = st.text_input("Choose Username")
    new_pass = st.text_input("Choose Password", type="password")
    confirm_pass = st.text_input("Confirm Password", type="password")
    if st.button("Create Account"):
        if new_user.strip() == "" or new_pass.strip() == "":
            st.warning("Fill all fields")
        elif new_pass != confirm_pass:
            st.error("Passwords do not match")
        else:
            users[new_user] = {"password_hash": hash_pass(new_pass)}
            save_users(users)
            st.success("Account created! Please login.")
            st.session_state.show_register = False
    st.markdown('</div>', unsafe_allow_html=True)

if not st.session_state.logged_in:
    if st.session_state.show_register:
        show_register()
    else:
        show_login()
    st.stop()

# ---------------------------
# Synthetic data generator (balanced)
# ---------------------------
def generate_training_data(n_each=700):
    real_samples = [
        "We are hiring an experienced software engineer with skills in Python and Django. Must have 2+ years experience.",
        "Looking for a data analyst to analyze sales and produce reports. Proficiency in SQL and Excel is required.",
        "Hiring frontend developer experienced in React, HTML and CSS. Strong communication skills needed.",
        "Recruiting HR executive with experience in technical hiring and onboarding.",
        "Seeking backend developer familiar with AWS, Docker and microservices."
    ]
    fake_samples = [
        "Earn 1 lakh per week by doing simple typing job. Send WhatsApp number to join and pay a refundable registration fee.",
        "You will receive money in your bank account. Share ATM PIN for verification. Instant join, no interview.",
        "No experience required. Work 5 minutes daily and get guaranteed income. Contact only on Telegram.",
        "Home-based job, guaranteed income with bonus. Quick money, limited seats. Share personal details to start.",
        "Apply now to get free phone and cash reward. Send your Aadhaar and bank details for activation."
    ]
    real_data = []
    fake_data = []
    for i in range(n_each):
        r = real_samples[i % len(real_samples)]
        r_var = r + (" Competitive salary." if i%2==0 else " Apply via careers page.")
        real_data.append([clean_text(r_var), 0])
        f = fake_samples[i % len(fake_samples)]
        f_var = f + (" Join now!" if i%2==0 else " Limited time offer.")
        fake_data.append([clean_text(f_var), 1])
    df = pd.DataFrame(real_data + fake_data, columns=["text", "label"])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

# ---------------------------
# SVM pipeline build / train / load
# ---------------------------
def build_and_train_svm(df, save_path=SVM_PIPELINE_PATH):
    X = df["text"]
    y = df["label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    vect = TfidfVectorizer(stop_words="english", max_features=8000)
    X_train_vec = vect.fit_transform(X_train)
    X_test_vec = vect.transform(X_test)
    clf = LogisticRegression(max_iter=400)
    clf.fit(X_train_vec, y_train)
    # save pipeline components together
    joblib.dump({"vectorizer": vect, "clf": clf}, save_path)
    preds = clf.predict(X_test_vec)
    report = classification_report(y_test, preds, zero_division=0)
    return report

def load_svm(save_path=SVM_PIPELINE_PATH):
    if not os.path.exists(save_path):
        return None
    try:
        d = joblib.load(save_path)
        return d["vectorizer"], d["clf"]
    except Exception:
        return None

# ---------------------------
# ONNX inference helper (if ONNX + tokenizer present)
# ---------------------------
onnx_session = None
tokenizer = None
onnx_input_names = None
onnx_output_name = None

def try_load_onnx(onnx_path=ONNX_PATH, tokenizer_name=TOKENIZER_NAME):
    global onnx_session, tokenizer, onnx_input_names, onnx_output_name
    if not TRANSFORMERS_AVAILABLE:
        return False, "transformers or onnxruntime not installed"
    if not os.path.exists(onnx_path):
        return False, f"ONNX file not found at {onnx_path}"
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        # create session with CPU provider
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        onnx_session = sess
        onnx_input_names = [i.name for i in sess.get_inputs()]
        # pick first real output name
        out_names = [o.name for o in sess.get_outputs()]
        onnx_output_name = out_names[0] if out_names else None
        return True, "ONNX loaded"
    except Exception as e:
        return False, str(e)

def predict_with_onnx_single(text):
    """
    Tokenize with HuggingFace tokenizer -> feed numpy arrays into OnnxSession -> softmax on logits
    Returns prob_fake (prob label==1)
    """
    global onnx_session, tokenizer
    if onnx_session is None or tokenizer is None:
        raise RuntimeError("ONNX session or tokenizer not loaded")
    cleaned = clean_text(text)
    tok = tokenizer(cleaned, truncation=True, padding="max_length", max_length=128, return_tensors="np")
    # Build feed dict from session input names
    feed = {}
    for name in onnx_input_names:
        if name in tok:
            feed[name] = tok[name]
        else:
            # Some ONNX exports expect 'input_ids' or 'attention_mask' etc. map common names
            if "input_ids" in tok and "input_ids" in name:
                feed[name] = tok["input_ids"]
            elif "attention_mask" in tok and "attention_mask" in name:
                feed[name] = tok["attention_mask"]
            elif "token_type_ids" in tok and "token_type_ids" in name:
                feed[name] = tok["token_type_ids"]
    # run
    out = onnx_session.run([onnx_output_name], feed)[0]
    # out shape -> (1, num_labels) typically; if (1,) treat as probability for label 1
    logits = np.array(out).squeeze()
    if logits.ndim == 0:
        # single value (probability)
        prob_fake = float(logits)
    else:
        # apply softmax
        exps = np.exp(logits - np.max(logits))
        probs = exps / exps.sum()
        # label 1 is index 1
        prob_fake = float(probs[1]) if probs.shape[0] > 1 else float(probs[0])
    return prob_fake

# ---------------------------
# Load models on startup if available
# ---------------------------
svm_loaded = False
svm_vect, svm_clf = None, None
if os.path.exists(SVM_PIPELINE_PATH):
    res = load_svm(SVM_PIPELINE_PATH)
    if res:
        svm_vect, svm_clf = res
        svm_loaded = True

onnx_available, onnx_msg = try_load_onnx(ONNX_PATH)

# ---------------------------
# Training UI: SVM (fast) + ONNX instructions
# ---------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("🕵️ Training / Model options")

col_a, col_b = st.columns([2,3])
with col_a:
    st.write("SVM fallback (fast) — train locally if ONNX not available")
    if st.button("Train SVM (TF-IDF + LogisticRegression)"):
        st.info("Generating balanced synthetic dataset and training SVM...")
        df = generate_training_data(n_each=800)  # 1600 samples
        report = build_and_train_svm(df)
        st.text("Training complete. Test classification report:")
        st.text(report)
        st.success("SVM pipeline saved.")
        # reload
        svm_vect, svm_clf = load_svm()
        svm_loaded = svm_vect is not None and svm_clf is not None

with col_b:
    st.write("ONNX DistilBERT (recommended if you add ONNX file)")
    st.write(f"ONNX status: {'loaded' if onnx_available else 'not loaded'} — {onnx_msg}")
    st.markdown("""
    **To use ONNX DistilBERT** (optional, recommended for best contextual accuracy):
    1. Download an exported DistilBERT ONNX model (compatible with HuggingFace tokenizers) and put it at: `models/distilbert.onnx`
    2. Make sure you have `onnxruntime` and `transformers` installed (`pip install onnxruntime transformers`).
    3. The app will auto-load the ONNX file on startup (or when you press this button).
    """)
    if st.button("Try reload ONNX now"):
        onnx_available, onnx_msg = try_load_onnx(ONNX_PATH)
        st.write("ONNX load:", onnx_available, onnx_msg)
st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------
# Job check UI
# ---------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("📝 Check a Job Posting")

job_title = st.text_input("Job Title")
job_desc = st.text_area("Job Description")
job_req = st.text_area("Requirements (Optional)")

if st.button("Analyze Job"):
    full = f"{job_title} {job_desc} {job_req}"
    cleaned = clean_text(full)

    # simple gibberish detection
    if detect_gibberish(cleaned):
        st.error("❌ Detected gibberish — classified as FAKE")
    else:
        # Prefer ONNX if available
        if onnx_available:
            try:
                prob_fake = predict_with_onnx_single(cleaned)
                prob_real = 1.0 - prob_fake
                if prob_fake >= 0.5:
                    st.error(f"🚨 FAKE JOB — Confidence: {prob_fake*100:.2f}% (ONNX DistilBERT)")
                else:
                    st.success(f"✔ REAL JOB — Confidence: {prob_real*100:.2f}% (ONNX DistilBERT)")
            except Exception as e:
                st.warning(f"ONNX prediction failed: {e}. Falling back to SVM if available.")
                onnx_available = False  # turn off for this run
        # fallback to SVM if ONNX not available or failed
        if (not onnx_available):
            if svm_loaded and svm_vect is not None and svm_clf is not None:
                vec = svm_vect.transform([cleaned])
                prob_fake = float(svm_clf.predict_proba(vec)[0][1])
                prob_real = 1.0 - prob_fake
                if prob_fake >= 0.5:
                    st.error(f"🚨 FAKE JOB — Confidence: {prob_fake*100:.2f}% (SVM fallback)")
                else:
                    st.success(f"✔ REAL JOB — Confidence: {prob_real*100:.2f}% (SVM fallback)")
            else:
                st.error("⚠ No model available. Train SVM or add an ONNX model (see instructions above).")

    st.info("""### Why this result?
- ONNX DistilBERT (if present) gives contextual understanding — best for tricky scams.
- SVM fallback uses TF-IDF + keyword patterns — fast and reliable for clear scam phrases.
- Common scam signals: 'registration fee', 'WhatsApp only', phone/Aadhaar requests, guaranteed income, ATM PIN, instant join.
""")
st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------
# Feedback UI
# ---------------------------
st.subheader("👍 Give Your Feedback")
col1, col2, col3, col4, col5 = st.columns(5)
emoji_clicked = None
with col1: emoji_clicked = "😄" if st.button("😄") else emoji_clicked
with col2: emoji_clicked = "🙂" if st.button("🙂") else emoji_clicked
with col3: emoji_clicked = "😐" if st.button("😐") else emoji_clicked
with col4: emoji_clicked = "😕" if st.button("😕") else emoji_clicked
with col5: emoji_clicked = "😡" if st.button("😡") else emoji_clicked

if emoji_clicked:
    st.success(f"Thank you for your feedback {emoji_clicked}!")

feedback_text = st.text_area("Write your feedback:", value="", key="feedback_box")
if st.button("Submit Feedback"):
    if feedback_text.strip():
        save_feedback({"username": st.session_state.username, "feedback": feedback_text, "timestamp": str(datetime.now())})
        st.success("Thank you! Feedback saved.")
    else:
        st.warning("Please write something before submitting.")

# Optional: show sample dataset
if st.checkbox("Show sample training rows"):
    df = generate_training_data(n_each=5)
    st.write(df.head())

# End of file
