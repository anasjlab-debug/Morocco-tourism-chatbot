import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="Explore Morocco — Travel Assistant",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MAX_LEN = 30
BASE_DIR = Path(__file__).resolve().parent

st.markdown(
    """
    <style>
      .stApp {
        background: linear-gradient(180deg, #070E20 0%, #0A152E 100%);
      }
      .hero-banner {
        position: relative;
        padding: 46px 36px;
        border-radius: 22px;
        overflow: hidden;
        background-image:
          linear-gradient(120deg, rgba(6, 13, 31, 0.88) 10%, rgba(11, 29, 68, 0.60) 60%, rgba(249, 115, 22, 0.25) 100%),
          url("https://images.unsplash.com/photo-1539020140153-e479b8c22e70?auto=format&fit=crop&w=1600&q=80");
        background-size: cover;
        background-position: center;
        border: 1px solid rgba(255, 255, 255, 0.14);
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.35);
        margin-bottom: 22px;
      }
      .hero-kicker {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        background: rgba(249, 115, 22, 0.22);
        border: 1px solid rgba(251, 146, 60, 0.45);
        color: #FED7AA;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 10px;
      }
      .hero-title {
        margin: 0;
        font-size: 2.15rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.2;
      }
      .hero-sub {
        margin: 10px 0 0;
        font-size: 1.02rem;
        color: #E2E8F0;
        max-width: 620px;
      }
      .section-label {
        font-size: 0.9rem;
        font-weight: 600;
        color: #93C5FD;
        margin: 8px 0 10px;
        letter-spacing: 0.3px;
      }
      div[data-testid="stButton"] > button {
        border-radius: 14px;
        border: 1px solid rgba(56, 189, 248, 0.28);
        background: rgba(15, 28, 62, 0.78);
        color: #F8FAFC;
        transition: all 0.2s ease;
        padding: 10px 14px;
        font-weight: 600;
      }
      div[data-testid="stButton"] > button:hover {
        border-color: #F97316;
        background: rgba(249, 115, 22, 0.16);
        color: #FFFFFF;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_path(filename: str) -> str:
    candidates = [
        BASE_DIR / "morocco_chatbot_files" / filename,
        BASE_DIR / filename,
        Path(os.path.join("morocco_chatbot_files", filename)),
        Path(filename),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError(f"File not found: {filename}")


@st.cache_resource
def load_models_and_data():
    model_path = resolve_path("bilstm_intent_model.keras")
    bilstm_model = tf.keras.models.load_model(model_path, compile=False)

    with open(resolve_path("tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(resolve_path("label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)

    kb_df = pd.read_parquet(resolve_path("knowledge_base.parquet"))
    embeddings = np.load(resolve_path("question_embeddings.npy"))
    st_model = SentenceTransformer("all-MiniLM-L6-v2")
    return bilstm_model, tokenizer, label_encoder, kb_df, embeddings, st_model


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join([w for w in text.split() if len(w) > 1])


def generate_reply(user_query: str, assets) -> str:
    bilstm_model, tokenizer, label_encoder, kb_df, embeddings, st_model = assets

    cleaned = clean_text(user_query)
    seq = pad_sequences(
        tokenizer.texts_to_sequences([cleaned]),
        maxlen=MAX_LEN,
        padding="post",
    )
    probs = bilstm_model.predict(seq, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    intent = str(label_encoder.classes_[pred_idx])

    query_emb = st_model.encode([user_query], convert_to_numpy=True)
    subset_indices = (
        kb_df.index[kb_df["intent"] == intent].tolist()
        if "intent" in kb_df.columns
        else []
    )
    if not subset_indices:
        subset_indices = kb_df.index.tolist()

    subset_embeddings = embeddings[subset_indices]
    sims = cosine_similarity(query_emb, subset_embeddings)[0]
    best_local = int(np.argmax(sims))
    best_global = subset_indices[best_local]

    answer_col = "answer" if "answer" in kb_df.columns else kb_df.columns[-1]
    return str(kb_df.loc[best_global, answer_col])


# --- Sidebar بسيطة ---
with st.sidebar:
    st.markdown("## 🧭 Explore Morocco")
    st.caption("Your personal travel guide for cities, monuments, stays & activities.")
    st.divider()

    st.markdown("**Popular Questions**")
    sidebar_prompts = [
        "Best historical monuments in Fes",
        "Luxury riads to stay in Marrakech",
        "Top things to do in Chefchaouen",
        "Tell me about Tetouan medina",
    ]
    for q in sidebar_prompts:
        if st.button(q, use_container_width=True, key=f"sb_{q}"):
            st.session_state["selected_prompt"] = q

    st.divider()
    if st.button("New Conversation", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

# --- بانر سياحي ---
st.markdown(
    """
    <div class="hero-banner">
      <div class="hero-kicker">Morocco Travel Guide</div>
      <div class="hero-title">Discover the Magic of Morocco</div>
      <div class="hero-sub">
        Ask about imperial cities, traditional riads, desert adventures, historical monuments, and local experiences.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- اقتراحات سريعة بالمدن ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown('<div class="section-label">Explore by destination</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    destinations = [
        (col1, "Marrakech", "Recommend luxury hotels or riads in Marrakech."),
        (col2, "Fes", "What are the best monuments to visit in Fes?"),
        (col3, "Chefchaouen", "What activities can I do in Chefchaouen?"),
        (col4, "Tetouan", "Tell me about the city of Tetouan."),
    ]
    for col, city, city_prompt in destinations:
        with col:
            if st.button(f"📍 {city}", use_container_width=True, key=f"city_{city}"):
                st.session_state["selected_prompt"] = city_prompt

# --- تحميل الموديلات في الخلفية ---
try:
    assets = load_models_and_data()
    assets_ok = True
except Exception as exc:
    assets_ok = False
    st.error(f"Could not load assistant data: {exc}")

# --- عرض المحادثة ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask anything about traveling in Morocco...")
if "selected_prompt" in st.session_state:
    prompt = st.session_state.pop("selected_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if assets_ok:
        with st.chat_message("assistant"):
            with st.spinner("Planning your answer..."):
                answer = generate_reply(prompt, assets)
                st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
