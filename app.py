import os
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="Royaume du Maroc — Concierge Voyage",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MAX_LEN = 30
BASE_DIR = Path(__file__).resolve().parent

DESTINATIONS = [
    {
        "city": "Marrakech",
        "tag": "Ville Ocre",
        "prompt": "Recommend luxury hotels or riads in Marrakech.",
        "img": "https://images.unsplash.com/photo-1597212618440-806262de4f6b?auto=format&fit=crop&w=900&q=80",
    },
    {
        "city": "Fes",
        "tag": "Cité Impériale",
        "prompt": "What are the best monuments to visit in Fes?",
        "img": "https://images.unsplash.com/photo-1548013146-72479768bada?auto=format&fit=crop&w=900&q=80",
    },
    {
        "city": "Chefchaouen",
        "tag": "Perle Bleue",
        "prompt": "What activities can I do in Chefchaouen?",
        "img": "https://images.unsplash.com/photo-1553899017-5e76953013b0?auto=format&fit=crop&w=900&q=80",
    },
    {
        "city": "Tetouan",
        "tag": "Colombe Blanche",
        "prompt": "Tell me about the city of Tetouan.",
        "img": "https://images.unsplash.com/photo-1570077188670-e3a8d69ac5ff?auto=format&fit=crop&w=900&q=80",
    },
]

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

      :root {
        --bg-deep: #060B18;
        --bg-card: #0D1B3A;
        --gold: #F59E0B;
        --terracotta: #EA580C;
        --cyan: #38BDF8;
        --text-main: #F8FAFC;
        --text-muted: #CBD5E1;
      }

      .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background:
          radial-gradient(900px circle at 8% -10%, rgba(234, 88, 12, 0.16), transparent 45%),
          radial-gradient(900px circle at 92% 0%, rgba(56, 189, 248, 0.14), transparent 45%),
          linear-gradient(180deg, #050914 0%, #071024 55%, #050914 100%);
        color: var(--text-main);
      }

      /* شريط علوي مستوحى من الهوية المغربية */
      .top-ribbon {
        height: 4px;
        width: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #991B1B 0%, #EA580C 35%, #F59E0B 65%, #0284C7 100%);
        margin-bottom: 18px;
        box-shadow: 0 0 18px rgba(234, 88, 12, 0.45);
      }

      /* بانر سينمائي */
      .cinema-hero {
        position: relative;
        min-height: 310px;
        border-radius: 26px;
        overflow: hidden;
        padding: 46px 42px;
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        background-image:
          linear-gradient(105deg, rgba(5, 9, 20, 0.92) 0%, rgba(9, 24, 56, 0.68) 55%, rgba(234, 88, 12, 0.22) 100%),
          url("https://images.unsplash.com/photo-1539020140153-e479b8c22e70?auto=format&fit=crop&w=1800&q=85");
        background-size: cover;
        background-position: center 42%;
        border: 1px solid rgba(255, 255, 255, 0.14);
        box-shadow: 0 28px 65px rgba(0, 0, 0, 0.55);
        animation: fadeUp 0.7s cubic-bezier(0.22, 1, 0.36, 1) both;
      }

      .cinema-hero::after {
        content: "";
        position: absolute;
        inset: 0;
        pointer-events: none;
        background-image: radial-gradient(rgba(255,255,255,0.08) 1px, transparent 0);
        background-size: 24px 24px;
        opacity: 0.35;
      }

      .hero-badge {
        position: relative;
        z-index: 2;
        display: inline-flex;
        align-items: center;
        gap: 8px;
        width: fit-content;
        padding: 6px 14px;
        border-radius: 999px;
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(251, 191, 36, 0.42);
        color: #FDE68A;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 14px;
      }

      .pulse-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #F59E0B;
        box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7);
        animation: pulseRing 2.2s infinite;
      }

      .cinema-title {
        position: relative;
        z-index: 2;
        font-family: 'Cormorant Garamond', serif;
        font-size: clamp(2.2rem, 4.2vw, 3.5rem);
        font-weight: 700;
        line-height: 1.05;
        color: #FFFFFF;
        margin: 0;
        text-shadow: 0 6px 24px rgba(0, 0, 0, 0.5);
      }

      .cinema-sub {
        position: relative;
        z-index: 2;
        margin-top: 12px;
        max-width: 610px;
        font-size: 1.02rem;
        line-height: 1.6;
        color: #E2E8F0;
      }

      .section-heading {
        font-family: 'Cormorant Garamond', serif;
        font-size: 1.65rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 26px 0 12px;
        letter-spacing: 0.02em;
        animation: fadeUp 0.65s ease both;
      }

      /* بطاقات المدن */
      .dest-card {
        position: relative;
        height: 185px;
        border-radius: 20px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 14px 30px rgba(0, 0, 0, 0.35);
        transition: transform 0.38s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.38s ease, box-shadow 0.38s ease;
        animation: fadeUp 0.75s ease both;
      }

      .dest-card:hover {
        transform: translateY(-6px);
        border-color: rgba(251, 191, 36, 0.65);
        box-shadow: 0 22px 44px rgba(234, 88, 12, 0.22);
      }

      .dest-card img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        transition: transform 0.55s cubic-bezier(0.22, 1, 0.36, 1);
      }

      .dest-card:hover img {
        transform: scale(1.08);
      }

      .dest-overlay {
        position: absolute;
        inset: 0;
        padding: 18px;
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        background: linear-gradient(180deg, transparent 25%, rgba(5, 9, 20, 0.92) 100%);
      }

      .dest-tag {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #FCD34D;
        font-weight: 600;
      }

      .dest-name {
        font-family: 'Cormorant Garamond', serif;
        font-size: 1.55rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.1;
      }

      /* أزرار Streamlit */
      div[data-testid="stButton"] > button {
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        background: rgba(13, 27, 58, 0.72);
        backdrop-filter: blur(8px);
        color: #F8FAFC;
        font-weight: 600;
        padding: 10px 14px;
        transition: all 0.25s ease;
      }

      div[data-testid="stButton"] > button:hover {
        border-color: #F59E0B;
        background: linear-gradient(135deg, rgba(234, 88, 12, 0.28), rgba(14, 165, 233, 0.22));
        transform: translateY(-2px);
        color: #FFFFFF;
      }

      /* فقاعات المحادثة */
      div[data-testid="stChatMessage"] {
        border-radius: 20px;
        padding: 12px 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        background: rgba(13, 27, 58, 0.55);
        backdrop-filter: blur(10px);
        animation: fadeUp 0.35s ease both;
      }

      div[data-testid="stChatInput"] textarea {
        border-radius: 16px !important;
      }

      @keyframes fadeUp {
        from {
          opacity: 0;
          transform: translateY(14px);
        }
        to {
          opacity: 1;
          transform: translateY(0);
        }
      }

      @keyframes pulseRing {
        0% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7); }
        70% { box-shadow: 0 0 0 9px rgba(245, 158, 11, 0); }
        100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0); }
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
    raise FileNotFoundError(f"Missing resource: {filename}")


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


def stream_text(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.018)


# --- Sidebar خفيفة ---
with st.sidebar:
    st.markdown("### ✦ Voyage Maroc")
    st.caption("Curated city guides, heritage & stays.")
    st.divider()
    for d in DESTINATIONS:
        if st.button(f"Explore {d['city']}", use_container_width=True, key=f"sb_{d['city']}"):
            st.session_state["selected_prompt"] = d["prompt"]
    st.divider()
    if st.button("Reset Chat", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

# --- شريط علوي + بانر ---
st.markdown('<div class="top-ribbon"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="cinema-hero">
      <div class="hero-badge"><span class="pulse-dot"></span>Royaume du Maroc</div>
      <h1 class="cinema-title">Where Ancient Medinas Meet Golden Horizons</h1>
      <p class="cinema-sub">
        Your private travel concierge for imperial cities, hidden riads, coastal escapes, and timeless Moroccan heritage.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- بطاقات المدن قبل بدء المحادثة ---
if not st.session_state.messages:
    st.markdown('<div class="section-heading">Signature Destinations</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    for col, d in zip(cols, DESTINATIONS):
        with col:
            st.markdown(
                f"""
                <div class="dest-card">
                  <img src="{d['img']}" alt="{d['city']}" />
                  <div class="dest-overlay">
                    <span class="dest-tag">{d['tag']}</span>
                    <span class="dest-name">{d['city']}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            if st.button(f"Discover {d['city']}", use_container_width=True, key=f"card_{d['city']}"):
                st.session_state["selected_prompt"] = d["prompt"]

# --- تحميل الموديلات ---
try:
    assets = load_models_and_data()
    assets_ok = True
except Exception as exc:
    assets_ok = False
    st.error(f"Unable to load travel guide data: {exc}")

# --- عرض المحادثة ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask about riads, monuments, itineraries, or cities...")
if "selected_prompt" in st.session_state:
    prompt = st.session_state.pop("selected_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if assets_ok:
        with st.chat_message("assistant"):
            with st.spinner("Curating your recommendation..."):
                answer = generate_reply(prompt, assets)
            st.write_stream(stream_text(answer))
        st.session_state.messages.append({"role": "assistant", "content": answer})
