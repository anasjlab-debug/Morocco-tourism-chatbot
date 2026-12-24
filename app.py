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
    page_title="Morocco Tourism AI Chatbot",
    page_icon="🇲🇦",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_LEN = 30
BASE_DIR = Path(__file__).resolve().parent

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at top right, rgba(14, 165, 233, 0.14), transparent 36%),
                    radial-gradient(circle at bottom left, rgba(249, 115, 22, 0.11), transparent 36%),
                    #060B19;
      }
      .hero-box {
        padding: 20px 24px;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(13, 27, 62, 0.96) 0%, rgba(19, 54, 112, 0.88) 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.32);
        margin-bottom: 16px;
      }
      .hero-title {
        margin: 0;
        font-size: 1.6rem;
        font-weight: 700;
        color: #FFFFFF;
      }
      .hero-sub {
        margin: 6px 0 0;
        font-size: 0.95rem;
        color: #CBD5E1;
      }
      .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 12px;
      }
      .chip {
        padding: 3px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(14, 165, 233, 0.16);
        color: #7DD3FC;
        border: 1px solid rgba(125, 211, 252, 0.32);
      }
      .chip-orange {
        background: rgba(249, 115, 22, 0.16);
        color: #FDBA74;
        border: 1px solid rgba(251, 146, 60, 0.35);
      }
      .meta-box {
        margin-top: 8px;
        padding: 8px 12px;
        border-radius: 10px;
        background: rgba(13, 27, 62, 0.78);
        border-left: 3px solid #F97316;
        color: #E2E8F0;
        font-size: 0.85rem;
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
    raise FileNotFoundError(
        f"Fichier introuvable : {filename} (vérifiez la racine du dépôt ou morocco_chatbot_files/)"
    )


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


def generate_reply(user_query: str, assets, filter_intent: bool = True):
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
    confidence = float(probs[pred_idx])

    query_emb = st_model.encode([user_query], convert_to_numpy=True)

    if filter_intent and "intent" in kb_df.columns:
        subset_indices = kb_df.index[kb_df["intent"] == intent].tolist()
    else:
        subset_indices = []

    if not subset_indices:
        subset_indices = kb_df.index.tolist()

    subset_embeddings = embeddings[subset_indices]
    sims = cosine_similarity(query_emb, subset_embeddings)[0]
    best_local = int(np.argmax(sims))
    best_global = subset_indices[best_local]
    sim_score = float(sims[best_local])

    answer_col = "answer" if "answer" in kb_df.columns else kb_df.columns[-1]
    answer_text = str(kb_df.loc[best_global, answer_col])
    return answer_text, intent, confidence, sim_score


# --- Barre latérale ---
with st.sidebar:
    st.title("🇲🇦 Morocco Travel AI")
    st.markdown("**Module :** Intelligence Artificielle Avancée")
    st.markdown("**Établissement :** EST Tétouan (IDD - S3)")
    st.divider()

    filter_by_intent = st.toggle("Filtrer par intention Bi-LSTM", value=True)
    show_meta = st.toggle("Afficher confiance & similarité", value=True)

    st.subheader("Architecture IA")
    st.info(
        "1. **Bi-LSTM** : Détection de l'intention touristique.\n"
        "2. **Transformer (`MiniLM-L6-v2`)** : Recherche sémantique dans la base de connaissances."
    )

    st.subheader("Exemples de questions")
    examples = [
        "What are the best monuments to visit in Fes?",
        "Recommend luxury hotels or riads in Marrakech.",
        "What activities can I do in Chefchaouen?",
        "Tell me about the city of Tetouan.",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["selected_prompt"] = ex

    st.divider()
    if st.button("Effacer la conversation", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

# --- Zone principale ---
st.markdown(
    """
    <div class="hero-box">
      <div class="hero-title">Assistant Touristique Intelligent du Maroc</div>
      <div class="hero-sub">Découvrez les villes, monuments, hébergements et activités touristiques au Maroc.</div>
      <div class="chip-row">
        <span class="chip">Bi-LSTM Intent</span>
        <span class="chip">MiniLM-L6-v2</span>
        <span class="chip chip-orange">Cosine Retrieval</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    assets = load_models_and_data()
    assets_ok = True
except Exception as exc:
    assets_ok = False
    st.error(f"Erreur de chargement des fichiers : {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Bonjour ! Posez-moi vos questions (en anglais) sur les **villes**, **monuments**, **hébergements** ou **activités touristiques** au Maroc.",
            "meta": None,
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta") and show_meta:
            st.markdown(f'<div class="meta-box">{msg["meta"]}</div>', unsafe_allow_html=True)

prompt = st.chat_input("Posez votre question sur le tourisme au Maroc...")
if "selected_prompt" in st.session_state:
    prompt = st.session_state.pop("selected_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "meta": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    if assets_ok:
        with st.chat_message("assistant"):
            with st.spinner("Analyse par Bi-LSTM et recherche sémantique..."):
                answer, intent, conf, sim = generate_reply(
                    prompt,
                    assets,
                    filter_intent=filter_by_intent,
                )
                meta_info = (
                    f"Intention détectée (Bi-LSTM) : <b>{intent}</b> ({conf * 100:.1f}%) "
                    f"| Pertinence sémantique (Transformer) : <b>{sim * 100:.1f}%</b>"
                )
                if conf < 0.65:
                    st.warning("Confiance d'intention faible : essayez de préciser la ville ou la catégorie.")
                st.markdown(answer)
                if show_meta:
                    st.markdown(f'<div class="meta-box">{meta_info}</div>', unsafe_allow_html=True)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "meta": meta_info,
                }
            )
