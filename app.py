import os
import re
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Morocco Tourism AI Chatbot",
    page_icon="🇲🇦",
    layout="wide"
)

MAX_LEN = 30

def resolve_path(filename):
    p1 = os.path.join("morocco_chatbot_files", filename)
    if os.path.exists(p1):
        return p1
    if os.path.exists(filename):
        return filename
    raise FileNotFoundError(f"Fichier introuvable : {filename} (vérifiez le dossier morocco_chatbot_files/ sur GitHub)")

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

bilstm_model, tokenizer, label_encoder, kb_df, embeddings, st_model = load_models_and_data()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join([w for w in text.split() if len(w) > 1])

def generate_reply(user_query):
    cleaned = clean_text(user_query)
    seq = pad_sequences(tokenizer.texts_to_sequences([cleaned]), maxlen=MAX_LEN, padding="post")
    probs = bilstm_model.predict(seq, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    intent = label_encoder.classes_[pred_idx]
    confidence = float(probs[pred_idx])

    query_emb = st_model.encode([user_query], convert_to_numpy=True)
    subset_indices = kb_df.index[kb_df["intent"] == intent].tolist()
    subset_embeddings = embeddings[subset_indices]

    sims = cosine_similarity(query_emb, subset_embeddings)[0]
    best_local = int(np.argmax(sims))
    best_global = subset_indices[best_local]
    sim_score = float(sims[best_local])

    return kb_df.loc[best_global, "answer"], intent, confidence, sim_score

# --- Barre latérale ---
with st.sidebar:
    st.title("🇲🇦 Morocco Travel AI")
    st.markdown("**Module :** Intelligence Artificielle Avancée")
    st.markdown("**Établissement :** EST Tétouan (IDD - S3)")
    st.divider()
    st.subheader("Architecture IA")
    st.info(
        "1. **Bi-LSTM** : Détection de l'intention touristique.\n"
        "2. **Transformer (`MiniLM-L6-v2`)** : Recherche sémantique dans le dataset Hugging Face."
    )
    st.subheader("Exemples de questions")
    examples = [
        "What are the best monuments to visit in Fes?",
        "Recommend luxury hotels or riads in Marrakech.",
        "What activities can I do in Chefchaouen?",
        "Tell me about the city of Tetouan."
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["selected_prompt"] = ex

# --- Zone principale ---
st.title("Assistant Touristique Intelligent du Maroc")
st.caption("Découvrez les villes, monuments, hébergements et activités touristiques au Maroc.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Bonjour ! Posez-moi vos questions (en anglais) sur les **villes**, **monuments**, **hébergements** ou **activités touristiques** au Maroc.",
            "meta": None
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

prompt = st.chat_input("Posez votre question sur le tourisme au Maroc...")
if "selected_prompt" in st.session_state:
    prompt = st.session_state.pop("selected_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt, "meta": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyse par Bi-LSTM et recherche sémantique..."):
            answer, intent, conf, sim = generate_reply(prompt)
            meta_info = f"Intention détectée (Bi-LSTM) : **{intent}** ({conf*100:.1f}%) | Pertinence sémantique (Transformer) : **{sim*100:.1f}%**"
            st.markdown(answer)
            st.caption(meta_info)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "meta": meta_info
    })
