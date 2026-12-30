from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

from utils.encoding import (
    decode_prediction,
    encode_url,
    load_label_mapping,
    load_vocab,
)
from utils.features import extract_lexical_features
from utils.models import (
    MODELS_DIR,
    load_char_bigru,
    load_char_cnn,
    load_lgb_model,
    predict_proba_lgb,
    predict_proba_torch,
)

MAX_LEN = 200

st.set_page_config(
    page_title="ProgriseKeyURL",
    layout="wide",
)


@st.cache_resource
def get_metadata():
    vocab = load_vocab()
    label_map = load_label_mapping()
    return vocab, label_map


@st.cache_resource
def get_models(vocab_size: int, num_classes: int):
    loaded: Dict[str, object] = {}
    errors: Dict[str, str] = {}

    for name, loader in [
        ("LightGBM", lambda: load_lgb_model()),
        ("CharCNN", lambda: load_char_cnn(vocab_size=vocab_size, num_classes=num_classes)),
        ("CharBiGRU", lambda: load_char_bigru(vocab_size=vocab_size, num_classes=num_classes)),
    ]:
        try:
            loaded[name] = loader()
        except Exception as exc:
            errors[name] = str(exc)

    return loaded, errors


def main() -> None:
    st.title("ProgriseKeyURL — Malicious URL Detector")
    st.caption("Modular inference across LightGBM lexical features, Character CNN, and Character BiGRU.")

    vocab, label_map = get_metadata()
    num_classes = len(label_map)
    models, errors = get_models(vocab_size=len(vocab), num_classes=num_classes)

    with st.sidebar:
        st.header("Model Status")
        for name in ("LightGBM", "CharCNN", "CharBiGRU"):
            if name in models:
                st.success(f"{name}: loaded")
            else:
                st.warning(f"{name}: missing")
        if errors:
            with st.expander("Artifact details"):
                for name, msg in errors.items():
                    st.write(f"**{name}:** {msg}")
        st.divider()
        max_len = st.slider("Sequence max_len", min_value=64, max_value=512, value=MAX_LEN, step=16)
        st.caption(f"Artifacts dir: `{MODELS_DIR}`")

    col_input, col_samples = st.columns([3, 1])
    with col_input:
        url = st.text_input(
            "Enter a URL to analyze",
            value="https://example.com/login",
            placeholder="https://suspicious-domain.example/verify",
        )
    with col_samples:
        st.write("")
        st.write("")
        sample = st.selectbox(
            "Quick samples",
            [
                "(custom)",
                "https://www.google.com",
                "http://192.168.1.1/admin/login.php",
                "https://secure-account-update-verify.example/signin",
            ],
        )
        if sample != "(custom)":
            url = sample

    if st.button("Scan URL", type="primary") and url.strip():
        clean_url = url.strip()
        features = extract_lexical_features(clean_url)
        token_ids = encode_url(clean_url, vocab=vocab, max_len=max_len)

        probs_by_model: Dict[str, np.ndarray] = {}
        if "LightGBM" in models:
            probs_by_model["LightGBM"] = predict_proba_lgb(models["LightGBM"], features)
        if "CharCNN" in models:
            probs_by_model["CharCNN"] = predict_proba_torch(models["CharCNN"], token_ids)
        if "CharBiGRU" in models:
            probs_by_model["CharBiGRU"] = predict_proba_torch(models["CharBiGRU"], token_ids)

        if probs_by_model:
            class_names = [label_map[i] for i in range(num_classes)]
            df_probs = pd.DataFrame(probs_by_model, index=class_names)

            ensemble_probs = np.mean(list(probs_by_model.values()), axis=0)
            best_id = int(np.argmax(ensemble_probs))
            _, best_label = decode_prediction(best_id, label_map)

            m1, m2 = st.columns(2)
            m1.metric("Ensemble Verdict", best_label.upper())
            m2.metric("Mean Confidence", f"{ensemble_probs[best_id]:.1%}")

            st.subheader("Per-Model Class Probabilities")
            st.dataframe(df_probs.style.format("{:.3f}"), use_container_width=True)
            st.bar_chart(df_probs)
        else:
            st.info(
                "No binary weights found in `models/` yet. Drop `lgb_lexical.joblib`, "
                "`char_cnn.pt`, and/or `char_bigru.pt` into `models/` to run predictions."
            )

        with st.expander("Lexical Features & Token Encoding"):
            st.json(features)
            st.write(f"Encoded tokens (first 32 of {len(token_ids)}): `{token_ids[:32]}`")


if __name__ == "__main__":
    main()
