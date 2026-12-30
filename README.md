@'
# ProgriseKeyURL

Modular malicious URL detection system migrated from Google Colab to a local Streamlit application. The project compares and ensembles predictions across lexical and character-sequence models over four URL classes: `benign`, `defacement`, `malware`, and `phishing`.

## Models

- **LightGBM (`lgb_lexical.joblib`)**: Gradient boosted decision trees trained on engineered lexical and structural URL features (`utils/features.py`).
- **CharCNN (`char_cnn.pt`)**: 1D character-level convolutional neural network with multi-scale kernels (`(3, 5, 7)`), `emb` embedding layer, and max pooling (`utils/models.py`).
- **CharBiGRU (`char_bigru.pt`)**: Bidirectional character-level GRU sequence model (`utils/models.py`).

## Repository Structure

```text
ProgriseKeyURL/
|-- .streamlit/
|   `-- config.toml
|-- models/
|   |-- label_mapping.json
|   |-- vocab.json
|   |-- char_bigru.pt       # local only (gitignored)
|   |-- char_cnn.pt         # local only (gitignored)
|   `-- lgb_lexical.joblib  # local only (gitignored)
|-- notebooks/
|   `-- MLFINALPROJECT.ipynb
|-- utils/
|   |-- __init__.py
|   |-- encoding.py
|   |-- features.py
|   `-- models.py
|-- app.py
|-- requirements.txt
`-- README.md
