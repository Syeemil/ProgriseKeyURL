import json
from pathlib import Path
from typing import Dict, List, Tuple

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def load_vocab(vocab_path: Path = MODELS_DIR / "vocab.json") -> Dict[str, int]:
    with open(vocab_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("stoi", data)


def load_label_mapping(mapping_path: Path = MODELS_DIR / "label_mapping.json") -> Dict[int, str]:
    with open(mapping_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if "id2label" in raw:
        return {int(k): v for k, v in raw["id2label"].items()}
    if "label2id" in raw:
        return {int(v): k for k, v in raw["label2id"].items()}
    return {int(k): v for k, v in raw.items()}


def encode_url(url: str, vocab: Dict[str, int], max_len: int = 200) -> List[int]:
    pad_idx = vocab.get("<PAD>", vocab.get("<pad>", 0))
    unk_idx = vocab.get("<UNK>", vocab.get("<unk>", 1))
    ids = [vocab.get(ch, unk_idx) for ch in url.strip()[:max_len]]
    if len(ids) < max_len:
        ids.extend([pad_idx] * (max_len - len(ids)))
    return ids


def decode_prediction(pred_id: int, label_map: Dict[int, str]) -> Tuple[int, str]:
    return pred_id, label_map.get(pred_id, f"class_{pred_id}")
