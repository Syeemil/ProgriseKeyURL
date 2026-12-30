from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class CharCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 4,
        embed_dim: int = 64,
        num_filters: int = 128,
        kernel_sizes: Tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.emb(x).transpose(1, 2)
        pooled = [torch.relu(conv(emb)).max(dim=-1).values for conv in self.convs]
        feat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(feat)


class CharBiGRU(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 4,
        embed_dim: int = 64,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(
            embed_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.emb(x)
        out, _ = self.gru(emb)
        pooled = out.max(dim=1).values
        return self.fc(self.dropout(pooled))


def resolve_artifact_path(filename: str, extra_dir: Optional[Path] = None) -> Path:
    candidates = [MODELS_DIR / filename]
    if extra_dir is not None:
        candidates.append(Path(extra_dir) / filename)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Missing model artifact '{filename}'. Searched: {searched}."
    )


def load_lgb_model(model_path: Optional[Path] = None) -> Any:
    path = Path(model_path) if model_path else resolve_artifact_path("lgb_lexical.joblib")
    return joblib.load(path)


def _load_torch_weights(model: nn.Module, path: Path, device: torch.device) -> nn.Module:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_char_cnn(
    vocab_size: int,
    num_classes: int = 4,
    model_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> CharCNN:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(model_path) if model_path else resolve_artifact_path("char_cnn.pt")
    model = CharCNN(vocab_size=vocab_size, num_classes=num_classes)
    return _load_torch_weights(model, path, dev)


def load_char_bigru(
    vocab_size: int,
    num_classes: int = 4,
    model_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> CharBiGRU:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(model_path) if model_path else resolve_artifact_path("char_bigru.pt")
    model = CharBiGRU(vocab_size=vocab_size, num_classes=num_classes)
    return _load_torch_weights(model, path, dev)


@torch.no_grad()
def predict_proba_torch(model: nn.Module, token_ids: list[int], device: Optional[torch.device] = None) -> np.ndarray:
    dev = device or next(model.parameters()).device
    tensor = torch.tensor([token_ids], dtype=torch.long, device=dev)
    logits = model(tensor)
    return torch.softmax(logits, dim=-1).cpu().numpy()[0]


def predict_proba_lgb(model: Any, features: Dict[str, float]) -> np.ndarray:
    feature_names = getattr(model, "feature_name_", None)
    if feature_names:
        row = [[features.get(name, 0.0) for name in feature_names]]
    else:
        row = [list(features.values())]
    return np.asarray(model.predict_proba(row)[0], dtype=float)
