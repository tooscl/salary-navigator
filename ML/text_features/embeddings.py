"""Frozen transformer embeddings with an on-disk cache."""

from __future__ import annotations

from pathlib import Path
import hashlib
import os
from tempfile import NamedTemporaryFile

import numpy as np


def e5_embeddings(texts: list[str], model_name: str, cache_dir: Path, log, batch_size: int = 32,
                  max_length: int = 512, *, prefix: str = "passage: ", pooling: str = "mean",
                  revision: str | None = None, local_only: bool = False) -> np.ndarray:
    """Encode text with explicit model-specific prefix and pooling."""
    if pooling not in {"mean", "cls"}:
        raise ValueError(f"Unknown pooling: {pooling}")
    digest = hashlib.sha1(f"{model_name}|{max_length}".encode("utf-8"))
    if prefix != "passage: " or pooling != "mean" or revision is not None:
        digest.update(repr((prefix, pooling, revision)).encode("utf-8"))
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_label = Path(model_name).name
    if not Path(model_name).is_dir():
        model_label = model_name.replace("/", "__")
    path = cache_dir / f"{model_label}_{digest.hexdigest()[:16]}.npy"
    if path.exists():
        log(f"Cached embeddings {path.name}")
        return np.load(path)

    import torch
    from transformers import AutoModel, AutoTokenizer

    options = {"revision": revision, "local_files_only": True}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        model = AutoModel.from_pretrained(model_name, **options)
    except OSError:
        if local_only:
            raise
        log(f"Loading {model_name} from Hugging Face")
        options["local_files_only"] = False
        tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        model = AutoModel.from_pretrained(model_name, **options)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()
    unique = list(dict.fromkeys(texts))
    lookup = {value: index for index, value in enumerate(unique)}
    log(f"{model_name}: encoding {len(unique)} unique texts on {device}")

    order = np.argsort([len(t) for t in unique])
    result = None
    with torch.inference_mode():
        for start in range(0, len(unique), batch_size):
            index = order[start:start + batch_size]
            batch = tokenizer([prefix + unique[i] for i in index], padding=True, truncation=True,
                              max_length=max_length, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            if pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy()
            if result is None:
                result = np.zeros((len(unique), pooled.shape[1]), dtype=np.float32)
            result[index] = pooled
            if (start // batch_size) % 25 == 0:
                log(f"{model_label}: {min(start + batch_size, len(unique))}/{len(unique)}")
    result = result[[lookup[value] for value in texts]]
    with NamedTemporaryFile(dir=cache_dir, suffix=".npy", delete=False) as temp:
        np.save(temp, result)
    os.replace(temp.name, path)
    return result
