import json
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from tqdm import tqdm
from dataguard.contracts.validators import validate_samples
from dataguard.utils.paths import image_path
from dataguard.utils.hashing import config_hash

def extract_features(samples: pd.DataFrame, root, config: dict) -> np.ndarray:
    validate_samples(samples)
    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    preprocessing_hash = config_hash({"weights": str(weights), "transform": str(preprocess)})
    identity = config_hash({"samples": samples[["sample_id", "content_hash"]].to_dict("records"), "preprocessing_hash": preprocessing_hash})
    metadata = root / "embeddings/extractor.json"
    cache = root / "embeddings/embeddings.npy"
    if cache.exists() and metadata.exists() and json.loads(metadata.read_text())["input_hash"] == identity:
        return np.load(cache)
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    # Repeated image content is encoded once, then mapped back to each occurrence.
    unique = samples.drop_duplicates("content_hash")
    vectors = {}
    size = config["features"]["batch_size"]
    with torch.inference_mode():
        for start in tqdm(range(0, len(unique), size), desc="Frozen ResNet18 embeddings"):
            batch = unique.iloc[start:start + size]
            tensors = []
            for ref in batch.relative_path_or_source_ref:
                with Image.open(image_path(ref)) as image:
                    tensors.append(preprocess(image.convert("RGB")))
            values = model(torch.stack(tensors)).numpy()
            vectors.update(zip(batch.content_hash, values))
    embeddings = np.stack([vectors[h] for h in samples.content_hash]).astype(np.float32)
    np.save(cache, embeddings)
    pd.DataFrame({"sample_id": samples.sample_id, "embedding_row": range(len(samples)), "extractor_name": "resnet18", "extractor_version": str(weights), "preprocessing_hash": preprocessing_hash}).to_parquet(root / "embeddings/embedding_index.parquet", index=False)
    metadata.write_text(json.dumps({"input_hash": identity, "weights": str(weights), "preprocessing": str(preprocess), "labels_used": False, "dimensions": int(embeddings.shape[1])}, indent=2))
    return embeddings
