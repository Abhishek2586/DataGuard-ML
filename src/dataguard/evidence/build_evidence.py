import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from dataguard.utils.paths import image_path
from dataguard.contracts.validators import join_artifact

def compute_quality_evidence(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in samples.itertuples():
        try:
            with Image.open(image_path(row.relative_path_or_source_ref)) as image:
                rgb = np.asarray(image.convert("RGB"))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(gray.mean()) / 255
            blur = max(0.0, 1.0 - variance / 100)
            exposure = max(0.0, (0.1 - brightness) / 0.1, (brightness - 0.9) / 0.1)
            severity, failure = float(np.clip(max(blur, exposure), 0, 1)), False
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            variance, brightness, severity, failure = np.nan, np.nan, 1.0, True
        rows.append({"sample_id": row.sample_id, "laplacian_variance": variance, "brightness": brightness, "quality_severity": severity, "decode_failure": failure})
    if not rows:
        return pd.DataFrame(columns=["sample_id", "laplacian_variance", "brightness", "quality_severity", "decode_failure"])
    return pd.DataFrame(rows)

def consolidate_evidence(samples: pd.DataFrame, *artifacts: pd.DataFrame) -> pd.DataFrame:
    result = samples.copy()
    for table in artifacts:
        result = join_artifact(result, table)
    reasons = []
    for row in result.itertuples():
        codes = []
        if row.model_disagreement:
            codes.append("LABEL_MODEL_DISAGREEMENT")
        if row.group_size > 1:
            codes.append("EXACT_DUPLICATE")
        if row.duplicate_conflict:
            codes.append("LABEL_CONFLICT_IN_DUPLICATE_GROUP")
        if row.anomaly_severity >= 0.8:
            codes.append("HIGH_ANOMALY")
        if row.quality_severity >= 0.8:
            codes.append("LOW_IMAGE_QUALITY")
        sims = row.nearest_neighbor_similarities
        if sims is not None and len(sims) > 0 and sims[0] >= 0.98 and row.group_size == 1:
            codes.append("POSSIBLE_NEAR_DUPLICATE")
        if row.decode_failure:
            codes.append("DECODE_FAILURE")
        reasons.append(codes)
    result["explanation_codes"] = reasons
    result["signals_available"] = [["label", "anomaly", "duplicate", "quality"] for _ in range(len(result))]
    return result
