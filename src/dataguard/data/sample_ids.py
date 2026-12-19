def sample_id(index: int, source: str = "train") -> str:
    if index < 0:
        raise ValueError("Index must be nonnegative")
    return f"cifar10_{source}_{index:08d}"
