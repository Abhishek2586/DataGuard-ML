import random
import numpy as np
import torch
import platform
import sys

def seed_everything(seed: int, threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def execution_metadata(seed: int) -> dict:
    """Record the current CPU execution recipe without changing RNG state."""
    return {"python": sys.version, "platform": platform.platform(),
            "torch": str(torch.__version__), "device": "cpu", "seed": seed,
            "cuda_available": torch.cuda.is_available(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "threads": torch.get_num_threads(),
            "reproducibility": "Configured for reproducible execution under the recorded environment. Results are not guaranteed identical across hardware or library versions."}
