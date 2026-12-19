from torchvision.datasets import CIFAR10
from dataguard.utils.config import ROOT

def load_cifar10(train: bool = True) -> CIFAR10:
    return CIFAR10(root=str(ROOT / "data/raw"), train=train, download=True)
