"""Where the tensors live: Apple GPU (MPS), NVIDIA GPU (CUDA) or CPU."""
import torch


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
