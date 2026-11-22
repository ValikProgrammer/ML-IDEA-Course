import torch
import numpy as np
import random

def seed_all(seed_value):
    # Python and NumPy generators.
    random.seed(seed_value)
    np.random.seed(seed_value)

    # PyTorch CPU generator.
    torch.manual_seed(seed_value)

    # Every NVIDIA GPU, not only the current one.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)

    # Apple GPU (Metal).
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed_value)

    # TPU, only if the optional torch_xla package is installed.
    try:
        import torch_xla.core.xla_model as xm
    except ImportError:
        xm = None
    if xm is not None:
        xm.set_rng_state(seed_value)

    # Deterministic cuDNN kernels.
    torch.backends.cudnn.deterministic = True
