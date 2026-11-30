import torch

from lml_version import VERSION  # noqa: F401  (re-exported for compatibility)

DEFAULT_MAX_LENGTH = 512


def get_device():
    # 1. NVIDIA (CUDA)
    if torch.cuda.is_available():
        return "cuda"

    # 2. AMD (ROCm)
    # PyTorch ROCm builds expose GPU operations through the torch.cuda API.
    if hasattr(torch.version, "hip") and torch.version.hip is not None:
        return "cuda"

    # 3. Intel (XPU)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"

    # 4. CPU fallback
    return "cpu"


DEVICE = get_device()

# Precision policy. Keep these three concepts separate:
# - INFERENCE_DTYPE: how LML loads the generator and verifier to *run* them.
#   fp16 on CUDA/ROCm saves memory; other devices stay in fp32.
# - TRAINING_WEIGHT_DTYPE_NAME: dtype the generated training script must load
#   the base model in. Weights stay fp32 and Trainer mixed precision (fp16/bf16
#   autocast) is applied on top, because fp16 weights break fp16 grad scaling.
# - The user-selected training precision only controls Trainer autocast.
INFERENCE_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
TRAINING_WEIGHT_DTYPE_NAME = "float32"
