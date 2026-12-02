"""Runtime device/dtype defaults and training-method recipes for code generation."""

import torch

from lml_version import VERSION  # noqa: F401  (re-exported for compatibility)

DEFAULT_MAX_LENGTH = 512


def get_device():
    # 1. NVIDIA (CUDA) and AMD (ROCm). PyTorch ROCm builds expose their GPUs through
    # the torch.cuda API. Merely being a ROCm build is not enough: without a usable
    # GPU, is_available() is False and we must not report "cuda".
    if torch.cuda.is_available():
        return "cuda"

    # 2. Intel (XPU)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"

    # 3. CPU fallback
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

# Interactive menus (keys are the terminal choices).
PRECISION_CHOICES = {"1": "auto", "2": "fp32", "3": "fp16", "4": "bf16"}
TRAINING_METHOD_CHOICES = {"1": "full", "2": "galore", "3": "relora"}
DEFAULT_TRAINING_METHOD = "full"

# Base imports always allowed in generated training scripts.
TRAINING_BASE_IMPORTS = frozenset({
    "json", "os", "pathlib", "torch", "datasets", "transformers", "tokenizers",
})
TRAINING_METHOD_IMPORTS = {
    "full": frozenset(),
    "galore": frozenset({"galore_torch"}),
    "relora": frozenset({"peft"}),
}


def default_precision_choice(device=None):
    return "3" if (device or DEVICE) == "cuda" else "1"


def training_allowed_imports(method):
    method = (method or DEFAULT_TRAINING_METHOD).lower()
    if method not in TRAINING_METHOD_IMPORTS:
        raise ValueError(f"Unknown training method: {method}")
    return set(TRAINING_BASE_IMPORTS | TRAINING_METHOD_IMPORTS[method])


def training_method_instructions(method):
    """Exact recipe text embedded in the FTLLM training-code prompt."""
    method = (method or DEFAULT_TRAINING_METHOD).lower()
    if method == "full":
        return (
            "TRAINING METHOD = full: standard Hugging Face Trainer fine-tuning. "
            "Do not use LoRA, PEFT, GaLore, or custom low-rank optimizers."
        )
    if method == "galore":
        return (
            "TRAINING METHOD = galore (Gradient Low-Rank Projection): "
            "Use Hugging Face TrainingArguments with optim='galore_adamw' "
            "(or 'galore_adamw_8bit' only if bitsandbytes is clearly available; otherwise galore_adamw). "
            "Set optim_target_modules to attention and MLP linear layers "
            "(for example regex like r'.*.attn.*' and r'.*.mlp.*', adjusted to the loaded architecture). "
            "Pass GaLore hyperparameters through optim_args, e.g. "
            "'rank=128, update_proj_gap=200, scale=0.25'. "
            "Import from galore_torch only if needed for clarity; prefer Trainer's built-in GaLore optim path. "
            "This is full-parameter learning with low-rank gradient projections — do NOT wrap the model in LoRA/PEFT. "
            "If galore_torch is missing, raise a clear ImportError telling the user to pip install galore-torch. "
            "Keep all writes inside OUTPUT_DIR."
        )
    if method == "relora":
        return (
            "TRAINING METHOD = relora (ReLoRA: periodic LoRA merge + reset): "
            "Wrap the loaded base model with peft (LoraConfig + get_peft_model). "
            "Use a modest LoRA rank (e.g. 16–64) on attention (and MLP if practical) projections. "
            "Implement a transformers.TrainerCallback that every RELORA_RESET_STEPS steps "
            "(define RELORA_RESET_STEPS=50 unless the dataset is tiny, then use a smaller positive value): "
            "(1) merge the current LoRA adapters into the base weights, "
            "(2) re-attach fresh LoRA adapters with the same config, "
            "(3) reset optimizer state for the new adapter parameters "
            "(clear or rebuild trainer.optimizer / trainer.lr_scheduler as needed), "
            "(4) optionally rebuild a short LR warmup after each reset. "
            "At train end, merge adapters into the base model and save a full merged model "
            "(config.json + weights) plus the tokenizer under OUTPUT_DIR — not adapter-only files. "
            "If peft is missing, raise a clear ImportError telling the user to pip install peft. "
            "Do not use GaLore in the same script. Keep all writes inside OUTPUT_DIR."
        )
    raise ValueError(f"Unknown training method: {method}")
