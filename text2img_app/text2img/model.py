import torch
from diffusers import ZImagePipeline
from .config import DEVICE

_MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"

_PIPELINE: ZImagePipeline | None = None


def get_pipeline() -> ZImagePipeline:
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    if DEVICE != "cuda":
        raise RuntimeError("Z-Image-Turbo требует CUDA GPU. Сейчас CUDA недоступна.")

    pipe = ZImagePipeline.from_pretrained(
        _MODEL_ID,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )

    pipe.enable_model_cpu_offload()
    # VAE slicing для экономии:
    # pipe.enable_vae_slicing()

    _PIPELINE = pipe
    return _PIPELINE
