import torch
from .model import get_pipeline

def generate_image(
    prompt: str,
    height: int = 512,
    width: int = 512,
    seed: int | None = None,
):
    pipe = get_pipeline()

    generator = torch.Generator("cuda")
    if seed is not None:
        generator = generator.manual_seed(seed)

    result = pipe(
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=9,
        guidance_scale=0.0,
        generator=generator,
    )

    return result.images[0]
