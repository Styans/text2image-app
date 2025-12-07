import gradio as gr
from .generator import generate_image

def build_app():
    with gr.Blocks() as demo:
        gr.Markdown("## ⚡ Z-Image-Turbo (RTX 3060-friendly)")

        prompt = gr.Textbox(label="Prompt")
        seed = gr.Number(label="Seed (optional)", value=42)

        height = gr.Slider(256, 1024, value=512, step=64, label="Height")
        width  = gr.Slider(256, 1024, value=512, step=64, label="Width")

        output = gr.Image(label="Result", type="pil")
        btn = gr.Button("Generate")

        btn.click(
            fn=lambda p, h, w, s: generate_image(
                p,
                int(h),
                int(w),
                int(s) if s else None,
            ),
            inputs=[prompt, height, width, seed],
            outputs=[output],
        )

    return demo
