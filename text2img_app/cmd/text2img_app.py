from text2img_app.text2img.ui_gradio import build_app
from text2img_app.text2img.config import DEVICE


def main():
    print(f"Starting Text-to-Image app on device: {DEVICE}")
    app = build_app()
    app.launch()


if __name__ == "__main__":
    main()
