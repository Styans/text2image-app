# Text-to-Image App — Powered by Z-Image-Turbo (Diffusers)

A high-performance **Text-to-Image (T2I)** application built using  
**Z-Image-Turbo**, **Diffusers**, **PyTorch**, and **Gradio**.  
Supports **GPU acceleration (CUDA)** with automatic **CPU offloading** for low-VRAM devices.

---

## 🚀 Features

✔ Modern diffusion model — **Tongyi-MAI/Z-Image-Turbo**  
✔ Works on **6GB VRAM GPUs** (RTX 3060 tested)  
✔ **CPU offloading** for memory optimization  
✔ Interactive **Gradio Web UI**  
✔ Clean and scalable project structure (industry style)  
✔ Seed control, image size control, reproducibility  
✔ Python 3.11 + PyTorch CUDA support

---

## 📁 Project Structure

```bash
text2img_app/
│
├── cmd/
│   └── text2img_app.py        # Entry point
│
├── text2img/
│   ├── config.py              # Device, dtype
│   ├── model.py               # Model loading + VRAM optimization
│   ├── generator.py           # Inference logic
│   └── ui_gradio.py           # Web UI (Gradio)
│
├── requirements.txt
└── README.md
```
This layout mirrors production ML systems
(similar to Go’s cmd/ and internal/ pattern).
# Installation
### 1. Clone repository
```
git clone https://github.com/<your_username>/<your_repo>.git
cd <your_repo>
```
### 2. Create virtual environment (Python 3.11)
```
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
```
### 3. Install PyTorch with CUDA
```
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### Verify GPU:
```
import torch
torch.cuda.is_available()       # should be True
torch.cuda.get_device_name(0)
```
### 4. Install dependencies
```
python -m pip install "git+https://github.com/huggingface/diffusers.git"
python -m pip install transformers accelerate safetensors huggingface_hub gradio python-dotenv
```
### 🔐 Environment Variables (Important)

Create a .env file in the project root:
```
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

### ⚠️ Never commit `.env` to GitHub.
Ensure your `.gitignore` contains:
```
.env
.venv/
.venv311/
__pycache__/
huggingface/
cache/
```
### ▶️ Running the Application
```
cd text2img_app
.\.venv311\Scripts\Activate.ps1
python -m text2img_app.cmd.text2img_app
```

Open in browser:
```
http://127.0.0.1:7860
```
### 🧠 Model Optimization for Low VRAM (6GB GPUs)

Z-Image-Turbo is a powerful model, and modern diffusion models require 10–20 GB VRAM.
To make it work on 6GB GPUs, the app uses:

✔ `enable_model_cpu_offload()`

Moves non-active model blocks to CPU automatically.

✔ `low_cpu_mem_usage=True`

Minimizes RAM usage during loading.

✔ Default resolution 512×512

(You can increase it if VRAM allows)

Because of this, the app can run on RTX 3060 without crashes.

## 🧩 Code Snippets
Model loader (`model.py`)
```
pipe = ZImagePipeline.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
```
### pipe.enable_model_cpu_offload()

Image generation (`generator.py`)
```
result = pipe(
    prompt=prompt,
    height=height,
    width=width,
    num_inference_steps=9,
    guidance_scale=0.0,
    generator=generator,
)
```
### UI Preview (Gradio)

The application provides sliders for:

- image height
- image width
- random seed
- text prompt

All changes are updated dynamically.

### 📊 Example Prompt
```
Young Chinese woman in red Hanfu, intricate embroidery, golden phoenix headpiece, soft neon lighting.
```
👤 Author

Tyan Stanislav

⭐ Support

If you like this project, feel free to star ⭐ the repository!