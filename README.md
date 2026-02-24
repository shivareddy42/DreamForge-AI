---
title: DreamForge AI Image Generator
emoji: 🎨
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: "4.44.1"
app_file: app.py
python_version: "3.10.15"
pinned: false
license: mit
---

# DreamForge - AI Text-to-Image Generator

A web-based text-to-image generator built with Stable Diffusion, PyTorch, and Gradio. Type a text prompt and generate images in real-time.

## Features

- **Two model options**: SD-Turbo (fast, 1-4 steps) and Stable Diffusion v1.5 (detailed, 20-50 steps)
- **Interactive controls**: Adjust steps, guidance scale, resolution, and seed
- **GPU-optimized**: float16 inference, attention slicing, VAE slicing
- **Reproducible**: Seed-based generation for consistent results
- **Built-in architecture explainer**: Learn how diffusion models work inside the app

## Architecture

```
Text Prompt → [CLIP Encoder] → [U-Net Denoiser x N steps] → [VAE Decoder] → Image
```

The pipeline uses three key components:
1. **CLIP Text Encoder** - Converts text into 768-dim embedding vectors
2. **U-Net** - Iteratively denoises a latent tensor, guided by text embeddings via cross-attention
3. **VAE Decoder** - Upscales the 64x64 latent space back to 512x512 pixel space

## Quick Start

### Local Setup

```bash
# Clone the repo
git clone https://github.com/shivareddy42/DreamForge-AI.git
cd DreamForge-AI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

The app will open at `http://localhost:7860`.

### Deploy on HuggingFace Spaces (Free GPU)

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Select **Gradio** as the SDK
3. Choose **T4 Small** hardware (free tier)
4. Upload `app.py`, `requirements.txt`, and `README_HF.md` (rename to `README.md` in the Space)
5. The Space will auto-build and deploy

## GPU Memory Optimizations

The code demonstrates several inference optimizations relevant to GPU workload efficiency:

| Optimization | What it does | Memory saved |
|---|---|---|
| `torch.float16` | Half-precision inference | ~50% VRAM |
| `enable_attention_slicing()` | Chunks attention computation | Reduces peak VRAM |
| `enable_vae_slicing()` | Decodes latents in slices | Reduces peak VRAM |
| `torch.inference_mode()` | Disables autograd | Reduces overhead |
| `channels_last` (CPU) | Optimizes memory layout for convolutions | Better cache utilization |

## Tech Stack

- **PyTorch** - Deep learning framework
- **HuggingFace Diffusers** - Stable Diffusion pipeline
- **Gradio** - Web UI framework
- **CLIP** - Text encoder (via Transformers)

## License

MIT
