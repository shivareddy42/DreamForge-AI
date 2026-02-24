"""
DreamForge - AI Text-to-Image Generator
Built with Stable Diffusion + PyTorch + Gradio

Author: Shiva Reddy Peddireddy

How Stable Diffusion works:
1. CLIP Text Encoder: Converts your text prompt into embedding vectors
   that capture semantic meaning in a high-dimensional space.
2. U-Net Denoiser: Starts from pure Gaussian noise and iteratively
   removes noise, guided by the text embeddings via cross-attention.
   Each step refines the latent representation.
3. VAE Decoder: Converts the final denoised latent tensor (64x64)
   back into pixel space (512x512). The VAE was trained to compress
   and reconstruct images.

The "guidance_scale" parameter controls classifier-free guidance:
  output = uncond_output + scale * (cond_output - uncond_output)
Higher values make the model follow the prompt more strictly.
"""

import torch
import gradio as gr
import time
import random
from PIL import Image

# ============================================================
# MODEL CONFIGURATION
# ============================================================
# SD-Turbo uses Adversarial Diffusion Distillation (ADD) to achieve
# high-quality generation in just 1-4 steps, vs 20-50 for SD 1.5.
# This is a great example of knowledge distillation in practice.
# ============================================================

MODEL_OPTIONS = {
    "SD-Turbo (Fast, 1-4 steps)": "stabilityai/sd-turbo",
    "Stable Diffusion v1.5 (Classic, 20-50 steps)": "runwayml/stable-diffusion-v1-5",
}

pipe = None
current_model = None


def load_model(model_name: str):
    """
    Load a Stable Diffusion pipeline onto the available device.

    Key concepts:
    - torch.float16 (half precision): Cuts memory usage roughly in half
      by using 16-bit floats instead of 32-bit. The precision loss is
      negligible for inference. This is critical for fitting models in GPU memory.
    - enable_attention_slicing(): Instead of computing the full NxN attention
      matrix at once, it processes it in chunks. Reduces peak VRAM at the cost
      of ~10% speed. Essential when GPU memory is tight.
    - enable_vae_slicing(): Same idea but for the VAE decoder step.
    """
    global pipe, current_model
    from diffusers import AutoPipelineForText2Image, StableDiffusionPipeline

    model_id = MODEL_OPTIONS[model_name]

    if current_model == model_id and pipe is not None:
        return f"Model {model_name} already loaded."

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading {model_id} on {device} ({dtype})...")

    if "turbo" in model_id:
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=dtype,
            variant="fp16" if device == "cuda" else None,
        )
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
        )

    pipe = pipe.to(device)

    # --- Memory optimizations ---
    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()

    # On CPU, channels_last memory format improves cache locality for conv ops
    if device == "cpu":
        pipe.unet = pipe.unet.to(memory_format=torch.channels_last)

    current_model = model_id
    return f"Loaded {model_name} on {device.upper()}"


def generate_image(
    prompt: str,
    negative_prompt: str,
    model_name: str,
    num_steps: int,
    guidance_scale: float,
    width: int,
    height: int,
    seed: int,
    use_random_seed: bool,
):
    """
    Generate an image from a text prompt.

    The generation process:
    1. Encode prompt with CLIP -> text embeddings
    2. Sample random noise tensor shaped (1, 4, H/8, W/8) using the seed
    3. Run num_steps denoising iterations through the U-Net
    4. Decode final latent with the VAE decoder -> PIL Image

    The seed controls the initial noise. Same seed + same prompt = same image.
    This is useful for reproducibility and iterating on prompts.
    """
    global pipe

    if pipe is None:
        status = load_model(model_name)
        if pipe is None:
            return None, f"Failed to load model: {status}", ""

    if not prompt.strip():
        return None, "Please enter a prompt.", ""

    if use_random_seed or seed == -1:
        seed = random.randint(0, 2**32 - 1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(seed)

    start_time = time.time()

    # torch.inference_mode() disables gradient tracking and autograd,
    # reducing memory usage and speeding up inference.
    with torch.inference_mode():
        is_turbo = "turbo" in (current_model or "")

        gen_kwargs = dict(
            prompt=prompt,
            num_inference_steps=num_steps,
            generator=generator,
            width=width,
            height=height,
        )

        # SD-Turbo doesn't use guidance_scale or negative prompts
        # (it was trained with ADD which doesn't need classifier-free guidance)
        if not is_turbo:
            gen_kwargs["guidance_scale"] = guidance_scale
            if negative_prompt.strip():
                gen_kwargs["negative_prompt"] = negative_prompt

        result = pipe(**gen_kwargs)

    elapsed = time.time() - start_time
    image = result.images[0]

    info = (
        f"Seed: {seed} | Steps: {num_steps} | "
        f"Guidance: {guidance_scale} | Size: {width}x{height} | "
        f"Time: {elapsed:.1f}s | Device: {device.upper()}"
    )

    return image, info, str(seed)


# ============================================================
# EXAMPLE PROMPTS
# ============================================================
EXAMPLES = [
    ["A cyberpunk city at sunset, neon lights reflecting on wet streets, highly detailed, 8k"],
    ["A serene Japanese garden with cherry blossoms, koi pond, watercolor style"],
    ["An astronaut riding a horse on Mars, photorealistic, cinematic lighting"],
    ["A steampunk owl wearing a top hat, digital art, intricate details"],
    ["A cozy cabin in snowy mountains, warm light glowing from windows, oil painting"],
    ["Portrait of a robot reading a book in a library, soft lighting, concept art"],
]


# ============================================================
# GRADIO UI
# ============================================================
def build_ui():
    with gr.Blocks(
        title="DreamForge - AI Image Generator",
        theme=gr.themes.Soft(),
        css="""
        .main-title {
            text-align: center;
            margin-bottom: 0.5em;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 1.5em;
        }
        """,
    ) as demo:
        gr.HTML("<h1 class='main-title'>DreamForge</h1>")
        gr.HTML("<p class='subtitle'>AI Text-to-Image Generator &mdash; Powered by Stable Diffusion &amp; PyTorch</p>")

        with gr.Row():
            # --- Left column: inputs ---
            with gr.Column(scale=1):
                model_name = gr.Dropdown(
                    choices=list(MODEL_OPTIONS.keys()),
                    value=list(MODEL_OPTIONS.keys())[0],
                    label="Model",
                )
                load_btn = gr.Button("Load Model", variant="secondary")
                load_status = gr.Textbox(label="Status", interactive=False)

                prompt = gr.Textbox(
                    label="Prompt",
                    placeholder="Describe the image you want to create...",
                    lines=3,
                )
                negative_prompt = gr.Textbox(
                    label="Negative Prompt (what to avoid)",
                    placeholder="blurry, low quality, distorted, deformed",
                    lines=2,
                )

                with gr.Row():
                    num_steps = gr.Slider(1, 50, value=4, step=1, label="Steps")
                    guidance_scale = gr.Slider(
                        1.0, 20.0, value=7.5, step=0.5, label="Guidance Scale"
                    )

                with gr.Row():
                    width = gr.Slider(256, 1024, value=512, step=64, label="Width")
                    height = gr.Slider(256, 1024, value=512, step=64, label="Height")

                with gr.Row():
                    seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
                    use_random_seed = gr.Checkbox(value=True, label="Random Seed")

                generate_btn = gr.Button("Generate", variant="primary", size="lg")

            # --- Right column: output ---
            with gr.Column(scale=1):
                output_image = gr.Image(label="Generated Image", type="pil")
                output_info = gr.Textbox(label="Generation Info", interactive=False)
                output_seed = gr.Textbox(label="Seed Used", interactive=False)

        # --- Examples ---
        gr.Examples(
            examples=EXAMPLES,
            inputs=[prompt],
            label="Example Prompts (click to try)",
        )

        # --- Architecture explanation ---
        with gr.Accordion("How Stable Diffusion Works", open=False):
            gr.Markdown("""
### The Pipeline

```
Text Prompt
    |
    v
[CLIP Text Encoder] --> text embeddings (77 x 768)
    |
    v
[U-Net Denoiser] <-- iterative denoising over N steps
    |                  starts from random noise (seed)
    |                  uses cross-attention with text embeddings
    v
Denoised Latent (4 x 64 x 64)
    |
    v
[VAE Decoder] --> Final Image (3 x 512 x 512)
```

### Key Parameters

- **Steps**: More steps = more detail. SD-Turbo needs only 1-4 steps thanks to distillation.
- **Guidance Scale**: Controls how strongly the model follows the prompt. Higher = more literal.
- **Seed**: Determines the initial random noise. Same seed + prompt = reproducible output.
- **Negative Prompt**: Tells the model what to avoid during denoising.

### Memory Optimizations Used

- **float16**: Half-precision inference cuts VRAM usage ~50%
- **Attention Slicing**: Processes attention in chunks to reduce peak memory
- **VAE Slicing**: Decodes latents in slices
- **inference_mode()**: Disables autograd for faster inference
            """)

        # --- Event handlers ---
        load_btn.click(fn=load_model, inputs=[model_name], outputs=[load_status])

        generate_btn.click(
            fn=generate_image,
            inputs=[
                prompt,
                negative_prompt,
                model_name,
                num_steps,
                guidance_scale,
                width,
                height,
                seed,
                use_random_seed,
            ],
            outputs=[output_image, output_info, output_seed],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, ssr_mode=False)
