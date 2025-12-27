import torch
import traceback
from diffusers import StableDiffusionPipeline
import gradio as gr

# Load Model
print("Loading model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model_id = "runwayml/stable-diffusion-v1-5"
try:
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        safety_checker=None,
        requires_safety_checker=False
    )
    pipe = pipe.to(device)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    traceback.print_exc()
    exit(1)

def generate_image(prompt, num_inference_steps, guidance_scale, width, height):
    if not prompt:
        return None
    try:
        image = pipe(prompt, num_inference_steps=int(num_inference_steps), guidance_scale=guidance_scale, width=int(width), height=int(height)).images[0]
        return image
    except Exception as e:
        print(f"Error generating image: {e}")
        return None

# UI Setup
with gr.Blocks() as demo:
    gr.Markdown("# AI Image Generator")
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Enter your prompt here", placeholder="A futuristic city...")
            steps = gr.Slider(label="Inference Steps", minimum=1, maximum=50, value=4, step=1)
            guidance = gr.Slider(label="Guidance Scale", minimum=1, maximum=20, value=7.5, step=0.1)
            width = gr.Slider(label="Width", minimum=256, maximum=512, value=512, step=64)
            height = gr.Slider(label="Height", minimum=256, maximum=512, value=512, step=64)
            generate_btn = gr.Button("Generate Image", variant="primary")
        with gr.Column():
            output_image = gr.Image(label="Generated Image", type="pil")

    generate_btn.click(fn=generate_image, inputs=[prompt, steps, guidance, width, height], outputs=output_image)

if __name__ == "__main__":
    print("Launching UI...")
    demo.launch(share=False)
