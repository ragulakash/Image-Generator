# AI Image Generator

A local, CPU-optimized AI image generator powered by Stable Diffusion v1.5 and Gradio. This application allows you to generate images from text prompts directly on your computer.

## Features

- **Text-to-Image**: Generate high-quality images from simple text descriptions.
- **CPU Optimized**: Configured to run smoothly on standard computers without dedicated GPUs.
- **Adjustable Settings**: Control image width, height, guidance scale, and inference steps.
- **User-Friendly UI**: Simple web interface built with Gradio.

## Technical Deep Dive (Interview Ready)

This project leverages the power of Latent Diffusion Models (LDMs) to generate images. Here is a breakdown of the core technologies and libraries used:

### Tech Stack

- **`diffusers` (Hugging Face)**:
    - **Role**: The core library that provides the pre-trained Stable Diffusion pipeline.
    - **Why used**: It abstracts away the complexity of loading models (scheduler, U-Net, VAE, Text Encoder) and running the denoising loop. It allows us to easily swap schedulers or model versions.
- **`torch` (PyTorch)**:
    - **Role**: The underlying deep learning framework that executes the tensor computations.
    - **Why used**: Stable Diffusion models are implemented in PyTorch. It handles the gradient descent (during training) and matrix multiplications (during inference). We use it here to manage device placement (`cpu` vs `cuda`) and data types (`float32` vs `float16`).
- **`transformers` (Hugging Face)**:
    - **Role**: Provides the CLIP (Contrastive Language-Image Pre-Training) Text Encoder.
    - **Why used**: Stable Diffusion doesn't understand text directly. The CLIP tokenizer and text encoder convert your text prompt into numerical embeddings (vectors) that the U-Net can understand to guide the image generation.
- **`accelerate` (Hugging Face)**:
    - **Role**: A utility library to abstract hardware handling.
    - **Why used**: It ensures the code runs efficiently on different hardware setups (CPU, single GPU, TPU) without needing to change the codebase significantly. It helps with memory management and device placement.
- **`gradio`**:
    - **Role**: The web-based User Interface.
    - **Why used**: It allows us to create a functional frontend for our ML model in just for lines of Python code, complete with sliders, text inputs, and image display, making the model accessible to non-technical users.

### How It Works (The Workflow)

1.  **Text Encoding**: Your prompt (e.g., "A sunset") is passed through the **CLIP Text Encoder** (via `transformers`) to create a text embedding.
2.  **Latent Noise Generation**: The model starts with a patch of random noise (gaussian noise) in a "latent representation" (a compressed format, not pixels).
3.  **Denoising Loop (The U-Net)**:
    - The **U-Net** (part of `diffusers`) looks at the noise and the text embedding.
    - It predicts "how much noise" is in the image and subtracts it, step-by-step.
    - This is repeated for a set number of **Inference Steps** (e.g., 20-50).
4.  **Decoding (VAE)**: Once the noise is removed, the clean latent representation is passed through the **Variational Autoencoder (VAE)** decoder to convert it back into a visible pixel-based image.

## Prerequisites

- **Python 3.8 or higher**: Ensure Python is installed and added to your system PATH.
- **Git**: To clone the repository.

## Installation & Setup

It is highly recommended to use a virtual environment to keep dependencies isolated.

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/ragulakash/Image-Generator.git
    cd Image-Generator
    ```

2.  **Create a Virtual Environment**:
    - **Windows**:
      ```bash
      python -m venv venv
      ```
    - **Mac/Linux**:
      ```bash
      python3 -m venv venv
      ```

3.  **Activate the Virtual Environment**:
    - **Windows**:
      ```bash
      .\venv\Scripts\activate
      ```
    - **Mac/Linux**:
      ```bash
      source venv/bin/activate
      ```
    *You should see `(venv)` appear at the start of your command line.*

4.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Run the Application**:
    Ensure your virtual environment is activated, then run:
    ```bash
    python app.py
    ```
    *Note: The first run might take a few minutes as it downloads the model weights (~4GB).*

2.  **Access the UI**:
    Wait for the terminal to show: `Running on local URL:  http://127.0.0.1:7860`.
    Open your browser and navigate to: [http://127.0.0.1:7860](http://127.0.0.1:7860).

3.  **Generate Images**:
    - **Prompt**: Enter a description (e.g., "A cyberpunk city at night").
    - **Steps**: For CPU, keeping this around **10-15** is a good balance of speed vs quality.
    - **Width/Height**: **384x384** or **512x512** are recommended for CPU generation to avoid slow speeds.

## Troubleshooting

- **`RuntimeError: "LayerNormKernelImpl" not implemented for 'Half'`**: This happens if your CPU doesn't support half-precision. The code automatically defaults to `float32` for CPU to prevent this.
- **Slow Performance**: Generating images on a CPU is computationally intensive. It is normal for it to take 1-2 minutes per image.
