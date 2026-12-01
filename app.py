from pathlib import Path
import hashlib
from urllib.request import urlretrieve
import cv2
import gradio as gr
import numpy as np
import torch
from model import UNetGenerator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = Path(__file__).with_name("chromagan_generator.pth")
if not weights.exists():
    temporary = weights.with_suffix(".download")
    try:
        urlretrieve("https://github.com/MehralRao/ChromaGAN-Image-Colorization/releases/download/v1.0.0/chromagan_generator.pth", temporary)
        with temporary.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != "185f73eb32c8b577f474ea94cce4dd8026bba03fb6686676e95b995e303f76dc":
            raise RuntimeError("Downloaded model checksum mismatch.")
        temporary.replace(weights)
    finally:
        temporary.unlink(missing_ok=True)
generator = UNetGenerator().to(device)
generator.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
generator.eval()

@torch.inference_mode()
def colorize_image(image):
    if image is None:
        raise gr.Error("Please upload an image.")
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(cv2.resize(rgb, (256, 256)), cv2.COLOR_RGB2LAB)
    L = torch.from_numpy(lab[:, :, :1].astype(np.float32) / 255).permute(2, 0, 1).unsqueeze(0).to(device)
    ab = generator(L)[0].cpu().numpy().transpose(1, 2, 0)
    combined = np.concatenate([lab[:, :, :1], ab * 128 + 128], axis=2)
    output = cv2.cvtColor(np.clip(np.rint(combined), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.resize(output, (w, h))

with gr.Blocks(title="ChromaGAN") as demo:
    gr.Markdown("# ChromaGAN\nAI-powered scenic image colorization · U-Net + PatchGAN")
    with gr.Row():
        source = gr.Image(type="pil", label="Upload image")
        gray = gr.Image(label="Grayscale input")
        result = gr.Image(label="AI colorized result")
    with gr.Row():
        gr.ClearButton([source, gray, result])
        run = gr.Button("Colorize image", variant="primary")
    run.click(colorize_image, source, [gray, result])
    gr.Markdown("Trained on scenic images. Predicted colors may differ from the original scene.")

if __name__ == "__main__":
    demo.launch()
