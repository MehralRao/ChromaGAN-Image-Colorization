from pathlib import Path
import cv2
import gradio as gr
import numpy as np
import torch
from model import UNetGenerator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = Path(__file__).with_name("chromagan_generator.pth")
if not weights.exists():
    raise FileNotFoundError("Place chromagan_generator.pth beside app.py.")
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
