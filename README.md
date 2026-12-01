# ChromaGAN | Scenic Image Colorization

A PyTorch conditional GAN that predicts plausible colors for grayscale landscapes. The upgraded model combines a five-level U-Net generator with a 70×70 PatchGAN discriminator and an interactive Gradio inference interface.

## Results

Evaluated on 2,062 held-out test images using the epoch-18 checkpoint selected by validation L1.

| Metric | Grayscale | ChromaGAN |
|---|---:|---:|
| Mean per-image normalized AB MAE | 0.069980 | 0.057286 |
| Mean per-image normalized AB RMSE | 0.093602 | 0.076514 |
| RGB PSNR | Infinite mean (exact matches) | 25.4622 dB |
| RGB SSIM | 0.9441 | 0.9352 |

The model reduces test chroma MAE by 18.14% and RMSE by 18.26% relative to grayscale. SSIM is slightly lower; structural fidelity does not imply correct colors. No quantitative comparison against the original university GAN has been established.

## Architecture and data

- Input: normalized LAB lightness, 1 × 256 × 256.
- Generator: U-Net with skip connections, 16,656,066 parameters; Tanh predicts two chroma channels.
- Discriminator: 70×70 PatchGAN, 2,765,633 parameters; 30 × 30 logits.
- Loss: BCEWithLogitsLoss + 100 × L1 reconstruction.
- Adam learning rates: generator 0.0002, discriminator 0.0001.
- Dataset: scenic subset of [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification), comprising forest, glacier, mountain and sea.
- SHA-256 checks removed 11 exact duplicates from training, including three cross-split copies. Final split: 8,505 train / 945 validation / 2,062 test.

## Training findings

Trained for 20 epochs. Best validation L1: 0.057934 (epoch 18), compared with grayscale 0.072697. Epoch 20 deteriorated to 0.195144; using batch statistics instead of stored BatchNorm statistics reduced its diagnostic validation error to 0.063164. This suggests normalization instability contributed to the failure. The inference model uses epoch 18, not the final epoch.

## Run locally

Clone the repository, install Python dependencies, and run:

```bash
git clone https://github.com/MehralRao/ChromaGAN-Image-Colorization.git
cd ChromaGAN-Image-Colorization
pip install -r requirements.txt
python app.py
```

The app supports CPU and CUDA and automatically downloads and verifies the pretrained generator weights on first launch. Alternatively, [download the weights manually](https://github.com/MehralRao/ChromaGAN-Image-Colorization/releases/download/v1.0.0/chromagan_generator.pth) and place them beside `app.py`. Internet access is required for the initial automatic download.

[Model release v1.0.0](https://github.com/MehralRao/ChromaGAN-Image-Colorization/releases/tag/v1.0.0)

The dataset is not redistributed here.

## Limitations

The model predicts plausible rather than historically accurate colors. Muted colors, incorrect hues and resizing artifacts are possible. It is trained on scenic images, not general photographs. Developed independently by Mehral Arif Rao.
