# PVS-RDH Multilayer Embedding

This project implements a **Pixel Value Splitting (PVS) based Reversible Data Hiding (RDH)** framework with multi-layer embedding.

## Features
- Horizontal and Vertical embedding (multi-layer)
- Perfect reversibility verification
- Metrics:
  - PSNR
  - MSE
  - SSIM
  - Payload capacity

## Dataset

Datasets are not included due to size constraints.

You can use any grayscale image dataset.

### Example:
data/
├── image1.png
├── image2.png

### Datasets used:
- USC-SIPI Image Database - https://sipi.usc.edu/database/database.php?volume=misc
- Kodak Dataset - https://r0k.us/graphics/kodak/

## How to Run

```bash
pip install -r requirements.txt
python src/main.py

```

## Method Overview

The proposed approach uses a **multi-layer reversible data hiding framework** based on Pixel Value Splitting (PVS).

### Workflow:
1. Each pixel is split into high and low components.
2. **Layer 1 (Horizontal Embedding):**
   - Pixel pairs are formed horizontally.
   - Data is embedded based on pixel relationships.
3. **Layer 2 (Vertical Embedding):**
   - The output of Layer 1 is used.
   - Pixel pairs are formed vertically for further embedding.
4. The final embedded image is generated.

### Extraction Process:
1. Reverse order is followed:
   - Vertical extraction
   - Horizontal extraction
2. Payload is recovered.
3. Original image is reconstructed.

### Verification:
- Pixel-by-pixel comparison ensures **perfect reconstruction**
- Extracted payload is verified for correctness

## Limitations

- Performance depends on image characteristics (texture, smoothness, etc.)
- Uses nested loops, which may be slower for high-resolution images
- Currently supports **grayscale images only**
- Payload capacity is constrained by embedding conditions

## Future Work

- Extend the method to **color images**
- Optimize performance using **NumPy vectorization**
- Improve embedding capacity with advanced strategies
- Explore integration with **deep learning-based RDH techniques**