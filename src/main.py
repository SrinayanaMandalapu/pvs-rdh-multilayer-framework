#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import os
import csv
from PIL import Image as PILImage
import math

from embedding import emb
from extraction import ext
from metrics import compute_ssim

def load_images(folder):
    return [os.path.join(folder, f) for f in os.listdir(folder)
            if f.lower().endswith(('.tiff', '.png', '.jpg', '.jpeg', '.bmp'))]

if __name__ == "__main__":
    np.random.seed(42)  # For reproducibility

    data_dir = 'data'

    if not os.path.exists(data_dir):
        print("Error: data folder not found!")
        exit()
    
    image_paths = load_images(data_dir)
    os.makedirs("results/metrics", exist_ok=True)
    csv_filename = "results/metrics/metrics.csv"
    with open(csv_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["M x N", "I", "S_I (no.bits)", "W_I' (no.bits)", "gamma (no.bits)", "P (Bpp)", "rho (dB)", "xi", "psi", "Perfect Reconstruction", "Payload Correct", "Extraction PSNR"])
        for image in image_paths:
            print(f"\n{'='*50}")
            print(f"=== MULTI-LAYER EMBEDDING on {image} ===")
            print(f"{'='*50}")
            original = cv2.imread(image, 0)
            if original is None:
                print(f"Error: Original image not loaded for {image}. Skipping...")
                continue
            
            m, n = original.shape
            image_dim = f"{m} x {n}"

            # Layer 1: Horizontal Embedding
            emb_img_h, payload_h, aux_h, cnt_h, W_h = emb(original, direction='h')
            
            # Layer 2: Vertical Embedding
            emb_img_hv, payload_v, aux_v, cnt_v, W_v = emb(emb_img_h, direction='v')

            image_name = os.path.splitext(os.path.basename(image))[0]

            os.makedirs("results/images", exist_ok=True)

            embedded_path = f"results/images/{image_name}_embedded.png"
            extracted_path = f"results/images/{image_name}_extracted.png"

            cv2.imwrite(embedded_path, emb_img_hv)

            total_payload = payload_h + payload_v
            total_aux = aux_h + aux_v
            total_capacity = cnt_h + cnt_v
            bpp = total_payload / (m * n)

            print(f"\nTotal Payload Capacity: {total_payload} bits")

            # PSNR after embedding both layers
            mse_emb = np.mean((original.astype(np.float64) - emb_img_hv.astype(np.float64)) ** 2)
            psnr_emb = float('inf') if mse_emb == 0 else 20 * math.log10(255 / math.sqrt(mse_emb))
            xi = mse_emb
            psi = compute_ssim(original, emb_img_hv)
            print(f"Embedding PSNR (2 layers) : {psnr_emb:.2f} dB")
            print(f"MSE (xi)                  : {xi:.4f}")
            print(f"SSIM (psi)                : {psi:.4f}")

            # ------------------- EXTRACTION -------------------
            print(f"\n=== MULTI-LAYER EXTRACTION ===")
            if not os.path.exists(embedded_path):
                print("Error: Embedded image not found!")
                continue

            emb_loaded = cv2.imread(embedded_path, 0)

            # Layer 1 Extraction: Vertical (reverse order of embedding)
            recovered_h, ext_payload_v, Wv_extracted = ext(emb_loaded, direction='v')

            # Layer 2 Extraction: Horizontal
            recovered_original, ext_payload_h, Wh_extracted = ext(recovered_h, direction='h')

            cv2.imwrite(extracted_path, recovered_original)

            # PSNR after extraction
            mse_ext = np.mean((original - recovered_original) ** 2)
            psnr_ext = float('inf') if mse_ext == 0 else 20 * math.log10(255 / math.sqrt(mse_ext))
            print(f"Extraction PSNR : {'inf' if math.isinf(psnr_ext) else f'{psnr_ext:.2f}'} dB")
            
            # ------------------- PIXEL-BY-PIXEL REVERSIBILITY CHECK -------------------
            mismatch_count = 0

            for i in range(m):
                for j in range(n):
                    if original[i, j] != recovered_original[i, j]:
                        mismatch_count += 1

            total_pixels = m * n
            mismatch_rate = mismatch_count / total_pixels

            print("\nPixel-by-Pixel Reversibility Check")
            print(f"Mismatched Pixels : {mismatch_count}")
            print(f"Total Pixels      : {total_pixels}")
            print(f"Mismatch Rate     : {mismatch_rate:.10f}")

            if mismatch_count == 0:
                print("Perfect Reconstruction Confirmed (Pixel-by-Pixel)")
                is_reversible = "Yes"
            else:
                print("Reconstruction Error Detected")
                is_reversible = "No"

            # ------------------- PAYLOAD CHECK -------------------

            payload_h_correct = W_h == Wh_extracted
            payload_v_correct = W_v == Wv_extracted

            payload_correct = payload_h_correct and payload_v_correct

            print("\nPayload Recovery Check")
            print(f"Horizontal Payload Correct : {payload_h_correct}")
            print(f"Vertical Payload Correct   : {payload_v_correct}")

            if payload_correct:
                print("Payload Extraction SUCCESS")
            else:
                print("Payload Extraction FAILED")
            
            image_name = os.path.basename(image)
            writer.writerow([
                image_dim,
                image_name,
                total_aux,
                total_payload,
                total_capacity,
                f"{bpp:.2f}",
                f"{psnr_emb:.2f}",
                f"{xi:.4f}",
                f"{psi:.4f}",
                is_reversible,
                "Yes" if payload_correct else "No",
                "inf" if math.isinf(psnr_ext) else f"{psnr_ext:.2f}"
                ])
    print(f"\nDone! All metrics have been saved to {csv_filename}")
