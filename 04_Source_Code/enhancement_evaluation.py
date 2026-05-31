from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from scipy.signal import wiener
# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREPROCESSING_DIR = PROJECT_ROOT / "02_Preprocessing"
PROCESSED_DIR = PREPROCESSING_DIR / "processed"

INPUT_DIR = PROCESSED_DIR / "final_inputs"
TARGET_DIR = PROCESSED_DIR / "resized_256x256"

RESULTS_DIR = PROJECT_ROOT / "03_Results"
ENHANCED_DIR = RESULTS_DIR / "enhanced_images"
COMPARISON_DIR = RESULTS_DIR / "comparison_figures"

RESULTS_CSV = RESULTS_DIR / "evaluation_metrics.csv"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
# ============================================================
# Create folders
# ============================================================

ENHANCED_DIR.mkdir(parents=True, exist_ok=True)
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CLAHE enhancement
# ============================================================

def apply_clahe(image):
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    return clahe.apply(image)
# ============================================================
# Wiener denoising
# ============================================================

def apply_wiener_filter(image):
    image_float = image.astype(np.float32)

    filtered = wiener(image_float, (5, 5))

    filtered = np.nan_to_num(filtered)

    filtered = np.clip(filtered, 0, 255)

    filtered = filtered.astype(np.uint8)

    return filtered
# ============================================================
# Bicubic sharpening
# ============================================================

def bicubic_enhancement(image):
    upscaled = cv2.resize(
        image,
        (256, 256),
        interpolation=cv2.INTER_CUBIC
    )

    return upscaled
# ============================================================
# Full enhancement pipeline
# ============================================================

def enhance_image(image):
    denoised = apply_wiener_filter(image)

    contrast = apply_clahe(denoised)

    enhanced = bicubic_enhancement(contrast)

    return enhanced
# ============================================================
# Evaluation
# ============================================================

def evaluate_image(target, enhanced):
    psnr_value = psnr(target, enhanced, data_range=255)

    ssim_value = ssim(target, enhanced, data_range=255)

    return psnr_value, ssim_value
# ============================================================
# Visualization
# ============================================================

def save_comparison_figure(original, degraded, enhanced, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    images = [original, degraded, enhanced]

    titles = [
        "Original",
        "Degraded Input",
        "Enhanced Output"
    ]
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close(fig)
# ============================================================
# Main pipeline
# ============================================================

def main():
    records = []

    input_images = sorted(INPUT_DIR.glob("*.png"))

    for image_path in input_images:
        filename = image_path.name

        input_image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )
        target_image = cv2.imread(
            str(TARGET_DIR / filename),
            cv2.IMREAD_GRAYSCALE
        )

        if input_image is None or target_image is None:
            continue

        enhanced_image = enhance_image(input_image)

        cv2.imwrite(
            str(ENHANCED_DIR / filename),
            enhanced_image
        )

        psnr_value, ssim_value = evaluate_image(
            target_image,
            enhanced_image
        )
        records.append({
            "filename": filename,
            "PSNR": psnr_value,
            "SSIM": ssim_value
        })

        #save_comparison_figure(
            #target_image,
            #input_image,
            #enhanced_image,
            #COMPARISON_DIR / filename
        #)
    results_df = pd.DataFrame(records)

    results_df.to_csv(RESULTS_CSV, index=False)

    print("Enhancement and evaluation completed successfully.")
    print(results_df.describe())


if __name__ == "__main__":
    main()