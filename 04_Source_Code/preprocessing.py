from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATASET_DIR = PROJECT_ROOT / "01_Dataset" / "raw" / "Brain_Tumor_MRI_Dataset"

PREPROCESSING_DIR = PROJECT_ROOT / "02_Preprocessing"
PROCESSED_DIR = PREPROCESSING_DIR / "processed"
SPLIT_DATA_DIR = PREPROCESSING_DIR / "split_data"
SAMPLES_DIR = PREPROCESSING_DIR / "preprocessing_samples"

GRAYSCALE_DIR = PROCESSED_DIR / "grayscale"
RESIZED_DIR = PROCESSED_DIR / "resized_256x256"
NORMALIZED_DIR = PROCESSED_DIR / "normalized"
NOISY_DIR = PROCESSED_DIR / "noisy_images"
LOW_RES_DIR = PROCESSED_DIR / "low_resolution_images"
FINAL_INPUTS_DIR = PROCESSED_DIR / "final_inputs"

MANIFEST_PATH = PREPROCESSING_DIR / "dataset_manifest.csv"


# ============================================================
# Settings
# ============================================================

IMAGE_SIZE = 256
LOW_RES_SIZE = 128
NOISE_SIGMA = 0.08
RANDOM_SEED = 42

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


# ============================================================
# Helper functions
# ============================================================

def create_folders():
    folders = [
        GRAYSCALE_DIR,
        RESIZED_DIR,
        NORMALIZED_DIR,
        NOISY_DIR,
        LOW_RES_DIR,
        FINAL_INPUTS_DIR,
        SAMPLES_DIR,
        SPLIT_DATA_DIR / "train" / "input",
        SPLIT_DATA_DIR / "train" / "target",
        SPLIT_DATA_DIR / "validation" / "input",
        SPLIT_DATA_DIR / "validation" / "target",
        SPLIT_DATA_DIR / "test" / "input",
        SPLIT_DATA_DIR / "test" / "target",
    ]

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


def clear_output_folders():
    folders = [
        GRAYSCALE_DIR,
        RESIZED_DIR,
        NORMALIZED_DIR,
        NOISY_DIR,
        LOW_RES_DIR,
        FINAL_INPUTS_DIR,
        SPLIT_DATA_DIR,
        SAMPLES_DIR,
    ]

    for folder in folders:
        if folder.exists():
            shutil.rmtree(folder)

    create_folders()


def get_image_paths():
    image_paths = []

    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(RAW_DATASET_DIR.rglob(f"*{ext}"))
        image_paths.extend(RAW_DATASET_DIR.rglob(f"*{ext.upper()}"))

    return sorted(list(set(image_paths)))


def get_class_name(image_path):
    parent_name = image_path.parent.name.lower()

    if parent_name in ["glioma", "meningioma", "notumor", "no_tumor", "pituitary"]:
        return parent_name.replace("no_tumor", "notumor")

    return "unknown"


def get_original_split(image_path):
    parts = [p.lower() for p in image_path.parts]

    if "training" in parts:
        return "Training"
    elif "testing" in parts:
        return "Testing"
    else:
        return "Unknown"


def make_safe_filename(image_path, index):
    class_name = get_class_name(image_path)
    original_split = get_original_split(image_path)
    stem = image_path.stem.replace(" ", "_")

    return f"{index:05d}_{original_split}_{class_name}_{stem}.png"


def read_image_as_grayscale(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return None

    return image


def resize_image(image, size=IMAGE_SIZE):
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def normalize_image(image):
    return image.astype(np.float32) / 255.0


def denormalize_image(image_float):
    image_uint8 = np.clip(image_float * 255.0, 0, 255).astype(np.uint8)
    return image_uint8


def add_gaussian_noise(image_float, sigma=NOISE_SIGMA):
    noise = np.random.normal(0, sigma, image_float.shape).astype(np.float32)
    noisy_image = image_float + noise
    noisy_image = np.clip(noisy_image, 0, 1)
    return noisy_image


def create_low_resolution_image(image_uint8):
    small = cv2.resize(
        image_uint8,
        (LOW_RES_SIZE, LOW_RES_SIZE),
        interpolation=cv2.INTER_AREA
    )

    low_res = cv2.resize(
        small,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_CUBIC
    )

    return low_res


def save_image(path, image_uint8):
    cv2.imwrite(str(path), image_uint8)


def save_normalized_array(path, image_float):
    np.save(str(path), image_float)


# ============================================================
# Dataset inspection
# ============================================================

def inspect_dataset(image_paths):
    records = []
    corrupted_files = []

    for image_path in tqdm(image_paths, desc="Inspecting dataset"):
        image = read_image_as_grayscale(image_path)

        if image is None:
            corrupted_files.append(str(image_path))
            continue

        h, w = image.shape

        records.append({
            "path": str(image_path),
            "filename": image_path.name,
            "class": get_class_name(image_path),
            "original_split": get_original_split(image_path),
            "height": h,
            "width": w,
            "format": image_path.suffix.lower()
        })

    df = pd.DataFrame(records)

    print("\nDataset inspection summary")
    print("--------------------------")
    print(f"Total files found: {len(image_paths)}")
    print(f"Valid images: {len(df)}")
    print(f"Corrupted/unreadable files: {len(corrupted_files)}")

    if not df.empty:
        print("\nImages per class:")
        print(df["class"].value_counts())

        print("\nImages per original split:")
        print(df["original_split"].value_counts())

    if corrupted_files:
        corrupted_path = PREPROCESSING_DIR / "corrupted_files.txt"
        with open(corrupted_path, "w", encoding="utf-8") as f:
            for item in corrupted_files:
                f.write(item + "\n")

    return df


# ============================================================
# Preprocessing
# ============================================================

def preprocess_images(df):
    processed_records = []

    for index, row in tqdm(df.iterrows(), total=len(df), desc="Preprocessing images"):
        image_path = Path(row["path"])
        output_name = make_safe_filename(image_path, index)

        image = read_image_as_grayscale(image_path)

        if image is None:
            continue

        grayscale = image
        resized = resize_image(grayscale)
        normalized = normalize_image(resized)

        noisy_float = add_gaussian_noise(normalized)
        noisy_uint8 = denormalize_image(noisy_float)

        low_res_uint8 = create_low_resolution_image(resized)
        low_res_float = normalize_image(low_res_uint8)

        final_input_float = add_gaussian_noise(low_res_float)
        final_input_uint8 = denormalize_image(final_input_float)

        save_image(GRAYSCALE_DIR / output_name, grayscale)
        save_image(RESIZED_DIR / output_name, resized)
        save_normalized_array(NORMALIZED_DIR / output_name.replace(".png", ".npy"), normalized)
        save_image(NOISY_DIR / output_name, noisy_uint8)
        save_image(LOW_RES_DIR / output_name, low_res_uint8)
        save_image(FINAL_INPUTS_DIR / output_name, final_input_uint8)

        processed_records.append({
            "filename": output_name,
            "class": row["class"],
            "original_split": row["original_split"],
            "original_path": row["path"],
            "target_path": str(RESIZED_DIR / output_name),
            "input_path": str(FINAL_INPUTS_DIR / output_name),
            "noisy_path": str(NOISY_DIR / output_name),
            "low_resolution_path": str(LOW_RES_DIR / output_name)
        })

    processed_df = pd.DataFrame(processed_records)
    processed_df.to_csv(MANIFEST_PATH, index=False)

    return processed_df


# ============================================================
# Train / validation / test split
# ============================================================

def split_dataset(processed_df):
    train_df, temp_df = train_test_split(
        processed_df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=processed_df["class"]
    )

    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["class"]
    )

    split_map = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df
    }

    for split_name, split_df in split_map.items():
        for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Saving {split_name} split"):
            input_source = Path(row["input_path"])
            target_source = Path(row["target_path"])

            input_destination = SPLIT_DATA_DIR / split_name / "input" / row["filename"]
            target_destination = SPLIT_DATA_DIR / split_name / "target" / row["filename"]

            shutil.copy2(input_source, input_destination)
            shutil.copy2(target_source, target_destination)

        split_df.to_csv(SPLIT_DATA_DIR / f"{split_name}_manifest.csv", index=False)

    print("\nFinal split summary")
    print("-------------------")
    print(f"Train: {len(train_df)} images")
    print(f"Validation: {len(validation_df)} images")
    print(f"Test: {len(test_df)} images")

    return train_df, validation_df, test_df


# ============================================================
# Sample figures
# ============================================================

def create_sample_figures(processed_df):
    sample_df = processed_df.sample(
        n=min(4, len(processed_df)),
        random_state=RANDOM_SEED
    )

    create_original_vs_noisy(sample_df)
    create_original_vs_low_resolution(sample_df)
    create_preprocessing_pipeline(sample_df.iloc[0])


def read_saved_image(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def create_original_vs_noisy(sample_df):
    fig, axes = plt.subplots(len(sample_df), 2, figsize=(8, 10))

    if len(sample_df) == 1:
        axes = np.array([axes])

    for i, (_, row) in enumerate(sample_df.iterrows()):
        original = read_saved_image(row["target_path"])
        noisy = read_saved_image(row["noisy_path"])

        axes[i, 0].imshow(original, cmap="gray")
        axes[i, 0].set_title("Original")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(noisy, cmap="gray")
        axes[i, 1].set_title("Noisy")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.savefig(SAMPLES_DIR / "original_vs_noisy.png", dpi=300)
    plt.close()


def create_original_vs_low_resolution(sample_df):
    fig, axes = plt.subplots(len(sample_df), 2, figsize=(8, 10))

    if len(sample_df) == 1:
        axes = np.array([axes])

    for i, (_, row) in enumerate(sample_df.iterrows()):
        original = read_saved_image(row["target_path"])
        low_res = read_saved_image(row["low_resolution_path"])

        axes[i, 0].imshow(original, cmap="gray")
        axes[i, 0].set_title("Original")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(low_res, cmap="gray")
        axes[i, 1].set_title("Low Resolution")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.savefig(SAMPLES_DIR / "original_vs_low_resolution.png", dpi=300)
    plt.close()


def create_preprocessing_pipeline(row):
    original = read_saved_image(row["target_path"])
    noisy = read_saved_image(row["noisy_path"])
    low_res = read_saved_image(row["low_resolution_path"])
    final_input = read_saved_image(row["input_path"])

    images = [
        original,
        noisy,
        low_res,
        final_input
    ]

    titles = [
        "Original Target",
        "Noisy Image",
        "Low Resolution",
        "Final Input"
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(SAMPLES_DIR / "preprocessing_pipeline.png", dpi=300)
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    if not RAW_DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Raw dataset folder not found:\n{RAW_DATASET_DIR}\n\n"
            "Make sure the dataset is placed inside:\n"
            "01_Dataset/raw/Brain_Tumor_MRI_Dataset/"
        )

    clear_output_folders()

    image_paths = get_image_paths()

    if len(image_paths) == 0:
        raise ValueError(
            "No images found. Check the dataset folder and image extensions."
        )

    inspection_df = inspect_dataset(image_paths)
    processed_df = preprocess_images(inspection_df)
    split_dataset(processed_df)
    create_sample_figures(processed_df)

    print("\nPreprocessing completed successfully.")
    print(f"Processed data saved in: {PREPROCESSING_DIR}")
    print(f"Manifest saved in: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()