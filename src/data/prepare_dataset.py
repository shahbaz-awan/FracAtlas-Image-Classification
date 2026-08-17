"""
Dataset preparation: validate/remove corrupted images and report class balance.

Run once after downloading the FracAtlas dataset (see README for the source
link) and before training.

    python -m src.data.prepare_dataset --dataset-root FracAtlas/images
"""
import argparse
import os

from PIL import Image


def clean_class_dir(class_dir: str) -> tuple[int, int]:
    valid, removed = 0, 0
    for img_name in os.listdir(class_dir):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img_path = os.path.join(class_dir, img_name)
        try:
            with Image.open(img_path) as im:
                im.verify()
            valid += 1
        except Exception:
            os.remove(img_path)
            removed += 1
            print(f"  removed corrupted image: {img_name}")
    return valid, removed


def main():
    parser = argparse.ArgumentParser(description="Validate and clean the FracAtlas image dataset.")
    parser.add_argument("--dataset-root", default="FracAtlas/images",
                         help="Directory containing Fractured/ and Non_fractured/ subfolders")
    args = parser.parse_args()

    fractured_dir = os.path.join(args.dataset_root, "Fractured")
    non_fractured_dir = os.path.join(args.dataset_root, "Non_fractured")

    print("Scanning Fractured...")
    frac_valid, frac_removed = clean_class_dir(fractured_dir)
    print(f"  {frac_valid} valid, {frac_removed} removed")

    print("Scanning Non_fractured...")
    non_valid, non_removed = clean_class_dir(non_fractured_dir)
    print(f"  {non_valid} valid, {non_removed} removed")

    total = frac_valid + non_valid
    print(f"\nFinal dataset: {total} images")
    print(f"  Fractured:     {frac_valid} ({frac_valid / total * 100:.1f}%)")
    print(f"  Non-fractured: {non_valid} ({non_valid / total * 100:.1f}%)")
    if frac_valid > 0:
        print(f"  Imbalance ratio: {non_valid / frac_valid:.1f} : 1 (non-fractured : fractured)")
        print("  -> significant class imbalance; train.py applies class weighting to compensate.")


if __name__ == "__main__":
    main()
