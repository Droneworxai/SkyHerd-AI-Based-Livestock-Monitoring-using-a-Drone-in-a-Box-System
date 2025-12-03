import argparse
import glob
import os
import csv

from ultralytics import YOLO
import matplotlib.pyplot as plt


def detect_and_count_single(model, img_path, conf=0.25, save_vis=True, out_dir="outputs"):
    """
    Run detection on a single image, count cows, and optionally save annotated image.
    """
    results = model(img_path, conf=conf, imgsz=1280, verbose=False)
    pred = results[0]
    n = len(pred.boxes)

    print(f"[INFO] {os.path.basename(img_path)} -> cows: {n}")

    annotated = pred.plot()  # BGR image with boxes

    if save_vis:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(img_path))
        # matplotlib uses RGB, but pred.plot() returns BGR, so just save using plt
        plt.figure(figsize=(8, 7))
        plt.imshow(annotated[..., ::-1])
        plt.axis("off")
        plt.title(f"{os.path.basename(img_path)} | cows: {n}")
        plt.tight_layout()
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()

    return n


def run_on_folder(model_path, source_folder, conf=0.25, out_dir="outputs", csv_path="cow_counts.csv"):
    """
    Run cow detection and counting on all images in a folder.
    Saves:
      - annotated images in out_dir
      - a CSV file with image_name, cow_count
    """
    model = YOLO(model_path)

    # Support JPG and PNG
    image_paths = sorted(
        glob.glob(os.path.join(source_folder, "*.JPG"))
        + glob.glob(os.path.join(source_folder, "*.JPEG"))
        + glob.glob(os.path.join(source_folder, "*.jpg"))
        + glob.glob(os.path.join(source_folder, "*.jpeg"))
        + glob.glob(os.path.join(source_folder, "*.png"))
        + glob.glob(os.path.join(source_folder, "*.PNG"))
    )

    if not image_paths:
        print(f"[WARN] No images found in: {source_folder}")
        return

    print(f"[INFO] Found {len(image_paths)} images in {source_folder}")
    os.makedirs(out_dir, exist_ok=True)

    rows = [["image_name", "cow_count"]]

    for img_path in image_paths:
        count = detect_and_count_single(model, img_path, conf=conf, save_vis=True, out_dir=out_dir)
        rows.append([os.path.basename(img_path), count])

    # Save CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"[INFO] Saved counts CSV to: {csv_path}")
    print(f"[INFO] Annotated images saved to: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Cow detection and counting with custom YOLO model.")
    parser.add_argument(
        "--model",
        type=str,
        default="models/cow_best.pt",
        help="Path to trained YOLO cow model (.pt)",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Folder with input images (e.g. cow_dataset/Dataset1/img)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs",
        help="Folder to save annotated images",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="cow_counts.csv",
        help="Path to output CSV file",
    )

    args = parser.parse_args()

    run_on_folder(
        model_path=args.model,
        source_folder=args.source,
        conf=args.conf,
        out_dir=args.out_dir,
        csv_path=args.csv,
    )


if __name__ == "__main__":
    main()

