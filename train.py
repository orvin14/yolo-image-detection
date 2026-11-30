"""Fine-tune a pretrained YOLO detector on one of the assignment datasets."""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to dataset data.yaml")
    parser.add_argument("--name", required=True, choices=("rps", "cards"), help="Experiment name")
    parser.add_argument("--model", default="yolo11n.pt", help="Generic pretrained YOLO weights")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    parser.add_argument("--workers", type=int, default=0, help="Use 0 for Windows compatibility")
    args = parser.parse_args()
    yaml = Path(args.data).expanduser().resolve()
    if not yaml.is_file():
        parser.error(f"Dataset YAML tidak ditemukan: {yaml}")
    model = YOLO(args.model)
    model.train(data=str(yaml), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, workers=args.workers,
                project="runs/detect", name=args.name, pretrained=True,
                plots=True, exist_ok=True)


if __name__ == "__main__":
    main()
