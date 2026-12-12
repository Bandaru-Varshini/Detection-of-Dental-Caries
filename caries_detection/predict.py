# predict.py — Inference on a single image OR an entire folder
#
# Usage:
#   python predict.py --input path/to/image.jpg
#   python predict.py --input path/to/folder/ --threshold 0.5
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import config
from model import MobileNetV2


# ─── Inference transform (no augmentation) ────────────────────────────────────

INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


# ─── Model loader ─────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device) -> MobileNetV2:
    model = MobileNetV2(
        num_classes=config.NUM_CLASSES,
        width_mult=config.WIDTH_MULT,
        dropout=0.0,
    ).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


# ─── Single-image prediction ──────────────────────────────────────────────────

@torch.no_grad()
def predict_image(
    model: MobileNetV2,
    image_path: str,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """
    Returns a dict with:
        label       : predicted class name
        caries_prob : probability of caries  (0 – 1)
        healthy_prob: probability of healthy (0 – 1)
        decision    : "CARIES DETECTED" or "HEALTHY"
    """
    img    = Image.open(image_path).convert("RGB")
    tensor = INFER_TRANSFORM(img).unsqueeze(0).to(device)   # (1,3,224,224)
    logits = model(tensor)
    probs  = F.softmax(logits, dim=1).squeeze().cpu()

    healthy_p = probs[0].item()
    caries_p  = probs[1].item()
    predicted = "caries" if caries_p >= threshold else "healthy"

    return {
        "file"        : str(image_path),
        "label"       : predicted,
        "caries_prob" : round(caries_p,  4),
        "healthy_prob": round(healthy_p, 4),
        "decision"    : "⚠  CARIES DETECTED" if predicted == "caries"
                        else "✓  HEALTHY",
    }


# ─── Batch prediction ─────────────────────────────────────────────────────────

def predict_folder(
    model, folder_path: str, device, threshold: float = 0.5
) -> list[dict]:
    results = []
    folder  = Path(folder_path)
    files   = [f for f in folder.iterdir()
               if f.suffix.lower() in IMG_EXTENSIONS]
    if not files:
        print(f"No images found in {folder_path}")
        return results

    for fp in sorted(files):
        r = predict_image(model, fp, device, threshold)
        results.append(r)
        print(f"  {r['decision']}  |  "
              f"P(caries)={r['caries_prob']:.4f}  |  {fp.name}")
    return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Caries detection inference")
    p.add_argument("--input",      required=True,
                   help="Path to an image or a folder of images")
    p.add_argument("--checkpoint", default=config.BEST_MODEL,
                   help="Path to model checkpoint (.pth)")
    p.add_argument("--threshold",  type=float, default=0.5,
                   help="Decision threshold for caries (default 0.5)")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device(
        config.DEVICE if torch.cuda.is_available() else "cpu"
    )

    print(f"[Predict] Loading model from {args.checkpoint} …")
    model  = load_model(args.checkpoint, device)
    print(f"[Predict] Model ready on {device}\n")

    path = Path(args.input)
    if path.is_dir():
        print(f"[Predict] Folder: {path}\n")
        results = predict_folder(model, path, device, args.threshold)
        caries  = sum(1 for r in results if r["label"] == "caries")
        print(f"\n[Summary] {caries}/{len(results)} images classified as caries")
    elif path.is_file():
        # Show image
        img = Image.open(path).convert("RGB")

        plt.imshow(img)
        plt.axis('off')
        plt.title("Input Image")
        plt.show()

        # Prediction
        r = predict_image(model, path, device, args.threshold)

        print(f"\n{'─'*45}")
        print(f"  File        : {r['file']}")
        print(f"  Decision    : {r['decision']}")
        print(f"  P(caries)   : {r['caries_prob']:.4f}")
        print(f"  P(healthy)  : {r['healthy_prob']:.4f}")
        print(f"{'─'*45}")
    else:
        raise FileNotFoundError(f"Path not found: {path}")


if __name__ == "__main__":
    main()