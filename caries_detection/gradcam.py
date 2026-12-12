# gradcam.py — Grad-CAM heatmap visualisation for explainability
#
# Usage:
#   python gradcam.py --input path/to/image.jpg --output heatmap.png

import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from torchvision import transforms

import config
from model import MobileNetV2
from predict import load_model, INFER_TRANSFORM


# ─── Grad-CAM ─────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Hooks the LAST convolutional layer inside model.features and computes
    the class-discriminative heatmap.
    """

    def __init__(self, model: MobileNetV2):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        # The last module inside `features` is the 1×1 head conv block.
        # Its first child is nn.Conv2d.
        last_block = list(self.model.features.children())[-1]

        # Walk down until we find the Conv2d
        def find_conv(module):
            for child in module.children():
                if isinstance(child, torch.nn.Conv2d):
                    return child
                result = find_conv(child)
                if result is not None:
                    return result
            return None

        target_conv = find_conv(last_block)
        if target_conv is None:
            # Fall back to the whole last block
            target_conv = last_block

        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        target_conv.register_forward_hook(forward_hook)
        target_conv.register_full_backward_hook(backward_hook)

    def generate(
        self,
        tensor: torch.Tensor,   # (1, 3, H, W)
        class_idx: int = None,
    ) -> np.ndarray:
        """Return a (H, W) heatmap in [0, 1]."""
        self.model.eval()
        tensor = tensor.requires_grad_(True)

        logits = self.model(tensor)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Pool gradients over spatial dims
        grads = self.gradients          # (1, C, h, w)
        acts  = self.activations        # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)

        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=(config.IMG_SIZE, config.IMG_SIZE),
            mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


# ─── Overlay helper ───────────────────────────────────────────────────────────

def overlay_heatmap(
    original_img: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend heatmap onto the original image."""
    img_arr = np.array(
        original_img.resize((config.IMG_SIZE, config.IMG_SIZE))
    ).astype(np.float32) / 255.0

    cmap    = cm.get_cmap(colormap)
    heat_c  = cmap(heatmap)[..., :3]   # drop alpha channel
    blended = (1 - alpha) * img_arr + alpha * heat_c
    blended = np.clip(blended, 0, 1)
    return (blended * 255).astype(np.uint8)


# ─── Main ─────────────────────────────────────────────────────────────────────

def visualise(
    image_path: str,
    checkpoint: str = config.BEST_MODEL,
    output_path: str = "gradcam_output.png",
    class_idx: int = None,
):
    device = torch.device(
        config.DEVICE if torch.cuda.is_available() else "cpu"
    )
    model   = load_model(checkpoint, device)
    gradcam = GradCAM(model)

    orig_img = Image.open(image_path).convert("RGB")
    tensor   = INFER_TRANSFORM(orig_img).unsqueeze(0).to(device)

    # forward to get prediction
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    predicted_cls = int(probs.argmax())
    target_cls    = class_idx if class_idx is not None else predicted_cls

    heatmap  = gradcam.generate(tensor.clone(), class_idx=target_cls)
    overlay  = overlay_heatmap(orig_img, heatmap)

    # ── plot ──
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(orig_img.resize((config.IMG_SIZE, config.IMG_SIZE)))
    axes[0].set_title("Original Image", fontsize=11)
    axes[0].axis("off")

    im = axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap", fontsize=11)
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    label_str = config.CLASS_NAMES[predicted_cls].upper()
    conf_str  = f"{probs[predicted_cls]*100:.1f}%"
    axes[2].set_title(
        f"Overlay — {label_str} ({conf_str})", fontsize=11,
        color="red" if predicted_cls == 1 else "green"
    )
    axes[2].axis("off")

    plt.suptitle(
        f"P(caries)={probs[1]:.4f}   P(healthy)={probs[0]:.4f}",
        fontsize=10, y=1.01
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Grad-CAM] Saved → {output_path}")
    return output_path


def parse_args():
    p = argparse.ArgumentParser(description="Grad-CAM for caries detection")
    p.add_argument("--input",      required=True)
    p.add_argument("--output",     default="gradcam_output.png")
    p.add_argument("--checkpoint", default=config.BEST_MODEL)
    p.add_argument("--class_idx",  type=int, default=None,
                   help="0=healthy, 1=caries (default: predicted class)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    visualise(args.input, args.checkpoint, args.output, args.class_idx)