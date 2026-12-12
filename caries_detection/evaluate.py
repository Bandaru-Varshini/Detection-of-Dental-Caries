# evaluate.py — Full evaluation on the test set
#
# Outputs:
#   • Accuracy, Precision, Recall, F1, AUC-ROC, Specificity
#   • Confusion matrix (printed + saved as PNG)
#   • ROC curve (saved as PNG)
#   • Precision-Recall curve (saved as PNG)
#   • Per-class bar chart for Precision, Recall, F1 (saved as PNG)
#   • Metrics summary dashboard (saved as PNG)

import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

import config
from model import MobileNetV2
from dataset import build_loaders


# ─── Load checkpoint ──────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device) -> MobileNetV2:
    model = MobileNetV2(
        num_classes=config.NUM_CLASSES,
        width_mult=config.WIDTH_MULT,
        dropout=0.0,          # disable dropout at inference
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state", ckpt)   # handle both save formats
    model.load_state_dict(state)
    model.eval()
    print(f"[Evaluate] Loaded checkpoint: {checkpoint_path}")
    return model


# ─── Inference loop ───────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, test_loader, device):
    all_labels   = []
    all_preds    = []
    all_probs    = []   # probability for class 'caries' (index 1)
    all_paths    = []

    for batch in test_loader:
        if len(batch) == 3:
            imgs, labels, paths = batch
            all_paths.extend(paths)
        else:
            imgs, labels = batch

        imgs   = imgs.to(device)
        logits = model(imgs)
        probs  = F.softmax(logits, dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
        all_paths,
    )


# ─── Specificity helper ───────────────────────────────────────────────────────

def specificity_score(cm):
    """TN / (TN + FP)  for binary classification."""
    tn, fp = cm[0, 0], cm[0, 1]
    return tn / (tn + fp + 1e-8)


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Confusion Matrix
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, class_names, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Label",
        ylabel="True Label",
        title="Confusion Matrix",
    )
    ax.title.set_fontsize(14)
    ax.title.set_fontweight("bold")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=16, fontweight="bold",
            )

    # Annotate TP / TN / FP / FN
    labels_annot = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i - 0.3, labels_annot[i][j],
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "grey",
                fontsize=9, style="italic",
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] Confusion matrix saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 2 — ROC Curve
# ══════════════════════════════════════════════════════════════════════════════

def plot_roc_curve(labels, probs, auc, save_path):
    fpr, tpr, thresholds = roc_curve(labels, probs)

    # Find optimal threshold (Youden's J statistic)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thresh = thresholds[best_idx]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="steelblue", lw=2.5,
            label=f"ROC Curve (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier")
    ax.scatter(fpr[best_idx], tpr[best_idx], color="red", zorder=5, s=80,
               label=f"Best Threshold = {best_thresh:.3f}")

    ax.fill_between(fpr, tpr, alpha=0.08, color="steelblue")
    ax.set(
        xlim=[0, 1], ylim=[0, 1.02],
        xlabel="False Positive Rate (1 - Specificity)",
        ylabel="True Positive Rate (Sensitivity / Recall)",
        title="ROC Curve — Caries Detection",
    )
    ax.title.set_fontsize(14)
    ax.title.set_fontweight("bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] ROC curve saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Precision-Recall Curve
# ══════════════════════════════════════════════════════════════════════════════

def plot_precision_recall_curve(labels, probs, save_path):
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)

    # F1 at each threshold
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-8)
    best_idx  = np.argmax(f1_scores)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="darkorange", lw=2.5,
            label=f"PR Curve (AP = {ap:.4f})")
    ax.scatter(recall[best_idx], precision[best_idx], color="red", zorder=5, s=80,
               label=f"Best F1 Threshold = {thresholds[best_idx]:.3f}")
    ax.axhline(y=labels.mean(), color="navy", linestyle="--", lw=1.2,
               label=f"Baseline (prevalence = {labels.mean():.3f})")

    ax.fill_between(recall, precision, alpha=0.08, color="darkorange")
    ax.set(
        xlim=[0, 1], ylim=[0, 1.02],
        xlabel="Recall (Sensitivity)",
        ylabel="Precision (PPV)",
        title="Precision-Recall Curve — Caries Detection",
    )
    ax.title.set_fontsize(14)
    ax.title.set_fontweight("bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] Precision-Recall curve saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Per-Class Precision / Recall / F1 Bar Chart
# ══════════════════════════════════════════════════════════════════════════════

def plot_per_class_metrics(labels, preds, class_names, save_path):
    prec   = precision_score(labels, preds, average=None, zero_division=0)
    rec    = recall_score(labels, preds, average=None, zero_division=0)
    f1     = f1_score(labels, preds, average=None, zero_division=0)

    x      = np.arange(len(class_names))
    width  = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width, prec, width, label="Precision", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x,         rec,  width, label="Recall",    color="#DD8452", alpha=0.85)
    bars3 = ax.bar(x + width, f1,   width, label="F1-Score",  color="#55A868", alpha=0.85)

    def autolabel(bars):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=9,
            )

    autolabel(bars1)
    autolabel(bars2)
    autolabel(bars3)

    ax.set(
        xticks=x,
        xticklabels=class_names,
        ylim=[0, 1.12],
        xlabel="Class",
        ylabel="Score",
        title="Per-Class Precision, Recall & F1-Score",
    )
    ax.title.set_fontsize(14)
    ax.title.set_fontweight("bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] Per-class metrics bar chart saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 5 — Comprehensive Metrics Dashboard (all-in-one)
# ══════════════════════════════════════════════════════════════════════════════

def plot_metrics_dashboard(labels, preds, probs, class_names, metrics_dict, save_path):
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle("Model Evaluation Dashboard — Caries Detection", fontsize=18, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    # ── (A) Confusion Matrix ───────────────────────────────────────────────
    ax_cm = fig.add_subplot(gs[0, 0])
    cm = confusion_matrix(labels, preds)
    im = ax_cm.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    ax_cm.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted", ylabel="True",
        title="Confusion Matrix",
    )
    thresh = cm.max() / 2.0
    annot  = [["TN", "FP"], ["FN", "TP"]]
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax_cm.text(j, i,      str(cm[i, j]), ha="center", va="center",
                       color=color, fontsize=15, fontweight="bold")
            ax_cm.text(j, i-0.3,  annot[i][j],  ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "grey",
                       fontsize=8, style="italic")

    # ── (B) ROC Curve ─────────────────────────────────────────────────────
    ax_roc = fig.add_subplot(gs[0, 1])
    fpr, tpr, thresholds_roc = roc_curve(labels, probs)
    auc = metrics_dict["auc"]
    j_scores  = tpr - fpr
    best_roc  = np.argmax(j_scores)
    ax_roc.plot(fpr, tpr, color="steelblue", lw=2.5, label=f"AUC = {auc:.4f}")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
    ax_roc.scatter(fpr[best_roc], tpr[best_roc], color="red", zorder=5, s=60,
                   label=f"Best @ {thresholds_roc[best_roc]:.3f}")
    ax_roc.fill_between(fpr, tpr, alpha=0.08, color="steelblue")
    ax_roc.set(xlim=[0, 1], ylim=[0, 1.02],
               xlabel="False Positive Rate", ylabel="True Positive Rate",
               title="ROC Curve")
    ax_roc.legend(fontsize=9)
    ax_roc.grid(True, alpha=0.3)

    # ── (C) Precision-Recall Curve ─────────────────────────────────────────
    ax_pr = fig.add_subplot(gs[0, 2])
    precision_c, recall_c, thr_pr = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)
    ax_pr.plot(recall_c, precision_c, color="darkorange", lw=2.5, label=f"AP = {ap:.4f}")
    ax_pr.axhline(y=labels.mean(), color="navy", linestyle="--", lw=1,
                  label=f"Baseline = {labels.mean():.3f}")
    ax_pr.fill_between(recall_c, precision_c, alpha=0.08, color="darkorange")
    ax_pr.set(xlim=[0, 1], ylim=[0, 1.02],
              xlabel="Recall", ylabel="Precision",
              title="Precision-Recall Curve")
    ax_pr.legend(fontsize=9)
    ax_pr.grid(True, alpha=0.3)

    # ── (D) Per-Class Precision / Recall / F1 Bars ────────────────────────
    ax_bar = fig.add_subplot(gs[1, 0:2])
    prec_pc = precision_score(labels, preds, average=None, zero_division=0)
    rec_pc  = recall_score(labels, preds,    average=None, zero_division=0)
    f1_pc   = f1_score(labels, preds,        average=None, zero_division=0)
    x_      = np.arange(len(class_names))
    w_      = 0.25
    b1 = ax_bar.bar(x_ - w_, prec_pc, w_, label="Precision", color="#4C72B0", alpha=0.85)
    b2 = ax_bar.bar(x_,      rec_pc,  w_, label="Recall",    color="#DD8452", alpha=0.85)
    b3 = ax_bar.bar(x_ + w_, f1_pc,   w_, label="F1-Score",  color="#55A868", alpha=0.85)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.annotate(f"{h:.3f}",
                            xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9)
    ax_bar.set(xticks=x_, xticklabels=class_names, ylim=[0, 1.15],
               xlabel="Class", ylabel="Score",
               title="Per-Class Precision, Recall & F1-Score")
    ax_bar.legend(fontsize=10)
    ax_bar.grid(axis="y", alpha=0.3)

    # ── (E) Summary Scorecard ─────────────────────────────────────────────
    ax_sc = fig.add_subplot(gs[1, 2])
    ax_sc.axis("off")

    scorecard = [
        ("Accuracy",         f"{metrics_dict['accuracy']:.4f}"),
        ("Precision (macro)",f"{metrics_dict['precision']:.4f}"),
        ("Recall (macro)",   f"{metrics_dict['recall']:.4f}"),
        ("F1-Score (macro)", f"{metrics_dict['f1']:.4f}"),
        ("AUC-ROC",          f"{metrics_dict['auc']:.4f}"),
        ("Specificity",      f"{metrics_dict['specificity']:.4f}"),
        ("Avg. Precision",   f"{ap:.4f}"),
    ]

    ax_sc.set_title("Metrics Summary", fontsize=13, fontweight="bold", pad=10)

    row_colors = ["#EAF4FB", "#FFFFFF"]
    for idx, (name, val) in enumerate(scorecard):
        y_pos = 0.92 - idx * 0.13
        bg_color = row_colors[idx % 2]
        ax_sc.add_patch(plt.Rectangle((0.02, y_pos - 0.05), 0.96, 0.12,
                                       transform=ax_sc.transAxes,
                                       color=bg_color, zorder=0))
        ax_sc.text(0.08, y_pos, name, transform=ax_sc.transAxes,
                   fontsize=11, va="center", ha="left", color="#333333")
        ax_sc.text(0.92, y_pos, val,  transform=ax_sc.transAxes,
                   fontsize=12, va="center", ha="right",
                   fontweight="bold", color="#1a5276")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] Metrics dashboard saved → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main(checkpoint_path: str = config.BEST_MODEL):
    device = torch.device(
        config.DEVICE if torch.cuda.is_available() else "cpu"
    )

    _, _, test_loader, _ = build_loaders(use_weighted_sampler=False)
    model                = load_model(checkpoint_path, device)

    labels, preds, probs, paths = run_inference(model, test_loader, device)

    # ── Compute all metrics ────────────────────────────────────────────────
    cm      = confusion_matrix(labels, preds)
    acc     = accuracy_score(labels, preds)
    prec    = precision_score(labels, preds, average="macro", zero_division=0)
    rec     = recall_score(labels, preds, average="macro", zero_division=0)
    f1      = f1_score(labels, preds, average="macro", zero_division=0)
    auc     = roc_auc_score(labels, probs)
    spec    = specificity_score(cm)
    report  = classification_report(labels, preds, target_names=config.CLASS_NAMES)

    metrics = dict(
        accuracy=acc, precision=prec, recall=rec,
        f1=f1, auc=auc, specificity=spec,
    )

    # ── Print summary ──────────────────────────────────────────────────────
    print("\n" + "═" * 55)
    print(f"  Accuracy        : {acc:.4f}")
    print(f"  Precision (macro): {prec:.4f}")
    print(f"  Recall (macro)  : {rec:.4f}")
    print(f"  F1-Score (macro): {f1:.4f}")
    print(f"  AUC-ROC         : {auc:.4f}")
    print(f"  Specificity     : {spec:.4f}")
    print("─" * 55)
    print(report)
    print("─" * 55)
    print("Confusion Matrix:")
    print(cm)
    print("═" * 55 + "\n")

    # ── Save all plots ─────────────────────────────────────────────────────
    os.makedirs(config.LOG_DIR, exist_ok=True)

    plot_confusion_matrix(
        cm, config.CLASS_NAMES,
        os.path.join(config.LOG_DIR, "confusion_matrix.png"),
    )
    plot_roc_curve(
        labels, probs, auc,
        os.path.join(config.LOG_DIR, "roc_curve.png"),
    )
    plot_precision_recall_curve(
        labels, probs,
        os.path.join(config.LOG_DIR, "precision_recall_curve.png"),
    )
    plot_per_class_metrics(
        labels, preds, config.CLASS_NAMES,
        os.path.join(config.LOG_DIR, "per_class_metrics.png"),
    )
    plot_metrics_dashboard(
        labels, preds, probs, config.CLASS_NAMES, metrics,
        os.path.join(config.LOG_DIR, "metrics_dashboard.png"),
    )

    # ── Misclassified samples ──────────────────────────────────────────────
    if paths:
        print("[Evaluate] Misclassified samples:")
        for lbl, pred, prob, fp in zip(labels, preds, probs, paths):
            if lbl != pred:
                status = "FP" if pred == 1 else "FN"
                print(f"  [{status}]  P(caries)={prob:.3f}  {fp}")


if __name__ == "__main__":
    main()