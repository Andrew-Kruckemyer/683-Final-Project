"""Live demo: classify IC images with the final (Task 2) model and explain each decision.

Usage:
    python demo.py <image-or-folder> [--model task1|task2|texture] [--cam OUTDIR] [--output CSV]

For every image it prints the prediction, the model's confidence, and (when the
true label is known from an Authentic/Counterfeit folder or an A-/C- filename
prefix) whether the prediction was correct. With --cam it also saves a Grad-CAM
heatmap showing which part of the chip pushed the decision.
"""

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

import detect as baseline

ROOT = baseline.ROOT
MODELS = {
    "task1": baseline.TASK1_OUT / "classifier.joblib",
    "task2": ROOT / "improve" / "final_model.joblib",
    "texture": ROOT / "task2" / "artifacts" / "classifier.joblib",
}
MODEL_ALIASES = {"improved": "task2"}
NAMES = {0: "AUTHENTIC", 1: "COUNTERFEIT"}
GREEN, RED, DIM, BOLD, END = "\033[92m", "\033[91m", "\033[2m", "\033[1m", "\033[0m"


def true_label(path):
    parts = [p.lower() for p in path.parts]
    if "counterfeit" in parts:
        return 1
    if "authentic" in parts:
        return 0
    if path.name[:2] in ("A-", "C-"):
        return int(path.name[0] == "C")
    return None


def load(model_name):
    obj = joblib.load(MODELS[MODEL_ALIASES.get(model_name, model_name)])
    return obj["model"] if isinstance(obj, dict) else obj


def features(path, encoder, dev, model_name):
    model_name = MODEL_ALIASES.get(model_name, model_name)
    if model_name == "task1":
        return baseline.task1_feature(path, encoder, dev)
    resnet = baseline.feature(path, encoder, dev)
    if model_name == "task2":
        from improve.features import ResNet, extract_one

        net = ResNet.__new__(ResNet)
        net.model, net.dev = encoder, dev
        tiled = extract_one(path, net, tiled=True)
        return np.concatenate([resnet / np.sqrt(4096), tiled / np.sqrt(4096)])
    from task2.texture import texture_feature

    return np.concatenate((resnet, texture_feature(path)))


def linear_resnet_weights(pipe, model_name):
    """Collapse scaler + logistic head into weights over the 4,096 ResNet features."""
    head = pipe.steps[-1][1]
    coef = head.coef_[0]
    model_name = MODEL_ALIASES.get(model_name, model_name)
    if model_name in ("task1", "task2"):
        scaler = pipe.steps[0][1]
        return coef[:4096] / (np.sqrt(4096) * scaler.scale_[:4096]), scaler.mean_[:4096]
    ct = pipe.steps[0][1]
    scaler = ct.named_transformers_["resnet"]
    return coef[:4096] / scaler.scale_, scaler.mean_


def gradcam(path, encoder, dev, pipe, model_name, out_path):
    """Grad-CAM on ResNet layer4 for the counterfeit score of the linear head."""
    import torch

    w, _ = linear_resnet_weights(pipe, model_name)
    w = torch.tensor(w, dtype=torch.float32, device=dev)

    chip = baseline.crop(baseline.rgb(path))[0]
    side = max(chip.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(chip, ((side - chip.width) // 2, (side - chip.height) // 2))
    view = square.resize((448, 448), Image.Resampling.BICUBIC)
    a = np.asarray(view, dtype=np.float32) / 255
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = torch.from_numpy(a.transpose(2, 0, 1).copy()).unsqueeze(0).to(dev)

    with torch.enable_grad():
        for layer in [encoder.conv1, encoder.bn1, encoder.relu, encoder.maxpool,
                      encoder.layer1, encoder.layer2, encoder.layer3]:
            x = layer(x)
        fmap = encoder.layer4(x.detach()).detach().requires_grad_(True)
        f = torch.cat([fmap.mean((2, 3)), fmap.std((2, 3), unbiased=False)], 1)[0]
        score = (f * w).sum()  # counterfeit evidence (bias terms don't affect gradients)
        score.backward()
    alpha = fmap.grad.mean((2, 3), keepdim=True)
    cam = torch.relu((alpha * fmap).sum(1))[0].detach().cpu().numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heat = Image.fromarray(np.uint8(cam * 255)).resize(view.size, Image.Resampling.BILINEAR)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    axes[0].imshow(view)
    axes[0].set_title("Input (auto-cropped)")
    axes[1].imshow(view)
    axes[1].imshow(np.asarray(heat), cmap="jet", alpha=0.45)
    title = (
        "Whole-chip branch: counterfeit evidence"
        if MODEL_ALIASES.get(model_name, model_name) == "task2"
        else "Regions pushing toward COUNTERFEIT"
    )
    axes[1].set_title(title)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(path.name)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("--model", choices=(*MODELS, *MODEL_ALIASES), default="task2")
    ap.add_argument("--cam", type=Path, help="folder to save Grad-CAM heatmaps")
    ap.add_argument("--output", type=Path, help="optional CSV of image_id,predicted_label")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = ap.parse_args()

    paths = [args.input] if args.input.is_file() else baseline.images(args.input)
    if not paths:
        sys.exit("No images found.")

    t0 = time.time()
    dev = baseline.device(args.device)
    encoder = baseline.encoder(dev)
    pipe = load(args.model)
    print(f"{DIM}Loaded ResNet50 encoder + {args.model} classifier on {dev} in {time.time()-t0:.1f}s{END}\n")

    print(f"{BOLD}{'image':<34}{'prediction':<14}{'P(counterfeit)':>15}   {'truth':<12}{END}")
    rows, right, known = [], 0, 0
    for p in paths:
        t = time.time()
        f = features(p, encoder, dev, args.model).reshape(1, -1)
        prob = float(pipe.predict_proba(f)[0, 1])
        pred = int(pipe.predict(f)[0])
        truth = true_label(p)
        color = RED if pred else GREEN
        mark = ""
        if truth is not None:
            known += 1
            right += pred == truth
            mark = f"{NAMES[truth].lower():<12}{'✓' if pred == truth else '✗ WRONG'}"
        print(f"{p.name:<34}{color}{NAMES[pred]:<14}{END}{prob:>15.2f}   {mark}  {DIM}{time.time()-t:.1f}s{END}")
        image_id = p.name if args.input.is_file() else p.relative_to(args.input).as_posix()
        rows.append(dict(image_id=image_id, predicted_label=pred))
        if args.cam:
            gradcam(p, encoder, dev, pipe, args.model, args.cam / f"{p.stem}_cam.png")

    if known:
        print(f"\n{BOLD}Accuracy on labeled images: {right}/{known} = {right/known:.1%}{END}")
    if args.output:
        baseline.csvsave(args.output, rows, ["image_id", "predicted_label"])
        print(f"Wrote {len(rows)} predictions to {args.output}")
    if args.cam:
        print(f"Grad-CAM heatmaps saved to {args.cam}/")


if __name__ == "__main__":
    main()
