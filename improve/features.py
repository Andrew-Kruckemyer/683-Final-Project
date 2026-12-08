"""Feature extractors for the improvement experiments (cached to improve/cache/*.npy).

Backbones:
  resnet        Team baseline: ResNet50 layer4 mean+std on the 448px chip crop (4096-d)
  resnet_tiles  Same ResNet features averaged over a 3x3 grid of overlapping tiles of the
                chip crop, each tile resized to 448px, so markings are seen at ~3x detail
  convnext       ConvNeXt-Small (newer ImageNet CNN) stage-4 mean+std on the 448px crop (1536-d)
  convnext_tiles ConvNeXt features averaged over the same 3x3 tiles
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import detect as baseline  # noqa: E402

CACHE = ROOT / "improve" / "cache"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def square_448(im):
    side = max(im.size)
    sq = Image.new("RGB", (side, side), "white")
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    a = np.asarray(sq.resize((448, 448), Image.Resampling.BICUBIC), np.float32) / 255
    return ((a - MEAN) / STD).transpose(2, 0, 1)


def tiles(im, n=3, overlap=0.25):
    """n x n overlapping tiles covering the chip crop."""
    w, h = im.size
    tw, th = w / (n - (n - 1) * overlap), h / (n - (n - 1) * overlap)
    out = []
    for i in range(n):
        for j in range(n):
            l, t = i * tw * (1 - overlap), j * th * (1 - overlap)
            out.append(im.crop((int(l), int(t), int(l + tw), int(t + th))))
    return out


class ResNet:
    dim = 4096

    def __init__(self, dev):
        self.model, self.dev = baseline.encoder(dev), dev

    def __call__(self, arrays):
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(np.stack(arrays)).to(self.dev)
            m = self.model
            for layer in [m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4]:
                x = layer(x)
            return torch.cat([x.mean((2, 3)), x.std((2, 3), unbiased=False)], 1).cpu().numpy()


class ConvNeXt:
    """ConvNeXt-Small (ImageNet-1k, torchvision): stage-4 feature map mean+std (1536-d)."""

    dim = 1536

    def __init__(self, dev):
        import torch
        from torchvision.models import convnext_small, ConvNeXt_Small_Weights

        torch.hub.set_dir(str(ROOT / "artifacts" / "hub"))
        self.model = convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1).eval().to(dev)
        self.dev = dev

    def __call__(self, arrays):
        import torch

        with torch.inference_mode():
            x = self.model.features(torch.from_numpy(np.stack(arrays)).to(self.dev))
            return torch.cat([x.mean((2, 3)), x.std((2, 3), unbiased=False)], 1).cpu().numpy()


def extract_one(path, net, tiled):
    chip = baseline.crop(baseline.rgb(path))[0]
    return extract_crop(chip, net, tiled)


def extract_crop(chip, net, tiled):
    if not tiled:
        return net([square_448(chip)])[0]
    return net([square_448(t) for t in tiles(chip)]).mean(0)


class Texture:
    """Team Task 2 hand-crafted texture histograms (48-d, no network)."""

    def __init__(self, dev):
        from task2.texture import texture_feature

        self.f = texture_feature


def make_net(backbone, dev):
    if backbone == "texture":
        return Texture(dev)
    return (ResNet if backbone.startswith("resnet") else ConvNeXt)(dev)


def extract(paths, backbone, dev="cpu", cache_name=None):
    """Return features for paths, caching by backbone + cache_name."""
    cache = CACHE / f"{cache_name}__{backbone}.npz" if cache_name else None
    names = [str(p) for p in paths]
    if cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["names"]) == names:
            return z["X"]
    net = make_net(backbone, dev)
    if backbone == "texture":
        X = np.stack([net.f(p) for p in paths])
    else:
        X = np.stack([extract_one(p, net, backbone.endswith("tiles")) for p in paths])
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, names=np.array(names))
    return X
