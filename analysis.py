"""Project analysis of 52 brine-site images.

Three representations are computed and visualized:
  1. RGB color statistics (simple baseline)
  2. Pretrained ResNet50 embeddings and intermediate feature maps
  3. A small convolutional autoencoder trained on the images

Run `python run.py` from the repository root. Images are read from
data/images/ unless the IMAGE_DIR environment variable points elsewhere.
Figures go to figures/; model weights, embeddings, and metrics go to results/.
"""

import base64
import io
import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = Path(os.environ.get("IMAGE_DIR", ROOT / "data" / "images"))
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

IMG_SIZE = 224  # input images are already 224x224
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Autoencoder settings
BATCH_SIZE = 8
EPOCHS = 60
LR = 1e-3
LATENT_CH = 2  # bottleneck is 14 x 14 x 2 = 392 values per image
VAL_FRAC = 0.2
REPEAT = 10  # augmented passes over the training set per epoch
SEED = 42


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def find_images():
    paths = sorted(p for p in IMAGE_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise FileNotFoundError(
            f"No images found in {IMAGE_DIR}. Put them there or set IMAGE_DIR."
        )
    for path in paths:
        with Image.open(path) as image:
            if image.size != (IMG_SIZE, IMG_SIZE):
                raise ValueError(f"{path.name} is {image.size}, expected 224x224.")
    return paths


def load_rgb(path):
    return Image.open(path).convert("RGB")


def content_mask(image):
    """True inside the bounding box of non-black pixels, False on the padding."""
    rows, cols = np.where(np.any(image > 10, axis=2))
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1] = True
    return mask


def save_figure(fig, name):
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def to_data_uri(image, quality):
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


# ---------------------------------------------------------------------------
# ResNet50
# ---------------------------------------------------------------------------
class ResNetImages(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_rgb(self.paths[i]))


def run_resnet(paths):
    """Return 2048-d embeddings and layer2-4 activations for every image."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Identity()
    model = model.to(device).eval()

    layer_outputs = {"layer2": [], "layer3": [], "layer4": []}

    def make_hook(name):
        def hook(module, inputs, output):
            layer_outputs[name].append(output.detach().cpu())
        return hook

    hooks = [
        getattr(model, name).register_forward_hook(make_hook(name))
        for name in layer_outputs
    ]

    embeddings = []
    with torch.no_grad():
        for batch in DataLoader(ResNetImages(paths), batch_size=8, shuffle=False):
            embeddings.append(model(batch.to(device)).cpu().numpy())

    for hook in hooks:
        hook.remove()

    layer_outputs = {name: torch.cat(out) for name, out in layer_outputs.items()}
    return np.concatenate(embeddings), layer_outputs


def masked_channel_means(paths, layer_outputs):
    """Average each channel over the image content only, not the black padding."""
    masks = [
        torch.from_numpy(content_mask(np.array(load_rgb(path)))).float()
        for path in paths
    ]

    means = {}
    for name, activations in layer_outputs.items():
        results = []
        for i in range(len(paths)):
            mask = F.interpolate(
                masks[i][None, None], size=activations.shape[-2:], mode="nearest"
            )[0, 0]
            results.append(
                (activations[i] * mask).sum(dim=(1, 2)) / mask.sum().clamp(min=1)
            )
        means[name] = torch.stack(results)
    return means


def draw_overlay(ax, path, activation_map, vmax):
    """Show an image with one channel's activation map on top."""
    activation = F.interpolate(
        activation_map[None, None],
        size=(IMG_SIZE, IMG_SIZE),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    ax.imshow(load_rgb(path))
    ax.imshow(activation, cmap="inferno", alpha=0.5, vmin=0, vmax=vmax)
    ax.axis("off")


def plot_top_channel(paths, layer_outputs, means, layer, filename):
    """Five strongest and five weakest images for a layer's most variable channel."""
    channel = int(means[layer].std(dim=0).argmax())
    scores = means[layer][:, channel]
    strongest = torch.argsort(scores, descending=True)[:5]
    weakest = torch.argsort(scores)[:5]
    # One heatmap scale for all ten images
    vmax = layer_outputs[layer][torch.cat([strongest, weakest]), channel].max().item()

    fig, axes = plt.subplots(2, 5, figsize=(17, 8))
    for row, (group, indices) in enumerate(
        [("Strongest", strongest), ("Weakest", weakest)]
    ):
        for col, i in enumerate(indices.tolist()):
            ax = axes[row, col]
            draw_overlay(ax, paths[i], layer_outputs[layer][i, channel], vmax)
            ax.set_title(f"{group}: {paths[i].name}\nScore: {scores[i]:.3f}", fontsize=9)

    fig.suptitle(f"{layer}, channel {channel}: strongest vs. weakest responses")
    fig.tight_layout()
    save_figure(fig, filename)


def plot_five_channels(paths, layer_outputs, means):
    """Two strongest and two weakest images for five variable layer4 channels."""
    top = torch.argsort(means["layer4"].std(dim=0), descending=True)[:5]

    fig, axes = plt.subplots(5, 4, figsize=(16, 19))
    for row, channel in enumerate(top.tolist()):
        scores = means["layer4"][:, channel]
        selected = torch.cat([
            torch.argsort(scores, descending=True)[:2],
            torch.argsort(scores)[:2],
        ])
        # One heatmap scale per channel, across all images
        vmax = layer_outputs["layer4"][:, channel].max().item()

        for col, i in enumerate(selected.tolist()):
            ax = axes[row, col]
            draw_overlay(ax, paths[i], layer_outputs["layer4"][i, channel], vmax)
            group = "Strong" if col < 2 else "Weak"
            ax.set_title(
                f"Channel {channel} | {group} | {scores[i]:.3f}\n{paths[i].name}",
                fontsize=9,
            )

    fig.suptitle("ResNet50 layer4: comparing five variable channels", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save_figure(fig, "resnet_layer4_five_channels.png")


def write_resnet_explorer(paths, embeddings_2d):
    """Clickable PCA scatter of the ResNet50 embeddings."""
    names = [p.name for p in paths]
    df = pd.DataFrame({
        "PC1": embeddings_2d[:, 0],
        "PC2": embeddings_2d[:, 1],
        "filename": names,
        "site_id": [p.stem.replace("brine_site_", "") for p in paths],
    })
    fig = px.scatter(
        df,
        x="PC1",
        y="PC2",
        hover_name="site_id",
        custom_data=["filename"],
        title="PCA of ResNet50 Brine-Site Images",
    )
    fig.update_traces(marker=dict(size=12))
    images = {p.name: to_data_uri(load_rgb(p), quality=85) for p in paths}

    html = fig.to_html(full_html=True, include_plotlyjs=True, div_id="pca_plot")
    panel = f"""
    <div style="position:fixed; top:80px; right:20px;
                width:300px; background:white; padding:12px;
                border:1px solid #ccc; z-index:1000;">
        <h3 id="image_title">Click a point to view its image</h3>
        <img id="selected_image" style="width:100%;">
    </div>

    <script>
    const images = {json.dumps(images)};

    document.addEventListener("DOMContentLoaded", function() {{
        const plot = document.getElementById("pca_plot");

        plot.on("plotly_click", function(data) {{
            const filename = data.points[0].customdata[0];
            document.getElementById("selected_image").src = images[filename];
            document.getElementById("image_title").innerText = filename;
        }});
    }});
    </script>
    </body>
    """
    before, after = html.rsplit("</body>", 1)
    (FIG_DIR / "resnet_pca_explorer.html").write_text(
        before + panel + after, encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Color baseline
# ---------------------------------------------------------------------------
def color_features(paths):
    """Mean and std of R, G, B over image content (no padding): six numbers."""
    features = []
    for path in paths:
        image = np.array(load_rgb(path))
        pixels = image[content_mask(image)] / 255.0
        features.append(np.concatenate([pixels.mean(axis=0), pixels.std(axis=0)]))
    return np.array(features)


def plot_color_vs_resnet(color_2d, resnet_2d):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, points, title in zip(
        axes, [color_2d, resnet_2d], ["RGB color features (padding excluded)", "ResNet50 embeddings"]
    ):
        ax.scatter(points[:, 0], points[:, 1], s=60)
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.2)
    fig.suptitle("Comparing color-based and CNN-based image representations")
    fig.tight_layout()
    save_figure(fig, "color_vs_resnet_pca.png")


# ---------------------------------------------------------------------------
# Convolutional autoencoder
# ---------------------------------------------------------------------------
def down(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, inplace=True)
    )


def up(i, o):
    return nn.Sequential(
        nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)
    )


class ConvAE(nn.Module):
    def __init__(self, in_ch, latent_ch):
        super().__init__()
        self.encoder = nn.Sequential(
            down(in_ch, 32), down(32, 64), down(64, 128), down(128, 256),
            nn.Conv2d(256, latent_ch, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_ch, 256, 1), nn.ReLU(inplace=True),
            up(256, 128), up(128, 64), up(64, 32),
            nn.ConvTranspose2d(32, in_ch, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ReconstructionImages(Dataset):
    def __init__(self, images, transform, repeat=1):
        self.images, self.transform, self.repeat = images, transform, repeat

    def __len__(self):
        return len(self.images) * self.repeat

    def __getitem__(self, i):
        x = self.transform(self.images[i % len(self.images)])
        return x, x  # the target is the (augmented) input


def train_autoencoder(model, train_dl, val_dl, device, checkpoint):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5
    )

    def run_epoch(loader, train):
        model.train(train)
        total, n = 0.0, 0
        with torch.set_grad_enabled(train):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                loss = criterion(model(x), y)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total += loss.item() * x.size(0)
                n += x.size(0)
        return total / n

    history = {"train": [], "val": []}
    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(train_dl, True)
        val_loss = run_epoch(val_dl, False)
        scheduler.step(val_loss)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), checkpoint)
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} | train {train_loss:.5f} | val {val_loss:.5f}")

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return history, best_val


def plot_loss(history):
    fig = plt.figure(figsize=(6, 3.5))
    plt.plot(history["train"], label="train")
    plt.plot(history["val"], label="val")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.title("Loss")
    save_figure(fig, "autoencoder_loss.png")


def plot_reconstructions(originals, reconstructions, indices, title, filename):
    """Top row: originals. Bottom row: reconstructions. Shows up to eight."""
    indices = indices[:8]
    fig, axes = plt.subplots(2, len(indices), figsize=(1.8 * len(indices), 4))
    axes = np.atleast_2d(axes).reshape(2, len(indices))
    for col, i in enumerate(indices):
        for row, tensor in enumerate((originals[i], reconstructions[i])):
            axes[row, col].imshow(tensor.permute(1, 2, 0).numpy(), vmin=0, vmax=1)
            axes[row, col].axis("off")
    fig.suptitle(title)
    save_figure(fig, filename)


def run_autoencoder(paths):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Autoencoder device:", device)

    images = [
        load_rgb(p).resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS) for p in paths
    ]
    order = np.random.permutation(len(images))
    n_val = max(1, int(len(images) * VAL_FRAC))
    val_idx = order[:n_val].tolist()
    train_idx = order[n_val:].tolist()

    train_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
    ])
    eval_tf = T.ToTensor()
    train_dl = DataLoader(
        ReconstructionImages([images[i] for i in train_idx], train_tf, REPEAT),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_dl = DataLoader(
        ReconstructionImages([images[i] for i in val_idx], eval_tf),
        batch_size=BATCH_SIZE,
    )

    model = ConvAE(3, LATENT_CH).to(device)
    # Shape check from the notebook. It runs in training mode, so it also touches
    # the BatchNorm statistics; keep it so the script follows the original run.
    with torch.no_grad():
        z = model.encoder(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device))
    print("Bottleneck shape:", tuple(z.shape[1:]))
    history, best_val = train_autoencoder(
        model, train_dl, val_dl, device, RESULTS_DIR / "best_autoencoder.pt"
    )

    originals = torch.stack([eval_tf(image) for image in images])
    codes, outputs = [], []
    with torch.no_grad():
        for start in range(0, len(originals), 16):
            batch = originals[start:start + 16].to(device)
            code = model.encoder(batch)
            codes.append(code.flatten(1).cpu())
            outputs.append(model.decoder(code).cpu())
    embeddings = torch.cat(codes).numpy()
    reconstructions = torch.cat(outputs).clamp(0, 1)
    np.save(RESULTS_DIR / "autoencoder_embeddings.npy", embeddings)

    # PCA of the embeddings
    centered = embeddings - embeddings.mean(0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    variance = (singular ** 2) / (singular ** 2).sum()

    plot_loss(history)
    plot_reconstructions(originals, reconstructions, val_idx,
                         "Validation images",
                         "autoencoder_reconstructions_validation.png")
    plot_reconstructions(originals, reconstructions, train_idx,
                         "Training images",
                         "autoencoder_reconstructions_training.png")

    fig = plt.figure(figsize=(5, 4))
    plt.scatter(coords[:, 0], coords[:, 1])
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA of autoencoder embeddings")
    save_figure(fig, "autoencoder_pca.png")

    to_pil = T.ToPILImage()
    points = [
        {
            "name": str(path.relative_to(IMAGE_DIR)),
            "x": float(coords[i, 0]),
            "y": float(coords[i, 1]),
            "split": "val" if i in val_idx else "train",
            "orig": to_data_uri(images[i], quality=90),
            "recon": to_data_uri(to_pil(reconstructions[i]), quality=90),
        }
        for i, path in enumerate(paths)
    ]
    data = {"points": points, "var": [float(variance[0]), float(variance[1])]}
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    (FIG_DIR / "autoencoder_pca_explorer.html").write_text(html, encoding="utf-8")

    return {
        "best_val_mse": best_val,
        "final_train_mse": history["train"][-1],
        "final_val_mse": history["val"][-1],
        "pca_explained_variance": variance[:2].tolist(),
        "validation_images": [paths[i].name for i in val_idx],
    }


# ---------------------------------------------------------------------------
# Template for the autoencoder explorer page
# ---------------------------------------------------------------------------
HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Embedding explorer</title>
<style>
:root { --bg:#ffffff; --fg:#1a1a1a; --muted:#6b6b6b; --panel:#f4f4f2; --line:#cfcfcb; --train:#3b6fd4; --val:#e07a1f; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161616; --fg:#ececec; --muted:#9a9a9a; --panel:#212121; --line:#3a3a3a; --train:#6d97ee; --val:#f0953f; }
}
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, -apple-system, sans-serif; }
#wrap { display:flex; flex-wrap:wrap; gap:24px; padding:20px; align-items:flex-start; }
#left { flex:1 1 460px; max-width:760px; min-width:300px; }
#plot { width:100%; height:auto; background:var(--panel); border-radius:10px; display:block; }
#legend { margin-top:10px; color:var(--muted); display:flex; gap:18px; }
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }
#side { flex:0 1 480px; min-width:260px; }
#empty { color:var(--muted); padding:40px 0; }
h2 { font-size:16px; margin:0 0 4px; word-break:break-all; }
#meta { color:var(--muted); margin-bottom:12px; }
.pair { display:flex; flex-wrap:wrap; gap:12px; }
figure { margin:0; }
figure img { display:block; width:224px; max-width:100%; height:auto; border-radius:6px; background:var(--panel); }
figcaption { color:var(--muted); font-size:12px; margin-top:4px; }
.pt { cursor:pointer; stroke:var(--bg); stroke-width:1.5; }
.pt.train { fill:var(--train); }
.pt.val { fill:var(--val); }
.pt:hover { stroke:var(--fg); }
.pt.sel { stroke:var(--fg); stroke-width:3; }
.ax { fill:var(--muted); font-size:12px; }
.frame { fill:none; stroke:var(--line); }
</style>
</head>
<body>
<div id="wrap">
  <div id="left">
    <svg id="plot"></svg>
    <div id="legend">
      <span><span class="dot" style="background:var(--train)"></span>train</span>
      <span><span class="dot" style="background:var(--val)"></span>validation</span>
    </div>
  </div>
  <div id="side">
    <div id="empty">Click a point to see the image.</div>
    <div id="detail" hidden>
      <h2 id="name"></h2>
      <div id="meta"></div>
      <div class="pair">
        <figure><img id="orig" alt="original"><figcaption>Original</figcaption></figure>
        <figure><img id="recon" alt="reconstruction"><figcaption>Reconstruction</figcaption></figure>
      </div>
    </div>
  </div>
</div>
<script>
const D = __DATA__;
const pts = D.points;
const W = 640, H = 520, P = 48;
const NS = "http://www.w3.org/2000/svg";
const svg = document.getElementById("plot");
svg.setAttribute("viewBox", "0 0 " + W + " " + H);

const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
const x0 = Math.min(...xs), x1 = Math.max(...xs);
const y0 = Math.min(...ys), y1 = Math.max(...ys);
const sx = v => P + (v - x0) / ((x1 - x0) || 1) * (W - 2 * P);
const sy = v => H - P - (v - y0) / ((y1 - y0) || 1) * (H - 2 * P);

function make(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  svg.appendChild(e);
  return e;
}

make("rect", { x: P, y: P, width: W - 2 * P, height: H - 2 * P, class: "frame" });
make("text", { x: W / 2, y: H - 12, "text-anchor": "middle", class: "ax" },
     "PC1 (" + (D.var[0] * 100).toFixed(1) + "% of variance)");
make("text", { x: 14, y: H / 2, "text-anchor": "middle", class: "ax",
               transform: "rotate(-90 14 " + (H / 2) + ")" },
     "PC2 (" + (D.var[1] * 100).toFixed(1) + "% of variance)");

const circles = pts.map((p, i) => {
  const c = make("circle", { cx: sx(p.x), cy: sy(p.y), r: 8, class: "pt " + p.split });
  const t = document.createElementNS(NS, "title");
  t.textContent = p.name;
  c.appendChild(t);
  c.addEventListener("click", () => select(i));
  return c;
});

const $ = id => document.getElementById(id);
let selected = null;
function select(i) {
  if (selected !== null) circles[selected].classList.remove("sel");
  selected = i;
  const p = pts[i];
  circles[i].classList.add("sel");
  svg.appendChild(circles[i]);
  $("name").textContent = p.name;
  $("meta").textContent = p.split + " image | PC1 " + p.x.toFixed(2) + ", PC2 " + p.y.toFixed(2);
  $("orig").src = p.orig;
  $("recon").src = p.recon;
  $("empty").hidden = true;
  $("detail").hidden = false;
}
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    paths = find_images()
    print(f"Loaded {len(paths)} images from {IMAGE_DIR}")

    print("Running ResNet50...")
    embeddings, layer_outputs = run_resnet(paths)
    resnet_pca = PCA(n_components=2)
    resnet_2d = resnet_pca.fit_transform(embeddings)

    color_pca = PCA(n_components=2)
    color_2d = color_pca.fit_transform(color_features(paths))
    plot_color_vs_resnet(color_2d, resnet_2d)
    write_resnet_explorer(paths, resnet_2d)

    means = masked_channel_means(paths, layer_outputs)
    plot_top_channel(paths, layer_outputs, means, "layer3",
                     "resnet_layer3_top_channel.png")
    plot_top_channel(paths, layer_outputs, means, "layer4",
                     "resnet_layer4_top_channel.png")
    plot_five_channels(paths, layer_outputs, means)

    channel_summary = {}
    for name, values in means.items():
        std = values.std(dim=0)
        channel_summary[name] = {
            "mean_variation": std.mean().item(),
            "max_variation": std.max().item(),
            "top5_channels": torch.argsort(std, descending=True)[:5].tolist(),
        }

    print("Training autoencoder...")
    autoencoder_summary = run_autoencoder(paths)

    metrics = {
        "n_images": len(paths),
        "color_pca_explained_variance": color_pca.explained_variance_ratio_.tolist(),
        "resnet_pca_explained_variance": resnet_pca.explained_variance_ratio_.tolist(),
        "resnet_masked_channels": channel_summary,
        "autoencoder": autoencoder_summary,
    }
    text = json.dumps(metrics, indent=2)
    (RESULTS_DIR / "metrics.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
