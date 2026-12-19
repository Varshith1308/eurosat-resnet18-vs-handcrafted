"""
CSCE 5222 Course Project - shared helpers for both tracks.

Import it at the top of your notebook:

    from common import *

Everything here is plumbing that has to be identical across students so that numbers are comparable:
the seed, the split, the metrics, the perturbations and the timer. None of it is a feature extractor or a
model - those are your project. You may read and copy any of this code; do not change it (if you need
different behavior, write your own function in the notebook and say so in the report).

Functions
---------
set_seed(seed)                     seed Python, NumPy and (if installed) PyTorch
print_versions()                   library versions + seed, for the first cell of the notebook
index_folder(root)                 DataFrame [path, label] for a folder-per-class dataset
make_split(index, out_csv)         stratified 70/15/15 TRAIN/VAL/TEST split, written to splits.csv
load_split(csv_path)               read splits.csv back and print its fingerprint
subsample_train(df, fraction)      stratified subset of TRAIN, indexed by position in TRAIN (Part 4.2)
load_image(path, size, gray)       uint8 RGB (H, W, 3) or gray (H, W) array
show_grid(images, titles)          a grid of images
evaluate(y_true, y_pred, classes)  accuracy, macro-F1, per-class recall, confusion matrix
bootstrap_ci(y_true, y_pred)       95% bootstrap interval for accuracy or macro-F1
most_confused(cm, classes, k)      the k most confused pairs of classes, both directions counted
perturb(img, kind, level)          one corruption from PERTURBATIONS, applied to a uint8 RGB image
Timer                              context manager: with Timer("HOG, 500 images") as t: ...
save_table(df, name)               write results/<name>.csv and return the DataFrame
ImageListDataset                   (Track B) a torch Dataset over the rows of a split DataFrame
"""

from __future__ import annotations

import hashlib
import io
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

SEED = 5222
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
RESULTS = Path("results")

__all__ = [
    "SEED", "RESULTS", "PERTURBATIONS", "set_seed", "print_versions", "index_folder", "make_split",
    "load_split", "split_fingerprint", "subsample_train", "load_image", "show_grid", "evaluate",
    "bootstrap_ci", "most_confused", "perturb", "Timer", "save_table", "ImageListDataset",
    "np", "pd", "Path", "Image",
]


# --------------------------------------------------------------------------------------------- seeds
def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch (when installed). Call it once in the first cell."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def print_versions() -> None:
    """Print the versions the grader needs to reproduce your numbers."""
    print(f"python       {sys.version.split()[0]}  ({platform.platform()})")
    for name in ["numpy", "pandas", "sklearn", "skimage", "cv2", "scipy", "PIL", "matplotlib",
                 "torch", "torchvision"]:
        try:
            mod = __import__(name)
            print(f"{name:12s} {getattr(mod, '__version__', '?')}")
        except ImportError:
            print(f"{name:12s} not installed")
    try:
        import torch
        dev = "cuda: " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        print(f"{'device':12s} {dev}  ({os.cpu_count()} CPU cores)")
    except ImportError:
        print(f"{'device':12s} cpu  ({os.cpu_count()} CPU cores)")
    print(f"{'seed':12s} {SEED}")


# ---------------------------------------------------------------------------------------------- data
def index_folder(root) -> pd.DataFrame:
    """Index a folder-per-class dataset: root/<class name>/<image file>.

    Returns a DataFrame with columns `path` (relative to the current directory when possible) and `label`
    (the class folder's name), sorted so the order never depends on the file system.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder - run prepare_data.py first, or fix the path")
    rows = []
    for cls in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(cls.rglob("*")):
            if f.suffix.lower() in IMAGE_EXTENSIONS and f.is_file():
                rows.append((str(f), cls.name))
    if not rows:
        raise ValueError(f"no images found under {root}/<class>/")
    return pd.DataFrame(rows, columns=["path", "label"])


def split_fingerprint(df: pd.DataFrame) -> dict:
    """Short hash of each split's sorted file names: equal fingerprints mean an identical split."""
    out = {}
    for name in ["train", "val", "test"]:
        names = sorted(Path(p).name + "|" + lab for p, lab in
                       df.loc[df["split"] == name, ["path", "label"]].itertuples(index=False))
        out[name] = hashlib.md5("\n".join(names).encode()).hexdigest()[:10]
    return out


def _print_split(df: pd.DataFrame) -> None:
    counts = df.pivot_table(index="label", columns="split", values="path", aggfunc="count",
                            fill_value=0)[["train", "val", "test"]]
    counts.loc["TOTAL"] = counts.sum()
    print(counts.to_string())
    fp = split_fingerprint(df)
    print("fingerprints:", "  ".join(f"{k.upper()} {v}" for k, v in fp.items()))


def make_split(index: pd.DataFrame, out_csv="splits.csv", fractions=(0.70, 0.15, 0.15),
               seed: int = SEED) -> pd.DataFrame:
    """Stratified TRAIN/VAL/TEST split of an index from index_folder(), written to `out_csv`.

    Run it ONCE. Afterwards always use load_split(), so the split can never change under you.
    """
    from sklearn.model_selection import train_test_split

    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    if Path(out_csv).exists():
        raise FileExistsError(f"{out_csv} exists - use load_split('{out_csv}') instead of re-splitting")
    small = index["label"].value_counts()
    small = small[small < 20]
    if len(small):
        raise ValueError(f"classes with fewer than 20 images cannot be split 70/15/15: {dict(small)}")
    train_f, val_f, test_f = fractions
    rest, test = train_test_split(index, test_size=test_f, stratify=index["label"], random_state=seed)
    train, val = train_test_split(rest, test_size=val_f / (train_f + val_f), stratify=rest["label"],
                                  random_state=seed)
    df = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    df = df.sort_values(["split", "label", "path"]).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}: {len(df)} images, {df['label'].nunique()} classes")
    _print_split(df)
    return df


def load_split(csv_path="splits.csv") -> pd.DataFrame:
    """Read the split written by make_split() and print its class counts and fingerprints."""
    df = pd.read_csv(csv_path)
    missing = [p for p in df["path"].head(50) if not Path(p).exists()]
    if missing:
        print(f"WARNING: {len(missing)} of the first 50 paths do not exist, e.g. {missing[0]} - "
              "run the notebook from the folder that holds data/")
    _print_split(df)
    return df


def subsample_train(df: pd.DataFrame, fraction: float, seed: int = SEED) -> pd.DataFrame:
    """A stratified `fraction` of the TRAIN rows (VAL and TEST are untouched and not returned).

    The returned frame's index is each row's POSITION among the TRAIN rows, in the order of splits.csv -
    the same order as `train_df = df[df["split"] == "train"].reset_index(drop=True)` - so cached TRAIN
    features are selected with `F_train[sub.index]`. Smaller fractions are subsets of larger ones only by
    chance; each fraction is its own stratified draw with the course seed.
    """
    from sklearn.model_selection import train_test_split

    train = df[df["split"] == "train"].reset_index(drop=True)
    if fraction >= 1.0:
        return train.copy()
    sub, _ = train_test_split(train, train_size=fraction, stratify=train["label"], random_state=seed)
    return sub.sort_index().copy()


def load_image(path, size=None, gray: bool = False) -> np.ndarray:
    """Load an image as uint8. RGB (H, W, 3) by default, (H, W) with gray=True.

    size: None keeps the original size; an int resizes to size x size; a (width, height) tuple resizes to
    exactly that. Resizing uses PIL's bilinear filter with antialiasing.
    """
    img = Image.open(path).convert("L" if gray else "RGB")
    if size is not None:
        wh = (size, size) if isinstance(size, int) else tuple(size)
        img = img.resize(wh, Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def show_grid(images, titles=None, ncols: int = 6, size: float = 2.0, cmap=None):
    """Show a list of images (arrays or paths) in a grid. Returns the matplotlib figure."""
    import matplotlib.pyplot as plt

    images = [load_image(im) if isinstance(im, (str, Path)) else im for im in images]
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, im in enumerate(images):
        ax = axes.ravel()[i]
        ax.imshow(im, cmap=cmap if cmap else ("gray" if im.ndim == 2 else None))
        if titles is not None:
            ax.set_title(str(titles[i]), fontsize=8)
    fig.tight_layout()
    plt.show()
    return fig


# ------------------------------------------------------------------------------------------- metrics
def evaluate(y_true, y_pred, classes, title: str = "", plot: bool = True, normalize: bool = True) -> dict:
    """Accuracy, macro-F1, per-class recall and the confusion matrix, printed and returned.

    `classes` is the list of class names in label order (the order you used to encode y). The confusion
    matrix rows are TRUE classes and columns PREDICTED classes; with normalize=True each row is divided by
    its count, so the diagonal is the per-class recall.
    """
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(classes))) if np.issubdtype(y_true.dtype, np.integer) else list(classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "per_class_recall": dict(zip(classes, recall)),
        "worst_class": (classes[int(np.argmin(recall))], float(recall.min())),
        "confusion_matrix": cm,
    }
    print(f"== {title}  n={len(y_true)}  accuracy={out['accuracy']:.4f}  macro-F1={out['macro_f1']:.4f}  "
          f"worst-class recall={out['worst_class'][1]:.3f} ({out['worst_class'][0]})")
    print(classification_report(y_true, y_pred, labels=labels, target_names=[str(c) for c in classes],
                                digits=3, zero_division=0))
    if plot:
        import matplotlib.pyplot as plt

        m = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
        k = len(classes)
        fig, ax = plt.subplots(figsize=(min(1 + 0.45 * k, 14), min(1 + 0.4 * k, 12)))
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
        ax.set_xticks(range(k), [str(c) for c in classes], rotation=90, fontsize=7)
        ax.set_yticks(range(k), [str(c) for c in classes], fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(title or "confusion matrix")
        if k <= 15:
            for i in range(k):
                for j in range(k):
                    ax.text(j, i, f"{m[i, j]:.2f}" if normalize else str(m[i, j]), ha="center",
                            va="center", fontsize=6, color="white" if m[i, j] > 0.5 * m.max() else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        plt.show()
    return out


def bootstrap_ci(y_true, y_pred, metric: str = "accuracy", n_boot: int = 2000, seed: int = SEED,
                 alpha: float = 0.05):
    """(point estimate, low, high): a percentile bootstrap interval over test images.

    Use it on TEST to say whether a difference between two pipelines is larger than the noise of a test set
    this size. metric: "accuracy" or "macro_f1".
    """
    from sklearn.metrics import f1_score

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if metric == "accuracy":
        fn = lambda t, p: float(np.mean(t == p))
    elif metric == "macro_f1":
        fn = lambda t, p: float(f1_score(t, p, average="macro", zero_division=0))
    else:
        raise ValueError("metric must be 'accuracy' or 'macro_f1'")
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = [fn(y_true[idx], y_pred[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return fn(y_true, y_pred), float(lo), float(hi)


def most_confused(cm: np.ndarray, classes, k: int = 3):
    """The k most confused PAIRS of classes in a count confusion matrix (rows true, columns predicted).

    Each unordered pair {a, b} appears once, ranked by its errors in both directions. Returns
    [(a, b, total, a_predicted_as_b, b_predicted_as_a), ...]; pairs with no errors are left out, so the
    list can be shorter than k.
    """
    cm = np.asarray(cm)
    pairs = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            total = int(cm[i, j] + cm[j, i])
            if total > 0:
                pairs.append((total, i, j))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(classes[i], classes[j], total, int(cm[i, j]), int(cm[j, i])) for total, i, j in pairs[:k]]


# -------------------------------------------------------------------------------------- perturbations
# Two default levels per corruption; Part 5 uses at least three kinds at both levels.
PERTURBATIONS = {
    "noise": [10, 25],          # additive Gaussian noise, standard deviation in gray levels (0-255)
    "blur": [1.0, 2.5],         # Gaussian blur, sigma in pixels at the image's original size
    "brightness": [0.6, 1.5],   # multiply every pixel by this factor, then clip to 0-255
    "rotation": [15, 45],       # rotate counter-clockwise by this many degrees, reflect-filled corners
    "downscale": [0.5, 0.25],   # shrink by this factor, then enlarge back (resolution loss)
    "jpeg": [30, 10],           # re-encode as JPEG at this quality
}


def perturb(img: np.ndarray, kind: str, level, seed: int = SEED) -> np.ndarray:
    """Apply one corruption to a uint8 RGB (H, W, 3) image and return a uint8 image of the same size.

    Apply it to the image as loaded from disk, BEFORE your pipeline's own resizing and normalization, so
    that both pipelines you compare see exactly the same corrupted pixels. `seed` only matters for noise:
    pass the image's row index so every image gets different, but reproducible, noise.
    """
    if img.dtype != np.uint8 or img.ndim != 3:
        raise ValueError("perturb() expects a uint8 RGB array of shape (H, W, 3)")
    h, w = img.shape[:2]
    if kind == "noise":
        rng = np.random.default_rng(seed)
        out = img.astype(np.float32) + rng.normal(0.0, float(level), img.shape)
    elif kind == "blur":
        return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=float(level))))
    elif kind == "brightness":
        out = img.astype(np.float32) * float(level)
    elif kind == "rotation":
        import cv2

        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(level), 1.0)
        return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    elif kind == "downscale":
        small = Image.fromarray(img).resize((max(1, round(w * level)), max(1, round(h * level))),
                                            Image.BILINEAR)
        return np.asarray(small.resize((w, h), Image.BILINEAR))
    elif kind == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=int(level))
        return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    else:
        raise ValueError(f"unknown perturbation {kind!r}; choose from {sorted(PERTURBATIONS)}")
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------ timing, tables
class Timer:
    """Wall-clock timer.

        with Timer("HOG on 500 TRAIN images", n=500) as t:
            feats = [hog_features(im) for im in images]
        t.seconds, t.per_item_ms
    """

    def __init__(self, label: str = "", n: int | None = None, quiet: bool = False):
        self.label, self.n, self.quiet = label, n, quiet
        self.seconds = float("nan")
        self.per_item_ms = float("nan")

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        if self.n:
            self.per_item_ms = 1000.0 * self.seconds / self.n
        if not self.quiet:
            per = f"  ({self.per_item_ms:.2f} ms per item, n={self.n})" if self.n else ""
            print(f"[time] {self.label}: {self.seconds:.2f} s{per}")
        return False


def save_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Write `df` to results/<name>.csv (these CSVs go in your zip) and return it for display."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"saved {path}  ({len(df)} rows)")
    return df


# --------------------------------------------------------------------------------------- Track B only
try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # Track A without PyTorch installed: everything above still works
    torch = None
    _TorchDataset = object


class ImageListDataset(_TorchDataset):
    """A PyTorch Dataset over the rows of a split DataFrame.

        classes = sorted(df["label"].unique())
        train_ds = ImageListDataset(df[df.split == "train"], classes, transform=train_tf)
        loader = torch.utils.data.DataLoader(train_ds, batch_size=32, shuffle=True)

    `corrupt` is an optional (kind, level) pair: the perturbation is applied to the loaded image before
    `transform`, with the row position as the noise seed (Part 5).
    """

    def __init__(self, frame: pd.DataFrame, classes, transform=None, corrupt=None):
        if torch is None:
            raise ImportError("ImageListDataset needs PyTorch: pip install torch torchvision")
        self.paths = list(frame["path"])
        index = {c: i for i, c in enumerate(classes)}
        self.targets = [index[c] for c in frame["label"]]
        self.transform, self.corrupt = transform, corrupt

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_image(self.paths[i])
        if self.corrupt is not None:
            img = perturb(img, self.corrupt[0], self.corrupt[1], seed=i)
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]
