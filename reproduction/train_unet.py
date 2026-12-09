#!/usr/bin/env python
"""Train the paper's shallow U-Net to reproduce the fracture map from backscatter.

Uses patches made by make_patches.py. No bootstrapping: the released fracture map is
the training target directly.

  * Network: UNet(1, 2) from the paper's unet.py (2 outputs: no crevasse / crevasse)
  * Target: the fracture score y in [0,1] used as a SOFT label, i.e. the network is
    asked to predict probabilities [1-y, y]. Use --binary-threshold 0.5 to harden it.
  * Split: by geographic block (default 500 km squares) so neighbouring patches never
    end up on both sides of the train/validation split.
  * Checkpoints keep the paper's layout: torch.load(path)['model_state_dict'].

Usage:
    python train_unet.py --patch-dir patches_2021 --out-dir run1

Requires: numpy, torch (and unet.py in the same folder, or pass --unet-dir)
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

Row = dict[str, str]

# A pixel counts as "crevasse" when the authors' score is above this value.
CREVASSE_SCORE = 0.5
# Chance of applying each random flip during augmentation.
FLIP_PROB = 0.5
# Need at least this many geographic blocks to make a train/validation split.
MIN_BLOCKS = 2
KM_TO_M = 1000
# The U-Net halves the patch size three times, so patches must divide by 8.
PATCH_DIVISOR = 8


def read_index(patch_dir: str | Path) -> list[Row]:
    """Read the index.csv written by make_patches.py."""
    with (Path(patch_dir) / "index.csv").open() as fh:
        return list(csv.DictReader(fh))


def split_by_block(
    rows: list[Row], val_frac: float, block_km: float, seed: int
) -> tuple[list[Row], list[Row], list[str]]:
    """Split patches into train and validation sets by geographic block.

    Patches are grouped into square blocks of block_km kilometres. Whole blocks go to
    validation, so no block has patches in both sets.

    Args:
        rows: Rows of the patch index (index.csv). Each needs the map position of the patch
            in metres, under the keys "x_m" and "y_m".
        val_frac: Fraction of the blocks used for validation, between 0 and 1. At least
            one block is always used.
        block_km: Side of a block in kilometres.
        seed: Random seed that chooses which blocks go to validation.

    Returns:
        The training rows, the validation rows and the sorted names of the validation blocks.

    Raises:
        SystemExit: If the patches fall in a single block.
    """

    def block_key(r: Row) -> str:
        """Name the square geographic block that holds the patch (from its x_m and y_m)."""
        block_m = block_km * KM_TO_M
        return f"{int(float(r['x_m']) // block_m)}_{int(float(r['y_m']) // block_m)}"

    groups = sorted({block_key(r) for r in rows})
    if len(groups) < MIN_BLOCKS:
        raise SystemExit(
            "Only one geographic block found; lower --block-km to get a split."
        )
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_val = max(1, round(val_frac * len(groups)))
    val_groups = set(groups[:n_val])
    train = [r for r in rows if block_key(r) not in val_groups]
    val = [r for r in rows if block_key(r) in val_groups]
    return train, val, sorted(val_groups)


def patch_size_of(rows: list[Row], patch_dir: str | Path) -> int:
    """Return the patch size from the index, or from the first saved patch if it is missing."""
    if "patch_size" in rows[0]:
        return int(rows[0]["patch_size"])
    first = np.load(Path(patch_dir) / "patches" / f"{rows[0]['patch_id']}.npz")
    return int(first["label"].shape[-1])


def drop_overlapping(
    train: list[Row], val: list[Row], size: int
) -> tuple[list[Row], int]:
    """Drop training patches that share any pixel with a validation patch.

    Patches made with a stride smaller than the patch size overlap their neighbours, so
    two patches on either side of a block boundary can share pixels. Two square patches
    share pixels when both their row and column offsets are smaller than the patch size.
    """
    if not train or not val:
        return train, 0
    train_rows = np.array([int(r["row_px"]) for r in train])
    train_cols = np.array([int(r["col_px"]) for r in train])
    clash = np.zeros(len(train), dtype=bool)
    for r in val:
        row, col = int(r["row_px"]), int(r["col_px"])
        clash |= (np.abs(train_rows - row) < size) & (np.abs(train_cols - col) < size)
    kept = [r for r, bad in zip(train, clash, strict=True) if not bad]
    return kept, int(clash.sum())


class PatchDataset(Dataset):
    """Patches saved by make_patches.py: image, soft label, and valid-pixel mask."""

    def __init__(
        self,
        patch_dir: str | Path,
        rows: list[Row],
        augment: bool,
        binary_threshold: float | None,
    ) -> None:
        """Remember which patches to load and how to prepare them."""
        self.dir = Path(patch_dir) / "patches"
        self.ids = [r["patch_id"] for r in rows]
        self.augment = augment
        self.thr = binary_threshold

    def __len__(self) -> int:
        """Return the number of patches."""
        return len(self.ids)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load patch i as (image, label, valid), all as tensors."""
        z = np.load(self.dir / f"{self.ids[i]}.npz")
        img = z["image"].astype(np.float32)  # (1,P,P) in [0,1]
        y = z["label"].astype(np.float32)  # (P,P) in [0,1]
        valid = z["valid"].astype(np.float32)  # (P,P)
        if self.thr is not None:
            y = (y > self.thr).astype(np.float32)
        if self.augment:
            # flips change apparent radar look direction; optional (--augment none)
            if np.random.rand() < FLIP_PROB:
                img, y, valid = img[:, :, ::-1], y[:, ::-1], valid[:, ::-1]
            if np.random.rand() < FLIP_PROB:
                img, y, valid = img[:, ::-1, :], y[::-1, :], valid[::-1, :]
        img = (img - 0.5) / 0.5  # same rescaling as the paper's script
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (img, y, valid))


def soft_ce(
    logits: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, class_w: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy against soft targets [1-y, y], ignoring invalid pixels.

    Args:
        logits: Class scores of shape (N, 2, H, W): channel 0 is background, channel 1 crevasse.
        y: Crevasse score of each pixel, shape (N, H, W), with values from 0 to 1.
        valid: Shape (N, H, W); 1 for pixels with data and 0 for invalid pixels.
        class_w: Weights of the two classes, shape (2,).

    Returns:
        The weighted mean loss over the valid pixels, as a scalar tensor.
    """
    target = torch.stack([1 - y, y], dim=1)
    ce = F.cross_entropy(logits, target, weight=class_w, reduction="none")  # (N,H,W)
    denom = (valid * (class_w[0] * (1 - y) + class_w[1] * y)).sum().clamp(min=1e-6)
    return (ce * valid).sum() / denom


def safe_div(a: float, b: float) -> float:
    """Divide a by b, returning NaN when b is zero."""
    return a / b if b else float("nan")


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_w: torch.Tensor,
    thresh: float,
) -> dict[str, float]:
    """Return validation loss, pixel precision/recall/IoU, and mean absolute error.

    Args:
        model: Network that maps an image batch (N, 1, H, W) to class scores (N, 2, H, W).
        loader: Yields batches of (image, label, valid) as made by PatchDataset: label and
            valid have shape (N, H, W).
        device: Device where the batches are processed.
        class_w: Class weights for the loss, shape (2,).
        thresh: Crevasse probability above which a pixel counts as predicted crevasse.

    Returns:
        A dict with val_loss, precision, recall, iou and mean_abs_err. A ratio with no
        pixels to divide by is NaN.
    """
    model.eval()
    loss_sum, n = 0.0, 0
    tp = fp = fn = 0
    abs_err, n_pix = 0.0, 0
    for img, y, valid in loader:
        img, y, valid = img.to(device), y.to(device), valid.to(device)
        logits = model(img)
        loss_sum += soft_ce(logits, y, valid, class_w).item()
        n += 1
        prob = torch.softmax(logits, dim=1)[:, 1]
        known = valid > 0
        pred, truth = prob > thresh, y > CREVASSE_SCORE
        tp += (pred & truth & known).sum().item()
        fp += (pred & ~truth & known).sum().item()
        fn += (~pred & truth & known).sum().item()
        abs_err += ((prob - y).abs() * valid).sum().item()
        n_pix += valid.sum().item()
    p, r = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    return {
        "val_loss": loss_sum / max(n, 1),
        "precision": p,
        "recall": r,
        "iou": safe_div(tp, tp + fp + fn),
        "mean_abs_err": safe_div(abs_err, n_pix),
    }


def pick_device() -> torch.device:
    """Use a CUDA GPU if present, then Apple's MPS, otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    """Parse the command line, train the network, and save checkpoints."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--patch-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--unet-dir", default=None, help="Folder containing the paper's unet.py"
    )
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument(
        "--block-km",
        type=float,
        default=500.0,
        help="Size of geographic blocks for the split",
    )
    ap.add_argument(
        "--pos-weight", type=float, default=1.0, help="Class weight for 'crevasse'"
    )
    ap.add_argument(
        "--binary-threshold",
        type=float,
        default=None,
        help="If set (e.g. 0.5), harden labels to 0/1 instead of using soft scores",
    )
    ap.add_argument("--augment", choices=["none", "flip"], default="flip")
    ap.add_argument("--init", default=None, help="Checkpoint to start from")
    ap.add_argument(
        "--threshold", type=float, default=0.5, help="Probability cut-off for metrics"
    )
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.unet_dir:
        sys.path.insert(0, args.unet_dir)
    from unet import UNet  # the paper's network definition

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = read_index(args.patch_dir)
    train_rows, val_rows, val_groups = split_by_block(
        rows, args.val_frac, args.block_km, args.seed
    )
    train_rows, n_dropped = drop_overlapping(
        train_rows, val_rows, patch_size_of(rows, args.patch_dir)
    )
    if n_dropped:
        print(
            f"dropped {n_dropped} training patches that share pixels with validation patches"
        )
    split = {
        "val_blocks": val_groups,
        "train_patches": [r["patch_id"] for r in train_rows],
        "val_patches": [r["patch_id"] for r in val_rows],
    }
    with (out / "split.json").open("w") as fh:
        json.dump(split, fh, indent=1)
    print(
        f"patches: {len(train_rows)} train / {len(val_rows)} val   "
        f"(val blocks: {len(val_groups)})"
    )

    w = np.array([float(r["valid_frac"]) for r in train_rows])
    pos_share = np.average([float(r["pos_frac"]) for r in train_rows], weights=w)
    print(
        f"share of valid train pixels with score > 0.5: {100 * pos_share:.2f}%  "
        "(guide for --pos-weight)"
    )

    train_ds = PatchDataset(
        args.patch_dir, train_rows, args.augment == "flip", args.binary_threshold
    )
    val_ds = PatchDataset(args.patch_dir, val_rows, False, args.binary_threshold)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=len(train_ds) > args.batch_size,
    )
    val_dl = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )

    patch = train_ds[0][0].shape[-1]
    if patch % PATCH_DIVISOR:
        raise SystemExit(f"Patch size {patch} must be divisible by {PATCH_DIVISOR}.")
    device = pick_device()
    print(f"device: {device}")
    model = UNet(1, 2)
    if args.init:
        model.load_state_dict(
            torch.load(args.init, map_location="cpu")["model_state_dict"]
        )
        print(f"initialised from {args.init}")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    class_w = torch.tensor([1.0, args.pos_weight], device=device)

    best, fields = float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for img, y, valid in train_dl:
            img, y, valid = img.to(device), y.to(device), valid.to(device)
            opt.zero_grad()
            loss = soft_ce(model(img), y, valid, class_w)
            loss.backward()
            opt.step()
            run += loss.item()
            n += 1
        m = evaluate(model, val_dl, device, class_w, args.threshold)
        rec = {
            "epoch": epoch,
            "train_loss": run / max(n, 1),
            **m,
            "seconds": round(time.time() - t0, 1),
        }
        print(
            f"epoch {epoch:02d}  train {rec['train_loss']:.4f}  val {rec['val_loss']:.4f}  "
            f"P/R/IoU {rec['precision']:.3f}/{rec['recall']:.3f}/{rec['iou']:.3f}  "
            f"MAE {rec['mean_abs_err']:.3f}"
        )
        if fields is None:
            fields = list(rec)
            with (out / "log.csv").open("w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=fields).writeheader()
        with (out / "log.csv").open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields).writerow(rec)

        ck = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "epoch": epoch,
            "args": vars(args),
        }
        torch.save(ck, out / f"ckpt_e{epoch:02d}.pt")
        if rec["val_loss"] < best:
            best = rec["val_loss"]
            torch.save(ck, out / "best.pt")
    print(f"done. best validation loss {best:.4f} (saved as best.pt)")


if __name__ == "__main__":
    main()
