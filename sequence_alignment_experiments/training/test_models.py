#!/usr/bin/env python3
"""Evaluate trained models on the test dataset and compute metrics across seeds."""

from __future__ import annotations

import argparse
import json
from pyexpat import model
import sys
from pathlib import Path
from typing import Any
from pathlib import Path

import numpy as np
import torch
from data.data import AlignmentDataset
from model.DPGNN import DPGNN
from model.LTDPNet import LTDPNet
from model.LoopedTransformer import LoopedTransformer
from torch_geometric.loader import DataLoader
from tqdm import tqdm


def _task_target(batch: object, task: str) -> Any:
    if task == "sw":
        return batch.H_sw, torch.argmax(batch.H_sw)
    if task == "nw":
        return batch.H_nw, -1
    if task == "lcs":
        return batch.H_lcs, -1
    raise ValueError(f"Unsupported task: {task}")

def _load_val_dataset(device: Any) -> Any:
    val_dataset = AlignmentDataset(root="data/val_alignments.pt", device=device)
    return val_dataset

def _load_test_dataset(device: Any) -> Any:
    test_dataset = AlignmentDataset(root="data/test_alignments.pt", device=device)
    return test_dataset


def _evaluate_model(
    model: Any,
    task: str,
    val_loader: Any,
    test_loader: Any,
    forward_fn: Any,
) -> dict[str, float]:
    """Evaluate model on test set and return metrics."""
    criterion = torch.nn.MSELoss(reduction="sum")
    model.eval()

    val_loss = 0.0
    val_count = 0
    val_max_errors = []
    with torch.no_grad():
        for batch in val_loader:
            H, tgt_idx = _task_target(batch, task)
            out = forward_fn(model, batch)
            val_loss += float(criterion(out, H).item())
            val_count += H.numel()
            val_max_errors.append(abs(out[tgt_idx].item() - H[tgt_idx].item()))
    
    test_loss = 0.0
    test_count = 0
    test_max_errors = []
    
    with torch.no_grad():
        for batch in test_loader:
            H, tgt_idx = _task_target(batch, task)
            out = forward_fn(model, batch)
            test_loss += float(criterion(out, H).item())
            test_count += H.numel()
            test_max_errors.append(abs(out[tgt_idx].item() - H[tgt_idx].item()))
    metrics = {
        "val_loss": val_loss / max(val_count, 1),
        "val_max_error": float(np.mean(val_max_errors)) if val_max_errors else 0.0,
        "test_loss": test_loss / max(test_count, 1),
        "test_max_error": float(np.mean(test_max_errors)) if test_max_errors else 0.0,
    }
    return metrics


def _evaluate_dpgnn(task: str, seed: int, device: Any, ckpt_dir: Path) -> dict[str, float] | None:
    """Load and evaluate DPGNN model."""
    model_path = ckpt_dir / "best_model.pt"
    if not model_path.exists():
        return None
    
    model = DPGNN(5, 32, 32, 1, 3, 1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    val_dataset = _load_val_dataset(device)
    test_dataset = _load_test_dataset(device)
    val_loader = DataLoader(val_dataset, batch_size=1)
    test_loader = DataLoader(test_dataset, batch_size=1)
    
    metrics = _evaluate_model(
        model, task, val_loader, test_loader,
        forward_fn=lambda m, b: m(b).flatten(),
    )
    return metrics


def _evaluate_ltdpnet(task: str, seed: int, device: Any, ckpt_dir: Path) -> dict[str, float] | None:
    """Load and evaluate LTDPNet model."""
    model_path = ckpt_dir / "best_model.pt"
    if not model_path.exists():
        return None
    
    model = LTDPNet(
        vocab_size=5,
        embed_dim=32,
        qk_dim=32,
        symmetric_substitution=False,
        boundary_scale=0.0,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    val_dataset = _load_val_dataset(device)
    test_dataset = _load_test_dataset(device)
    val_loader = DataLoader(val_dataset, batch_size=1)
    test_loader = DataLoader(test_dataset, batch_size=1)
    
    metrics = _evaluate_model(
        model, task, val_loader, test_loader,
        forward_fn=lambda m, b: m(b.seq1_int, b.seq2_int)["table"].flatten(),
    )
    return metrics


def _evaluate_looped_transformer(
    task: str, seed: int, device: Any, ckpt_dir: Path, tropical: bool
) -> dict[str, float] | None:
    """Load and evaluate LoopedTransformer or TropicalTransformer model."""
    model_path = ckpt_dir / "best_model.pt"
    if not model_path.exists():
        return None
    
    model = LoopedTransformer(
        vocab_size=5,
        max_length=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=4,
        ff_dim=128,
        tropical_attn=tropical,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    val_dataset = _load_val_dataset(device)
    test_dataset = _load_test_dataset(device)
    val_loader = DataLoader(val_dataset, batch_size=1)
    test_loader = DataLoader(test_dataset, batch_size=1)

    metrics = _evaluate_model(
        model, task, val_loader, test_loader,
        forward_fn=lambda m, b: m(b.seq1_int, b.seq2_int)["table"].flatten(),
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate trained models on test dataset."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["dpgnn", "ltdpnet", "looped_transformer", "tropical_transformer"],
    )
    parser.add_argument("--task", required=True, choices=["sw", "nw", "lcs"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--project-root", type=str, default=".", help="Project root directory")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Evaluating {args.model} on task {args.task} across seeds {args.seeds}")
    print(f"Device: {device}")

    all_metrics = {"val_loss": [], "val_max_error": [], "test_loss": [], "test_max_error": []}

    for seed in tqdm(args.seeds, desc=f"{args.model} {args.task}"):
        # Determine checkpoint directory based on model
        if args.model == "dpgnn":
            arch = "dpgnn"
            ckpt_dir = project_root / f"checkpoints/{arch}/{args.task}/seed_{seed}"
            metrics = _evaluate_dpgnn(args.task, seed, device, ckpt_dir)
        elif args.model == "ltdpnet":
            ckpt_dir = project_root / f"checkpoints/ltdpnet/{args.task}/seed_{seed}"
            metrics = _evaluate_ltdpnet(args.task, seed, device, ckpt_dir)
        elif args.model == "looped_transformer":
            ckpt_dir = project_root / f"checkpoints/transformer/{args.task}/seed_{seed}"
            metrics = _evaluate_looped_transformer(args.task, seed, device, ckpt_dir, tropical=False)
        elif args.model == "tropical_transformer":
            ckpt_dir = project_root / f"checkpoints/tropical/{args.task}/seed_{seed}"
            metrics = _evaluate_looped_transformer(args.task, seed, device, ckpt_dir, tropical=True)
        else:
            raise ValueError(f"Unsupported model: {args.model}")

        if metrics is None:
            print(f"  Skipped seed {seed}: checkpoint not found", file=sys.stderr)
            continue

        for key, value in metrics.items():
            all_metrics[key].append(value)

    # Compute statistics
    results = {
        "model": args.model,
        "task": args.task,
        "seeds": args.seeds,
        "per_seed_metrics": {},
    }

    for metric_name, values in all_metrics.items():
        if values:
            results["per_seed_metrics"][metric_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "med": float(np.median(values)),
                "max": float(np.max(values)),
            }

    print("\n" + "=" * 60)
    print(f"Results: {args.model} {args.task}")
    print("=" * 60)
    print(json.dumps(results, indent=2))
    
    # Save results to file
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    torch.save(all_metrics, results_dir / f"{args.model}_{args.task}_metrics.pt")
    results_file = results_dir / f"{args.model}_{args.task}_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
