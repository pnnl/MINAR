#!/usr/bin/env python3
"""Run training jobs directly from notebook-derived Python code in parallel."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any

np = None
torch = None
DataLoader = None
tqdm = None
AlignmentDataset = None
DPGNN = None
LTDPNet = None
LoopedTransformer = None

LR_DICT = {
    ("dpgnn", "lcs"): 0.001,
    ("dpgnn", "nw"): 0.001,
    ("dpgnn", "sw"): 0.001,
    ("ltdpnet", "lcs"): 0.005,
    ("ltdpnet", "nw"): 0.001,
    ("ltdpnet", "sw"): 0.005,
    ("looped_transformer", "lcs"): 0.001,
    ("looped_transformer", "nw"): 0.001,
    ("looped_transformer", "sw"): 0.001,
    ("tropical_transformer", "lcs"): 0.005,
    ("tropical_transformer", "nw"): 0.001,
    ("tropical_transformer", "sw"): 0.001,
}

def _ensure_training_imports() -> None:
    global np, torch, DataLoader, tqdm, AlignmentDataset, DPGNN, LTDPNet, LoopedTransformer

    if torch is not None:
        return

    import numpy as _np
    import torch as _torch
    from data.data import AlignmentDataset as _AlignmentDataset
    from model.DPGNN import DPGNN as _DPGNN
    from model.LTDPNet import LTDPNet as _LTDPNet
    from model.LoopedTransformer import LoopedTransformer as _LoopedTransformer
    from torch_geometric.loader import DataLoader as _DataLoader
    from tqdm import tqdm as _tqdm

    np = _np
    torch = _torch
    DataLoader = _DataLoader
    tqdm = _tqdm
    AlignmentDataset = _AlignmentDataset
    DPGNN = _DPGNN
    LTDPNet = _LTDPNet
    LoopedTransformer = _LoopedTransformer


def _set_seed(seed: int) -> None:
    _ensure_training_imports()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _task_target(batch: object, task: str) -> Any:
    if task == "sw":
        return batch.H_sw, batch.H_sw.argmax()
    if task == "nw":
        return batch.H_nw, -1
    if task == "lcs":
        return batch.H_lcs, -1
    raise ValueError(f"Unsupported task: {task}")


def _load_datasets(device: Any) -> tuple[Any, Any, Any]:
    _ensure_training_imports()
    train_dataset = AlignmentDataset(root="data/train_alignments.pt", device=device)
    val_dataset = AlignmentDataset(root="data/val_alignments.pt", device=device)
    test_dataset = AlignmentDataset(root="data/test_alignments.pt", device=device)
    return train_dataset, val_dataset, test_dataset


def _save_checkpoints(
    ckpt_dir: Path,
    best_model_state: object,
    model_checkpoints: list,
    score_losses: list,
    val_losses: list,
    max_score_errors: list,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_model_state, ckpt_dir / "best_model.pt")
    torch.save(model_checkpoints, ckpt_dir / "model_checkpoints.pt")
    torch.save(score_losses, ckpt_dir / "score_losses.pt")
    torch.save(val_losses, ckpt_dir / "val_losses.pt")
    torch.save(max_score_errors, ckpt_dir / "max_score_errors.pt")


def _run_training_loop(
    model: Any,
    task: str,
    epochs: int,
    train_loader: Any,
    val_loader: Any,
    lr: float,
    forward_fn: Any,
    count_fn: Any,
) -> tuple[dict[str, object], tuple]:
    """forward_fn(model, batch) -> flat output tensor; count_fn(batch, H) -> normalization denominator."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = torch.nn.MSELoss(reduction="sum")

    model_checkpoints: list = []
    score_losses: list = []
    val_losses: list = []
    max_score_errors: list = []
    best_loss = float("inf")
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in train_loader:
            optimizer.zero_grad()
            H, _ = _task_target(batch, task)
            out = forward_fn(model, batch)
            loss = criterion(out, H)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            total_count += count_fn(batch, H)
        score_losses.append(total_loss / max(total_count, 1))
        model_checkpoints.append(model.state_dict().copy())

        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                H, tgt_idx = _task_target(batch, task)
                out = forward_fn(model, batch)
                val_loss += float(criterion(out, H).item())
                val_count += count_fn(batch, H)
                max_score_errors.append(abs(out[tgt_idx].item() - H[tgt_idx].item()))

        epoch_val_loss = val_loss / max(val_count, 1)
        val_losses.append(epoch_val_loss)

        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            best_model_state = model.state_dict().copy()

        print(f"Epoch {epoch}: score_loss={score_losses[-1]}, max_score_error={max_score_errors[-1]}")

    metrics = {
        "best_loss": best_loss,
        "best_epoch": int(val_losses.index(best_loss)) if val_losses else -1,
        "final_train_loss": float(score_losses[-1]) if score_losses else None,
        "final_val_loss": float(val_losses[-1]) if val_losses else None,
    }
    return metrics, (best_model_state, model_checkpoints, score_losses, val_losses, max_score_errors)


def _train_dpgnn(task: str, seed: int, epochs: int, lr:float, device: Any) -> dict[str, object]:
    _ensure_training_imports()
    train_dataset, val_dataset, _ = _load_datasets(device)
    model = DPGNN(5, 32, 32, 1, 3, 1).to(device)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1)
    metrics, ckpt_data = _run_training_loop(
        model, task, epochs, train_loader, val_loader, lr,
        forward_fn=lambda m, b: m(b).flatten(),
        count_fn=lambda b, H: int(b.num_nodes),
    )
    _save_checkpoints(Path(f"checkpoints/dpgnn/{task}/seed_{seed}"), *ckpt_data)
    return metrics


def _train_ltdpnet(task: str, seed: int, epochs: int, lr: float, device: Any) -> dict[str, object]:
    _ensure_training_imports()
    train_dataset, val_dataset, _ = _load_datasets(device)
    model = LTDPNet(
        vocab_size=5,
        embed_dim=32,
        qk_dim=32,
        symmetric_substitution=False,
        boundary_scale=0.0,
    ).to(device)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1)
    metrics, ckpt_data = _run_training_loop(
        model, task, epochs, train_loader, val_loader, lr,
        forward_fn=lambda m, b: m(b.seq1_int, b.seq2_int)["table"].flatten(),
        count_fn=lambda b, H: int(H.numel()),
    )
    _save_checkpoints(Path(f"checkpoints/ltdpnet/{task}/seed_{seed}"), *ckpt_data)
    return metrics


def _train_looped_transformer(task: str, seed: int, epochs: int, lr: float, device: Any, tropical: bool) -> dict[str, object]:
    _ensure_training_imports()
    train_dataset, val_dataset, _ = _load_datasets(device)
    model = LoopedTransformer(
        vocab_size=5,
        max_length=64,
        embed_dim=32,
        hidden_dim=64,
        num_heads=4,
        ff_dim=128,
        tropical_attn=tropical,
    ).to(device)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1)
    arch = "tropical" if tropical else "transformer"
    metrics, ckpt_data = _run_training_loop(
        model, task, epochs, train_loader, val_loader, lr,
        forward_fn=lambda m, b: m(b.seq1_int, b.seq2_int)["table"].flatten(),
        count_fn=lambda b, H: int(H.numel()),
    )
    _save_checkpoints(Path(f"checkpoints/{arch}/{task}/seed_{seed}"), *ckpt_data)
    return metrics


def _run_one_job(
    project_root_str: str,
    model_name: str,
    task: str,
    seed: int,
    epochs: int,
    logs_dir_str: str,
) -> dict[str, object]:
    project_root = Path(project_root_str)
    logs_dir = Path(logs_dir_str)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{model_name}_{task}_seed_{seed}.log"

    os.chdir(project_root)
    start = time.time()
    result: dict[str, object] = {
        "model": model_name,
        "task": task,
        "seed": seed,
        "epochs": epochs,
        "status": "failed",
        "duration_sec": 0.0,
        "log": str(log_path),
    }

    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write(
                f"[{datetime.now().isoformat()}] Starting model={model_name} task={task} seed={seed} epochs={epochs}\n"
            )
            with redirect_stdout(log_file), redirect_stderr(log_file):
                _ensure_training_imports()
                _set_seed(seed)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                lr = LR_DICT.get((model_name, task), 0.001)
                if model_name == "dpgnn":
                    metrics = _train_dpgnn(task=task, seed=seed, epochs=epochs, lr=lr, device=device)
                elif model_name == "ltdpnet":
                    metrics = _train_ltdpnet(task=task, seed=seed, epochs=epochs, lr=lr, device=device)
                elif model_name == "looped_transformer":
                    metrics = _train_looped_transformer(task=task, seed=seed, epochs=epochs, lr=lr, device=device, tropical=False)
                elif model_name == "tropical_transformer":
                    metrics = _train_looped_transformer(task=task, seed=seed, epochs=epochs, lr=lr, device=device, tropical=True)
                else:
                    raise ValueError(f"Unsupported model: {model_name}")

                print("Run metrics:")
                print(json.dumps(metrics, indent=2))

            log_file.write(f"[{datetime.now().isoformat()}] Completed successfully\n")

        result["status"] = "ok"
    except Exception:
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"[{datetime.now().isoformat()}] FAILED\n")
            log_file.write(traceback.format_exc())
        result["error"] = traceback.format_exc()
    finally:
        result["duration_sec"] = round(time.time() - start, 2)

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a single training job. Use a SLURM array to sweep over combinations."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["dpgnn", "ltdpnet", "looped_transformer", "tropical_transformer"],
    )
    parser.add_argument("--task", required=True, choices=["sw", "nw", "lcs"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (default: 100).")
    args = parser.parse_args()

    if args.epochs <= 0:
        print("--epochs must be > 0", file=sys.stderr)
        return 2

    project_root = Path(__file__).resolve().parent.parent
    logs_dir = project_root / "logs" / "training"
    print(f"Running training job: model={args.model} task={args.task} seed={args.seed} epochs={args.epochs}")
    result = _run_one_job(
        str(project_root),
        args.model,
        args.task,
        args.seed,
        args.epochs,
        str(logs_dir),
    )

    status = result.get("status", "failed")
    print(
        f"[{status}] model={args.model} task={args.task} seed={args.seed} "
        f"({result.get('duration_sec', 0)}s)"
    )
    if status != "ok":
        print(f"  log: {result.get('log')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
