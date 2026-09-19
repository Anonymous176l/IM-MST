from __future__ import annotations
import argparse
import importlib
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

def _import_attr(module_candidates: Sequence[str], attr: str):
    last_err: Optional[Exception] = None
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
            return getattr(mod, attr)
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise ImportError(f"Cannot import {attr} from candidates {module_candidates}. Last error: {last_err}")

get_loader_segment = _import_attr(
    ["data_factory.data_loader", "data_loader"],
    "get_loader_segment",
)

Solver = _import_attr(["solver_mtc"], "Solver")
GatheringLoss = _import_attr(["model.loss_functions", "loss_functions"], "GatheringLoss")

import torch
import torch.nn as nn

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def parse_cpu_list(s: str) -> List[int]:
    """Parse cpu list string like '0-31' or '0,1,2' or '0-3,8,10-12'."""
    s = (s or "").strip()
    if s in ("", "all", "auto"):
        return list(range(os.cpu_count() or 1))

    out: List[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a_i, b_i = int(a), int(b)
            out.extend(list(range(min(a_i, b_i), max(a_i, b_i) + 1)))
        else:
            out.append(int(part))
    out = sorted(set(out))
    return out if out else [0]

def _nan_fill(x: np.ndarray, strategy: str = "median") -> np.ndarray:
    if not np.isnan(x).any():
        return x
    y = x.copy()
    if strategy == "zero":
        return np.nan_to_num(y, nan=0.0)
    med = np.nanmedian(y)
    return np.nan_to_num(y, nan=float(med))

def _point_adjust(preds: np.ndarray, gt: np.ndarray) -> np.ndarray:
    anomaly_state = False
    preds = preds.astype(int).copy()
    gt = gt.astype(int)
    for i in range(len(gt)):
        if gt[i] == 1 and preds[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, -1, -1):
                if gt[j] == 0:
                    break
                preds[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                preds[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            preds[i] = 1
    return preds

def _zscore(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mu = float(np.mean(x))
    sd = float(np.std(x))
    return (x - mu) / (sd + eps)

def compute_imr_errors(
    *,
    data_path: str,
    dataset: str,
    split: str,
    patch_size: int,
    step: int,
    batch_size: int,
    prototype_path: str,
    top_k: int,
    fs: float,
    max_imf: Optional[int],
    hht_workers: int,
    cpu_list: str,
    pin_mode: str,
    mp_start: str,
    nan_strategy: str,
    out_path: Optional[str],
) -> np.ndarray:
    MemdHHT = _import_attr(["model.memd_hht", "memd_hht"], "MemdHHT")
    IMRPrototypeReconstructor = _import_attr(
        ["model.imr_prototype_bank", "imr_prototype_bank"],
        "IMRPrototypeReconstructor",
    )
    ihht_time_domain_recon = _import_attr(
        ["model.iHHT", "iHHT"],
        "ihht_time_domain_recon",
    )

    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'.")

    if not os.path.exists(prototype_path):
        raise FileNotFoundError(f"prototype_path not found: {prototype_path}")

    loaded = torch.load(prototype_path, map_location="cpu")
    if not isinstance(loaded, dict) or "prototype_memory" not in loaded:
        raise ValueError(f"Invalid prototype file: {prototype_path}")

    proto_mem: torch.Tensor = loaded["prototype_memory"].float()
    input_dim = int(loaded.get("input_dim", 2 * patch_size * 1))
    patch_size_from_cache = int(loaded.get("patch_size", patch_size))
    n_channels = int(loaded.get("n_channels", 1))
    num_prototypes = int(loaded.get("num_prototypes", proto_mem.shape[0]))
    fs_p = float(loaded.get("fs", fs))

    patch_size = patch_size_from_cache

    loaders = get_loader_segment(
        data_path=data_path,
        batch_size=batch_size,
        patch_size=patch_size,
        step=step,
        mode=split,
        dataset=dataset,
        val_ratio=0.2,
    )
    if split == "test":
        test_loader = loaders[0]
    else:
        train_loader = loaders[0]
        test_loader = train_loader

    parser_module = IMRPrototypeReconstructor(input_dim, num_prototypes, memory_size=100)
    if parser_module.prototype_library.prototype_memory.shape != proto_mem.shape:
        parser_module.prototype_library.prototype_memory = torch.nn.Parameter(proto_mem.clone())
    else:
        parser_module.prototype_library.prototype_memory.data.copy_(proto_mem)

    cpu_ids = parse_cpu_list(cpu_list)
    memd_hht = MemdHHT(
        fs=fs_p,
        max_imf=max_imf if max_imf is not None else 3,
        num_workers=hht_workers,
        cpu_ids=cpu_ids,
        pin_mode=pin_mode,
        mp_start=mp_start,
    )

    errors_rows: List[np.ndarray] = []

    from tqdm import tqdm

    for batch_x, _ in tqdm(test_loader, desc=f"IMR-{split}-cache"):
        try:
            results = memd_hht(batch_x)
        except Exception as e: 
            print(f"[Warning] MEMD/HHT failed for a batch: {e}")
            for _ in range(batch_x.shape[0]):
                errors_rows.append(np.full((patch_size,), np.nan, dtype=np.float32))
            continue

        for sample_idx, (_imfs, analytic_imfs, _inst_amp, _inst_freq) in enumerate(results):
            recon_analytic_list: List[np.ndarray] = []
            try:
                n_imfs = int(analytic_imfs.shape[0])
            except Exception:
                n_imfs = 0

            for imf_idx in range(n_imfs):
                analytic_imf = analytic_imfs[imf_idx]
                vec_real = analytic_imf.real.reshape(-1)
                vec_imag = analytic_imf.imag.reshape(-1)
                query_vec = np.concatenate([vec_real, vec_imag], axis=0)
                query_tensor = torch.from_numpy(query_vec).float().unsqueeze(0)

                recon_analytic, _, _ = parser_module.reconstruct_analytic_signal(
                    query_tensor,
                    top_k=top_k,
                    patch_size=patch_size,
                    n_channels=n_channels,
                )
                recon_analytic_list.append(recon_analytic[0])

            if recon_analytic_list:
                recon_analytic_all = np.stack(recon_analytic_list, axis=0)
                orig_sample = batch_x[sample_idx]
                recon_time, _ = ihht_time_domain_recon(recon_analytic_all, orig_sample)
            else:
                recon_time = np.zeros((patch_size, n_channels), dtype=np.float64)

            orig_np = batch_x[sample_idx].detach().cpu().numpy()
            per_t_err = np.mean((recon_time - orig_np) ** 2, axis=-1).astype(np.float32)
            errors_rows.append(per_t_err)

    memd_hht.close()

    errors = np.stack(errors_rows, axis=0)
    errors = _nan_fill(errors, strategy=nan_strategy)

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        np.save(out_path, errors)
        print(f"[IMR] cache saved to: {out_path}  shape={errors.shape}")

    return errors

def load_imr_cache(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"imr_cache_path not found: {path}")
    arr = np.load(path)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr.reshape(-1)
    raise ValueError(f"Unsupported IMR cache shape: {arr.shape}")

def _build_mtc_config_from_args(args: argparse.Namespace, mode: str) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "lr": args.lr,
        "num_epochs": args.num_epochs,
        "k": args.k,
        "patch_size": args.patch_size,
        "input_c": args.input_c,
        "output_c": args.output_c,
        "batch_size": args.batch_size,
        "temp_param": args.temp_param,
        "lambd": args.lambd,
        "pretrained_model": args.pretrained_model,
        "dataset": args.dataset,
        "mode": mode,
        "data_path": args.data_path,
        "model_save_path": args.model_save_path,
        "anormly_ratio": args.anormly_ratio,
        "device": args.device,
        "n_memory": args.n_memory,
        "num_workers": args.num_workers,
        "d_model": args.d_model,
        "temperature": args.temperature,
        "memory_initial": args.memory_initial,
        "phase_type": args.phase_type,
        'enable_transition': args.enable_transition,
        'transition_weight': args.transition_weight,
        'mtc_branch_weight': float(getattr(args, 'mtc_branch_weight', 0.0)),
        'mtc_context_size': int(getattr(args, 'mtc_context_size', 11)),
        'mtc_inter_layers': int(getattr(args, 'mtc_inter_layers', 1)),
        'mtc_temperature': float(getattr(args, 'mtc_temperature', 0.1)),
        'mtc_transition_weight': float(getattr(args, 'mtc_transition_weight', 0.001)),
        'mtc_freeze_copied_backbone': bool(getattr(args, 'mtc_freeze_copied_backbone', False)),
        'mtc_freeze_base': bool(getattr(args, 'mtc_freeze_base', False)),
    }
    return cfg

@torch.no_grad()
def _mtc_score_loader(solver: Any, loader: Any) -> np.ndarray:
    solver.model.eval()
    criterion = nn.MSELoss(reduction="none")
    gathering_loss_fn = GatheringLoss(reduce=False)
    scores: List[np.ndarray] = []
    for batch_x, _ in loader:
        model_input, X = solver.prepare_model_input(batch_x)
        out = solver.model(model_input)
        score = solver.compute_mtc_score(X, out, criterion, gathering_loss_fn)
        scores.append(score.detach().cpu().numpy())
    return np.concatenate(scores, axis=0)

@torch.no_grad()
def _mtc_score_and_labels(solver: Any, loader: Any) -> Tuple[np.ndarray, np.ndarray]:
    solver.model.eval()
    criterion = nn.MSELoss(reduction="none")
    gathering_loss_fn = GatheringLoss(reduce=False)

    scores: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    for batch_x, batch_y in loader:
        model_input, X = solver.prepare_model_input(batch_x)
        out = solver.model(model_input)
        score = solver.compute_mtc_score(X, out, criterion, gathering_loss_fn)
        scores.append(score.detach().cpu().numpy())
        labels_all.append(batch_y.detach().cpu().numpy())

    return np.concatenate(scores, axis=0), np.concatenate(labels_all, axis=0)

def _load_mtc_checkpoint(solver: Any, ckpt_path: Optional[str], prefer_stage: str = "second_train") -> str:
    if ckpt_path is not None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"mtc_checkpoint not found: {ckpt_path}")
        solver.load_model_state(ckpt_path)
        return ckpt_path

    ds = solver.dataset
    base = str(solver.model_save_path)
    cand = []
    if prefer_stage == "second_train":
        cand.append(os.path.join(base, f"{ds}_mtc_second_train.pth"))
        cand.append(os.path.join(base, f"{ds}_mtc_first_train.pth"))
    else:
        cand.append(os.path.join(base, f"{ds}_mtc_first_train.pth"))
        cand.append(os.path.join(base, f"{ds}_mtc_second_train.pth"))

    for p in cand:
        if os.path.exists(p):
            solver.load_model_state(p)
            return p

    raise FileNotFoundError(
        f"No MTC checkpoint found in {base}. Tried: {cand}. Provide --mtc_checkpoint explicitly."
    )

def compute_mtc_threshold_and_stats(
    solver: Any,
) -> Tuple[float, float, float]:
    train_scores = _mtc_score_loader(solver, solver.train_loader).reshape(-1)
    valid_scores = _mtc_score_loader(solver, solver.thre_loader).reshape(-1)
    combined = np.concatenate([train_scores, valid_scores], axis=0)
    thresh = float(np.percentile(combined, 100 - solver.anormly_ratio))
    return thresh, float(np.mean(combined)), float(np.std(combined) + 1e-12)

def dual_test(
    *,
    args: argparse.Namespace,
    use_adapt: bool,
) -> Tuple[float, float, float, float]:
    cfg = _build_mtc_config_from_args(args, mode="test_adapt" if use_adapt else "test")
    solver = Solver(cfg)
    ckpt_used = _load_mtc_checkpoint(solver, args.mtc_checkpoint, prefer_stage="second_train")
    solver.model.eval()
    print(f"[MTC] loaded checkpoint: {ckpt_used}")
    thresh, _mtc_mu, mtc_sd = compute_mtc_threshold_and_stats(solver)
    print(f"[MTC] threshold={thresh:.6g}")

    if args.imr_cache_path is None:
        raise ValueError("dual_test requires --imr_cache_path.")

    imr_flat = load_imr_cache(args.imr_cache_path)
    imr_flat = _nan_fill(imr_flat, strategy=args.imr_nan_strategy)

    imr_scaled = _zscore(imr_flat) * mtc_sd

    if not use_adapt:
        scores_mat, labels_mat = _mtc_score_and_labels(solver, solver.test_loader)
        mtc_flat = scores_mat.reshape(-1)
        labels_flat = labels_mat.reshape(-1).astype(int)

        if len(mtc_flat) != len(imr_scaled):
            raise RuntimeError(
                f"Length mismatch: mtc_scores={len(mtc_flat)} vs imr_scores={len(imr_scaled)}. "
                "Check patch_size/step and the IMR cache split."
            )
        combined = mtc_flat + args.alpha * imr_scaled
        preds = (combined > thresh).astype(int)
        preds = _point_adjust(preds, labels_flat)

        acc = float(accuracy_score(labels_flat, preds))
        prec, rec, f1, _ = precision_recall_fscore_support(labels_flat, preds, average="binary")
        print(
            f"[IM-MST] alpha={args.alpha}  Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}"
        )

        if args.dual_score_out:
            os.makedirs(os.path.dirname(args.dual_score_out) or ".", exist_ok=True)
            np.save(args.dual_score_out, combined.astype(np.float32))
            print(f"[IM-MST] saved combined scores to: {args.dual_score_out}")

        return acc, float(prec), float(rec), float(f1)

    base_model = solver.model.module if isinstance(solver.model, nn.DataParallel) else solver.model
    adapt_params: List[torch.nn.Parameter] = []
    adapt_params += list(base_model.embedding.parameters())
    adapt_params += list(base_model.encoder.parameters())
    adapt_params += list(base_model.weak_decoder.parameters())
    if hasattr(base_model, "memory"):
        adapt_params += list(base_model.memory.parameters())
    elif hasattr(base_model, "memory_items"):
        adapt_params.append(base_model.memory_items)

    adapt_lr = args.adapt_lr if args.adapt_lr is not None else (solver.lr if getattr(solver, "lr", 0) > 0 else 1e-5)
    adapt_optimizer = torch.optim.SGD(adapt_params, lr=adapt_lr)

    criterion = nn.MSELoss(reduction="none")
    gathering_loss_fn = GatheringLoss(reduce=False)

    all_scores: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    ptr = 0
    from tqdm import tqdm

    for batch_x, batch_y in tqdm(solver.test_loader, desc="IM-MST-STTF"):
        model_input, X = solver.prepare_model_input(batch_x)
        B, L, _C = X.shape
        labels_np = batch_y.detach().cpu().numpy().astype(int)

        need = B * L
        if ptr + need > len(imr_scaled):
            raise RuntimeError(
                f"IMR cache exhausted: need {ptr + need} but have {len(imr_scaled)}. "
                "Cache and test loader are misaligned."
            )
        imr_slice = imr_scaled[ptr : ptr + need].reshape(B, L)
        ptr += need

        solver.model.eval()
        with torch.no_grad():
            out = solver.model(model_input)
            output, queries, mem_items = out["out"], out["queries"], out["mem"]
            rec_loss = torch.mean(criterion(X, output), dim=-1)  # (B, L)
            mtc_score = solver.compute_mtc_score(X, out, criterion, gathering_loss_fn)
            mtc_score_np = mtc_score.detach().cpu().numpy()

        combined_np = mtc_score_np + args.alpha * imr_slice
        all_scores.append(combined_np)
        all_labels.append(labels_np)

        normal_mask = torch.from_numpy((combined_np < thresh).astype(np.float32)).to(solver.device)

        if normal_mask.sum().item() <= 0:
            continue

        solver.model.train()
        old_params = [p.data.clone() for p in adapt_params]

        for _ in range(args.adapt_iters):
            adapt_optimizer.zero_grad()
            out_t = solver.model(X, compute_mtc=False)
            output_t = out_t["out"]
            rec_loss_t = torch.mean(criterion(X, output_t), dim=-1)  # (B, L)

            if normal_mask.sum().item() == 0:
                break

            adapt_loss = (rec_loss_t * normal_mask).sum() / normal_mask.sum()
            adapt_loss.backward()
            adapt_optimizer.step()

            psi = float(args.adapt_psi)
            for p, p_old in zip(adapt_params, old_params):
                p.data = p_old * (1.0 - psi) + p.data * psi
            old_params = [p.data.clone() for p in adapt_params]

        solver.model.eval()

    score_flat = np.concatenate(all_scores, axis=0).reshape(-1)
    label_flat = np.concatenate(all_labels, axis=0).reshape(-1).astype(int)
    preds = (score_flat > thresh).astype(int)
    preds = _point_adjust(preds, label_flat)

    acc = float(accuracy_score(label_flat, preds))
    prec, rec, f1, _ = precision_recall_fscore_support(label_flat, preds, average="binary")
    print(
        f"[IM-MST] alpha={args.alpha}  adapt_lr={adapt_lr}  iters={args.adapt_iters}  psi={args.adapt_psi}  "
        f"Accuracy={acc:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}"
    )

    if args.dual_score_out:
        os.makedirs(os.path.dirname(args.dual_score_out) or ".", exist_ok=True)
        np.save(args.dual_score_out, score_flat.astype(np.float32))
        print(f"[IM-MST] saved combined scores to: {args.dual_score_out}")

    return acc, float(prec), float(rec), float(f1)

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IM-MST inference and branch utilities")

    p.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "mtc_train",
            "mtc_memory_initial",
            "imr_train",
            "imr_cache",
            "dual_test",
            "dual_test_adapt",
        ],
        help=(
            "mtc_train: train the MTC branch; "
            "mtc_memory_initial: initialize and refine MTC memory; "
            "imr_train: train the IMR prototype bank; "
            "imr_cache: cache IMR reconstruction errors; "
            "dual_test: fuse scores and evaluate; "
            "dual_test_adapt: fuse + test-time adaptation."
        ),
    )

    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--dataset", type=str, default="SMD")
    p.add_argument("--patch_size", type=int, default=100)
    p.add_argument("--step", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)

    p.add_argument("--lr", type=float, default=0)
    p.add_argument("--num_epochs", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--input_c", type=int, default=38)
    p.add_argument("--output_c", type=int, default=38)
    p.add_argument("--temp_param", type=float, default=0.05)
    p.add_argument("--lambd", type=float, default=0.01)
    p.add_argument("--pretrained_model", type=str, default=None)
    p.add_argument("--model_save_path", type=str, default="./mtc_checkpoints")
    p.add_argument("--anormly_ratio", type=float, default=0.0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n_memory", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--memory_initial", type=str, default="False")
    p.add_argument("--phase_type", type=str, default=None)

    p.add_argument(
        "--mtc_checkpoint",
        type=str,
        default=None,
        help="Optional MTC checkpoint path; otherwise use the dataset-named checkpoint in model_save_path.",
    )

    p.add_argument("--prototype_path", type=str, default=None, help="Prototype file (.pt) for the IMR branch.")
    p.add_argument("--prototype_dir", type=str, default="./prototype_lib")
    p.add_argument("--num_prototypes", type=int, default=1000)
    p.add_argument("--imr_epochs", dest="epochs", type=int, default=1)
    p.add_argument("--imr_memory_size", dest="memory_size", type=int, default=100)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--fs", type=float, default=1.0)
    p.add_argument("--max_imf", type=int, default=6)
    p.add_argument("--hht_workers", type=int, default=0)
    p.add_argument("--cpu_list", type=str, default="auto")
    p.add_argument("--pin_mode", type=str, default="round_robin")
    p.add_argument("--mp_start", type=str, default="fork")
    p.add_argument(
        "--enable_hsa",
        action="store_true",
        help=(
            "Enable training-time HSA filtering for IMR prototype learning. Disabled by default; "
            "one existing window is treated as one paper-level patch."
        ),
    )
    p.add_argument(
        "--hsa_context_size",
        type=int,
        default=11,
        help="HSA local context size including the target window (minimum: 11).",
    )
    p.add_argument("--hsa_sigma", type=float, default=3.0)
    p.add_argument("--hsa_freq_bins", type=int, default=128)

    p.add_argument(
        "--imr_cache_path",
        type=str,
        default=None,
        help="Path to an IMR error-cache .npy file.",
    )
    p.add_argument(
        "--imr_cache_split",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Dataset split used when generating an IMR cache.",
    )
    p.add_argument(
        "--imr_nan_strategy",
        type=str,
        default="median",
        choices=["median", "zero"],
        help="How to fill NaNs if MEMD fails for some windows.",
    )

    p.add_argument("--alpha", type=float, default=0.5, help="Weight of the IMR error in the fused score.")
    p.add_argument(
        "--dual_score_out",
        type=str,
        default=None,
        help="Optional path to save fused anomaly scores (flattened) as .npy.",
    )

    p.add_argument("--adapt_lr", type=float, default=None, help="Test-time adapt LR (default: solver.lr or 1e-5).")
    p.add_argument("--adapt_iters", type=int, default=3)
    p.add_argument("--adapt_psi", type=float, default=0.2)

    p.add_argument('--enable_transition', action='store_true', help='Whether to enable Transition-Constrained Memory mechanism')

    p.add_argument('--transition_weight', type=float, default=0.001, help='Weight coefficient for the transition loss (gamma)')

    p.add_argument('--mtc_branch_weight', type=float, default=0.0,
                   help='Strength of the independent patch-level MTC branch; 0 disables it completely')
    p.add_argument('--mtc_context_size', type=int, default=11,
                   help='Odd number of existing windows in the MTC patch context')
    p.add_argument('--mtc_inter_layers', type=int, default=1)
    p.add_argument('--mtc_temperature', type=float, default=0.1)
    p.add_argument('--mtc_transition_weight', type=float, default=0.001)
    p.add_argument('--mtc_freeze_copied_backbone', action='store_true')
    p.add_argument('--mtc_freeze_base', action='store_true')

    return p

def _ensure_num_workers(args: argparse.Namespace) -> None:
    if args.num_workers is None:
        try:
            n_gpus = torch.cuda.device_count()
        except Exception:
            n_gpus = 0
        args.num_workers = max(0, 4 * n_gpus)

def run_mtc_train(args: argparse.Namespace) -> None:
    mtc_main = _import_attr(["main_mtc"], "main")
    cfg_ns = argparse.Namespace(**_build_mtc_config_from_args(args, mode="train"))
    mtc_main(cfg_ns)

def run_mtc_memory_initial(args: argparse.Namespace) -> None:
    mtc_main = _import_attr(["main_mtc"], "main")
    cfg_ns = argparse.Namespace(**_build_mtc_config_from_args(args, mode="memory_initial"))
    mtc_main(cfg_ns)

def run_imr_train(args: argparse.Namespace) -> None:
    train_imr_branch = _import_attr(["main_imr"], "train_imr_branch")

    if args.prototype_path is not None:
        print("[Warning] IMR training ignores --prototype_path because it creates new prototypes.")

    imr_args = argparse.Namespace(
        mode="train",
        data_path=args.data_path,
        dataset=args.dataset,
        patch_size=args.patch_size,
        step=args.step,
        batch_size=args.batch_size,
        fs=args.fs,
        num_prototypes=getattr(args, "num_prototypes", 1000),
        memory_size=getattr(args, "memory_size", 100),
        epochs=getattr(args, "epochs", 1),
        prototype_dir=getattr(args, "prototype_dir", "./prototype_lib"),
        top_k=args.top_k,
        prototype_path=None,
        val_ratio=0.2,
        max_imf=args.max_imf,
        hht_workers=args.hht_workers,
        cpu_list=args.cpu_list,
        pin_mode=args.pin_mode,
        mp_start=args.mp_start,
        enable_hsa=bool(getattr(args, "enable_hsa", False)),
        hsa_context_size=int(getattr(args, "hsa_context_size", 11)),
        hsa_sigma=float(getattr(args, "hsa_sigma", 3.0)),
        hsa_freq_bins=int(getattr(args, "hsa_freq_bins", 128)),
    )
    train_imr_branch(imr_args)

def run_imr_cache(args: argparse.Namespace) -> None:
    if args.prototype_path is None:
        raise ValueError("IMR cache generation requires --prototype_path")
    if args.imr_cache_path is None:
        raise ValueError("IMR cache generation requires --imr_cache_path")

    compute_imr_errors(
        data_path=args.data_path,
        dataset=args.dataset,
        split=args.imr_cache_split,
        patch_size=args.patch_size,
        step=args.step,
        batch_size=args.batch_size,
        prototype_path=args.prototype_path,
        top_k=args.top_k,
        fs=args.fs,
        max_imf=args.max_imf,
        hht_workers=args.hht_workers,
        cpu_list=args.cpu_list,
        pin_mode=args.pin_mode,
        mp_start=args.mp_start,
        nan_strategy=args.imr_nan_strategy,
        out_path=args.imr_cache_path,
    )

def main() -> None:
    args = build_arg_parser().parse_args()
    _ensure_num_workers(args)

    if args.step != 100:
        print(
            f"[Warning] --step={args.step} but the MTC solver uses step=100 by default. "
            "If you changed step here, you must also modify solver_mtc.py (or get_loader_segment default) "
            "to keep the MTC and IMR windows aligned."
        )

    if args.mode == "mtc_train":
        run_mtc_train(args)
        return
    if args.mode == "mtc_memory_initial":
        run_mtc_memory_initial(args)
        return
    if args.mode == "imr_train":
        run_imr_train(args)
        return
    if args.mode == "imr_cache":
        run_imr_cache(args)
        return
    if args.mode == "dual_test":
        dual_test(args=args, use_adapt=False)
        return
    if args.mode == "dual_test_adapt":
        dual_test(args=args, use_adapt=True)
        return

    raise ValueError(f"Unknown mode: {args.mode}")

if __name__ == "__main__":
    main()
