import argparse
import os
from typing import Optional, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
import multiprocessing as mp
from data_factory.data_loader import get_loader_segment
from model.memd_hht import MemdHHT
from model.imr_prototype_bank import IMRPrototypeReconstructor
from model.iHHT import ihht_time_domain_recon
from model.hsa import HSAResult, HilbertSpectralAnalysis

class _IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        sample, label = self.dataset[index]
        return sample, label, _resolve_base_index(self.dataset, index)

def _resolve_base_index(dataset: Dataset, index: int) -> int:

    current_dataset = dataset
    current_index = int(index)
    while isinstance(current_dataset, Subset):
        current_index = int(current_dataset.indices[current_index])
        current_dataset = current_dataset.dataset
    return current_index

def _unwrap_base_dataset(dataset: Dataset) -> Dataset:
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset

def _prepare_hsa_training_mask(
    args: argparse.Namespace,
    train_loader: DataLoader,
    memd_hht: MemdHHT,
) -> Tuple[HSAResult, DataLoader]:

    hsa = HilbertSpectralAnalysis(
        fs=args.fs,
        context_size=int(getattr(args, "hsa_context_size", 11)),
        sigma_threshold=float(getattr(args, "hsa_sigma", 3.0)),
        freq_bins=int(getattr(args, "hsa_freq_bins", 128)),
    )
    base_dataset = _unwrap_base_dataset(train_loader.dataset)
    ordered_loader = DataLoader(
        dataset=base_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    entropy_chunks = []
    with tqdm(ordered_loader, desc="HSA entropy precompute") as pbar:
        for batch_idx, (batch_x, _) in enumerate(pbar):
            try:
                results = memd_hht(batch_x)
                batch_entropies = hsa.entropies_from_hht_results(results)
            except Exception as exc:
                print(f"[Warning] HSA MEMD/HHT error at ordered batch {batch_idx}: {exc}")
                batch_entropies = np.full(batch_x.shape[0], np.nan, dtype=np.float64)
            entropy_chunks.append(batch_entropies)

    if not entropy_chunks:
        raise RuntimeError("HSA无法运行：训练数据集为空。")

    entropies = np.concatenate(entropy_chunks, axis=0)
    if entropies.size != len(base_dataset):
        raise RuntimeError(
            "HSA entropy count does not match the ordered training windows: "
            f"{entropies.size} vs {len(base_dataset)}."
        )
    hsa_result = hsa.trusted_patches(entropies)

    active_base_indices = np.asarray(
        [
            _resolve_base_index(train_loader.dataset, index)
            for index in range(len(train_loader.dataset))
        ],
        dtype=np.int64,
    )
    active_mask = hsa_result.trusted_mask[active_base_indices]
    finite_count = int(np.isfinite(hsa_result.entropies).sum())
    print(
        "[HSA] enabled: "
        f"context={hsa.context_size}, sigma={hsa.sigma_threshold:g}, "
        f"freq_bins={hsa.freq_bins}, finite_HSE={finite_count}/{len(base_dataset)}, "
        f"trusted_train={int(active_mask.sum())}/{active_mask.size}, "
        f"filtered_train={int((~active_mask).sum())}."
    )

    indexed_loader = DataLoader(
        dataset=_IndexedDataset(train_loader.dataset),
        batch_size=train_loader.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=train_loader.drop_last,
    )
    return hsa_result, indexed_loader

def parse_cpu_list(s: str):
    s = s.strip()
    if s in ("", "all", "auto"):
        import os
        return list(range(os.cpu_count() or 1))

    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            out.extend(list(range(min(a, b), max(a, b) + 1)))
        else:
            out.append(int(part))
    out = sorted(set(out))
    if not out:
        out = [0]
    return out

def force_set_affinity(cpu_ids):
    import os
    try:
        os.sched_setaffinity(0, set(cpu_ids))
    except Exception as e:
        print(f"[Warning] sched_setaffinity failed: {e}")

def train_imr_branch(args: argparse.Namespace) -> None:
    train_loader, val_loader, k_loader = get_loader_segment(
        data_path=args.data_path,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        step=args.step,
        mode="train",
        dataset=args.dataset,
        val_ratio=args.val_ratio,
    )

    try:
        batch_x, _ = next(iter(train_loader))
    except StopIteration:
        raise RuntimeError("训练数据集为空，无法进行训练。")
    _, patch_size, n_channels = batch_x.shape

    input_dim = 2 * patch_size * n_channels

    memd_hht = MemdHHT(fs=args.fs, max_imf=args.max_imf, num_workers=args.hht_workers)

    enable_hsa = bool(getattr(args, "enable_hsa", False))
    hsa_result: Optional[HSAResult] = None
    if enable_hsa:
        hsa_result, train_loader = _prepare_hsa_training_mask(
            args=args,
            train_loader=train_loader,
            memd_hht=memd_hht,
        )

    parser_module = IMRPrototypeReconstructor(input_dim, args.num_prototypes, args.memory_size)

    os.makedirs(args.prototype_dir, exist_ok=True)

    for epoch in range(args.epochs):
        epoch_losses: list = []
        filtered_windows = 0
        with tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}") as pbar:
            for batch_idx, batch in enumerate(pbar):
                if enable_hsa:
                    batch_x, _, base_indices = batch
                else:
                    batch_x, _ = batch
                    base_indices = None
                try:
                    results = memd_hht(batch_x)
                except Exception as e:
                    print(f"[Warning] MEMD/HHT error at batch {batch_idx}: {e}")
                    continue

                for sample_idx, (imfs, analytic_imfs, inst_amp, inst_freq) in enumerate(results):
                    if enable_hsa:
                        base_index = int(base_indices[sample_idx])
                        if not bool(hsa_result.trusted_mask[base_index]):
                            filtered_windows += 1
                            continue
                    n_imfs = analytic_imfs.shape[0]
                    for imf_idx in range(n_imfs):
                        analytic_imf = analytic_imfs[imf_idx]
                        vec_real = analytic_imf.real.reshape(-1)
                        vec_imag = analytic_imf.imag.reshape(-1)
                        query_vec = np.concatenate([vec_real, vec_imag], axis=0)
                        query_tensor = torch.from_numpy(query_vec).float().unsqueeze(0)
                        reconstructed = parser_module(query_tensor, update=True)
                        mse = torch.mean((reconstructed - query_tensor) ** 2).item()
                        epoch_losses.append(mse)
                if epoch_losses:
                    postfix = {"avg_mse": f"{np.mean(epoch_losses)}"}
                    if enable_hsa:
                        postfix["hsa_filtered"] = filtered_windows
                    pbar.set_postfix(postfix)

        if epoch_losses:
            avg_epoch_loss = float(np.mean(epoch_losses))
        else:
            avg_epoch_loss = float('nan')
        print(f"Epoch {epoch + 1}/{args.epochs} completed. Average reconstruction MSE: {avg_epoch_loss:.6f}")
        if enable_hsa:
            print(f"[HSA] Epoch {epoch + 1}: skipped {filtered_windows} high-risk windows.")

        save_dict = {
            "prototype_memory": parser_module.prototype_library.prototype_memory.detach().cpu(),
            "input_dim": input_dim,
            "patch_size": patch_size,
            "n_channels": n_channels,
            "num_prototypes": args.num_prototypes,
            "fs": args.fs,
            "dataset": args.dataset,
            "hsa": {
                "enabled": enable_hsa,
                "context_size": int(getattr(args, "hsa_context_size", 11)),
                "sigma_threshold": float(getattr(args, "hsa_sigma", 3.0)),
                "freq_bins": int(getattr(args, "hsa_freq_bins", 128)),
            },
        }
        if hsa_result is not None:
            save_dict["hsa"]["entropies"] = torch.from_numpy(
                hsa_result.entropies.astype(np.float32)
            )
            save_dict["hsa"]["trusted_mask"] = torch.from_numpy(
                hsa_result.trusted_mask
            )
        save_path = os.path.join(args.prototype_dir, f"prototype_{args.dataset}.pt")
        torch.save(save_dict, save_path)
        print(f"Saved prototype library to {save_path}")
    memd_hht.close()

def test_imr_branch(args: argparse.Namespace) -> None:
    if args.prototype_path is None:
        raise ValueError("测试模式需要指定 --prototype_path 以加载保存的原型库。")
    loaded = torch.load(args.prototype_path, map_location="cpu")
    if not isinstance(loaded, dict) or "prototype_memory" not in loaded:
        raise ValueError(f"加载的原型文件格式不正确：{args.prototype_path}")
    prototype_memory: torch.Tensor = loaded["prototype_memory"].float()
    input_dim: int = int(loaded.get("input_dim", 2 * args.patch_size * 1))  # 缺省时后续校正
    patch_size: int = int(loaded.get("patch_size", args.patch_size))
    n_channels: int = int(loaded.get("n_channels", 1))
    num_prototypes: int = int(loaded.get("num_prototypes", args.num_prototypes))
    fs: float = float(loaded.get("fs", args.fs))

    parser_module = IMRPrototypeReconstructor(input_dim, num_prototypes, args.memory_size)
    if parser_module.prototype_library.prototype_memory.shape != prototype_memory.shape:
        parser_module.prototype_library.prototype_memory = torch.nn.Parameter(prototype_memory.clone())
    else:
        parser_module.prototype_library.prototype_memory.data.copy_(prototype_memory)

    memd_hht = MemdHHT(fs=fs, max_imf=args.max_imf, num_workers=args.hht_workers)

    test_loader, _ = get_loader_segment(
        data_path=args.data_path,
        batch_size=args.batch_size,
        patch_size=patch_size,
        step=args.step,
        mode="test",
        dataset=args.dataset,
        val_ratio=args.val_ratio,
    )

    total_errors: list = []
    with tqdm(test_loader, desc="Testing") as pbar:
        for batch_idx, (batch_x, _) in enumerate(pbar):
            try:
                results = memd_hht(batch_x)
            except Exception as e:
                print(f"[Warning] MEMD/HHT error at batch {batch_idx}: {e}")
                continue
            for sample_idx, (imfs, analytic_imfs, inst_amp, inst_freq) in enumerate(results):
                n_imfs = analytic_imfs.shape[0]
                recon_analytic_list: list = []
                for imf_idx in range(n_imfs):
                    analytic_imf = analytic_imfs[imf_idx]
                    vec_real = analytic_imf.real.reshape(-1)
                    vec_imag = analytic_imf.imag.reshape(-1)
                    query_vec = np.concatenate([vec_real, vec_imag], axis=0)
                    query_tensor = torch.from_numpy(query_vec).float().unsqueeze(0)
                    recon_analytic, _, _ = parser_module.reconstruct_analytic_signal(
                        query_tensor, top_k=args.top_k, patch_size=patch_size, n_channels=n_channels
                    )
                    recon_analytic_list.append(recon_analytic[0])
                if len(recon_analytic_list) == 0:
                    recon_time = np.zeros((patch_size, n_channels), dtype=np.float64)
                else:
                    recon_analytic_all = np.stack(recon_analytic_list, axis=0)
                    orig_sample = batch_x[sample_idx]
                    recon_time, _ = ihht_time_domain_recon(recon_analytic_all, orig_sample)
                orig_np = batch_x[sample_idx].detach().cpu().numpy()
                mse = float(np.mean((recon_time - orig_np) ** 2))
                total_errors.append(mse)
            if total_errors:
                pbar.set_postfix({"avg_mse": f"{np.mean(total_errors):.6f}"})
    if total_errors:
        avg_mse = float(np.mean(total_errors))
        print(f"Average reconstruction MSE over the test set: {avg_mse:.6f}")
    else:
        print("No valid test samples processed.\n")
    memd_hht.close()

def parse_arguments() -> argparse.Namespace:
    """构建并解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Intrinsic Mode Reconstruction branch utilities")
    parser.add_argument("--mode", type=str, choices=["train", "test"], required=True,
                        help="运行模式：train 或 test")
    parser.add_argument("--data_path", type=str, required=True, help="数据集所在路径")
    parser.add_argument("--dataset", type=str, default="PSM",
                        help="数据集名称，可选：SMD, MSL, SMAP, PSM, SWaT, WADI 等")
    parser.add_argument("--patch_size", type=int, default=100, help="滑动窗口大小")
    parser.add_argument("--step", type=int, default=100, help="窗口滑动步长")
    parser.add_argument("--batch_size", type=int, default=4, help="DataLoader 的 batch 大小")
    parser.add_argument("--fs", type=float, default=1.0, help="采样频率")
    parser.add_argument("--num_prototypes", type=int, default=100, help="原型库的原型数量")
    parser.add_argument("--memory_size", type=int, default=100, help="记忆库大小（当前未直接使用）")
    parser.add_argument("--epochs", type=int, default=1, help="训练 epoch 数")
    parser.add_argument("--prototype_dir", type=str, default="./prototype_ckpts", help="保存原型库的目录")
    parser.add_argument("--prototype_path", type=str, default=None, help="测试时加载的原型库文件路径")
    parser.add_argument("--top_k", type=int, default=5, help="测试阶段选取的最佳原型数量")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="训练集划分验证集比例")
    parser.add_argument("--max_imf", type=int, default=None,help="限制 MEMD/HHT 返回的 IMF 数量，默认 None 为不限制")
    parser.add_argument("--hht_workers", type=int, default=1,help="执行 MEMD/HHT 时在 batch 维度上的并行线程数，1 表示不开启并行")
    parser.add_argument("--cpu_list", type=str, default="0-24",
                        help="允许使用的 CPU 列表，如 '0-31' 或 '0,2,4-8'")
    parser.add_argument("--pin_mode", type=str, default="round_robin",
                        choices=["none", "all", "round_robin"],
                        help="worker 亲和性策略：none不设置；all允许所有cpu；round_robin每个worker绑定不同cpu")
    parser.add_argument("--mp_start", type=str, default="fork",
                        choices=["fork", "spawn", "forkserver"],
                        help="multiprocessing start method（Linux 推荐 fork）")
    parser.add_argument(
        "--enable_hsa",
        action="store_true",
        help=(
            "启用训练阶段HSA过滤；默认关闭。当前一个长度为patch_size的窗口就是一个patch，"
            "不会继续切分窗口内部。"
        ),
    )
    parser.add_argument(
        "--hsa_context_size",
        type=int,
        default=11,
        help="HSA局部统计包含的窗口数（含目标窗口），必须至少为11。",
    )
    parser.add_argument(
        "--hsa_sigma",
        type=float,
        default=3.0,
        help="HSA双侧sigma过滤系数，论文默认3.0。",
    )
    parser.add_argument(
        "--hsa_freq_bins",
        type=int,
        default=128,
        help="离散Hilbert谱的频率bin数量。",
    )

    return parser.parse_args()

def main() -> None:
    args = parse_arguments()

    try:
        mp.set_start_method(args.mp_start, force=True)
    except RuntimeError:
        pass

    cpu_ids = parse_cpu_list(args.cpu_list)
    force_set_affinity(cpu_ids)

    memd_hht = MemdHHT(fs=args.fs, max_imf=args.max_imf,
                    num_workers=args.hht_workers,
                    cpu_ids=cpu_ids, pin_mode=args.pin_mode,
                    mp_start=args.mp_start)

    if args.mode == "train":
        train_imr_branch(args)
    elif args.mode == "test":
        test_imr_branch(args)
    else:
        raise ValueError(f"未知的运行模式: {args.mode}")

if __name__ == "__main__":
    main()
