import os
import sys
import json
import yaml
import torch
import argparse
import numpy as np
import torch.distributed as dist

from tqdm import tqdm
from pathlib import Path
from typing import Optional
from contextlib import nullcontext
from torch.utils.data import IterableDataset
from torch.optim.lr_scheduler import _LRScheduler
from torch.nn.parallel import DistributedDataParallel as DDP

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = str(Path(__file__).parent)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
ROOT_DIR = str(Path(__file__).parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from eval_diffusion import causal_aux_loss

from model import CautiousWeightDecay
from data import get_tokenizer, create_datasets, get_dataloader
from utils import (
    save_checkpoint,
    load_checkpoint,
    set_seeds,
    count_params,
    unwrap_model,
)

CAUSAL_AUX_INTERVAL = 8
CAUSAL_AUX_WEIGHT = 0.1
POLAR_COEFFS = [
    (8.1566, -22.4833, 15.8788),
    (4.0429, -2.8089, 0.5),
    (3.8917, -2.7725, 0.5061),
    (3.2858, -2.3681, 0.4645),
    (2.3465, -1.7098, 0.4232),
]


def zeropower(grad_mat, steps=5, eps=1e-7):
    shape = grad_mat.shape
    if len(shape) < 2:
        return grad_mat
    norm_mat = grad_mat.reshape(shape[0], -1)
    transposed = norm_mat.shape[0] > norm_mat.shape[1]
    if transposed:
        norm_mat = norm_mat.T
    norm_mat = norm_mat / (norm_mat.norm() * 1.01 + eps)
    for a, b, c in POLAR_COEFFS[:steps]:
        A = norm_mat @ norm_mat.T
        norm_mat = a * norm_mat + (b * A + c * A @ A) @ norm_mat
    if transposed:
        norm_mat = norm_mat.T
    return norm_mat.reshape(shape)


def save_loss_plots(output_dir: Path, train_history, val_history):
    for name, history in [("train", train_history), ("val", val_history)]:
        if not history:
            continue
        steps, losses = zip(*history)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(steps, losses, linewidth=1)
        ax.set_title(f"{name}/loss")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}_loss.png", dpi=150)
        plt.close(fig)


class MuonCompositeOptimizer:
    # https://kellerjordan.github.io/posts/muon/
    def __init__(
        self,
        model: torch.nn.Module,
        lr: float = 0.01,
        lr_norm_bias: float = 6e-4,
        weight_decay: float = 0.05,
        betas: tuple = (0.9, 0.95),
        eps: float = 1e-8,
        compile_zeropower: bool = False,
    ):
        self.lr = lr
        self.lr_norm_bias = lr_norm_bias
        self.weight_decay = weight_decay
        self.betas = betas

        if compile_zeropower and torch.cuda.is_available():
            self._zeropower = torch.compile(zeropower, dynamic=True)
        else:
            self._zeropower = zeropower

        muon_params, adamw_params = [], []
        self.wd_muon_params, self.wd_adamw_params = [], []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and any(
                k in name
                for k in [
                    "layer",  # layers.N, entry_layer, exit_layer
                    "middle",  # shared_middle (light's looped core)
                    "recursive",
                    "diffusion_head",
                    "adapter",
                    "colbert_head",
                ]
            ):
                muon_params.append(p)
                if "token_embedding" not in name:
                    self.wd_muon_params.append(p)
            else:
                adamw_params.append(p)
                if p.ndim >= 2 and "token_embedding" not in name:
                    self.wd_adamw_params.append(p)

        self.muon_optimizer = {
            "params": muon_params,
            "lr": lr,
            "moment": [torch.zeros_like(p) for p in muon_params],
        }

        # AdamW for biases, embeddings, layer norm
        use_fused = bool(adamw_params) and all(
            p.is_cuda and p.is_floating_point() for p in adamw_params
        )
        self.adamw_optim_util = torch.optim.AdamW(
            adamw_params,
            lr=lr_norm_bias,
            betas=betas,
            eps=eps,
            weight_decay=0,
            fused=use_fused,
        )

        self.cautious_wd = CautiousWeightDecay(weight_decay=weight_decay)

        self.wd_params = self.wd_muon_params + self.wd_adamw_params
        self.param_groups = self.adamw_optim_util.param_groups + [
            {"params": muon_params, "lr": lr}
        ]
        print(
            f"[optimizer] Muon matrices: {len(muon_params)} @ lr={lr}; "
            f"AdamW tensors: {len(adamw_params)} @ lr={lr_norm_bias}"
        )

    def step(self, *args, **kwargs):
        old_params = {id(p): p.data.clone() for p in self.wd_params}

        # step muon
        muon_lr = self.muon_optimizer["lr"]
        for i, p in enumerate(self.muon_optimizer["params"]):
            if p.grad is None:
                continue

            m = self.muon_optimizer["moment"][i]
            m.lerp_(p.grad, 1.0 - self.betas[0])
            g_nesterov = p.grad.lerp(m, self.betas[0])
            update = self._zeropower(g_nesterov)

            p.data.add_(
                update,
                alpha=-muon_lr * max(1, p.shape[0] / p.shape[1]) ** 0.5,
            )

        # step adamw
        self.adamw_optim_util.step()
        adamw_lr = self.adamw_optim_util.param_groups[0]["lr"]
        for group_params, group_lr in (
            (self.wd_muon_params, muon_lr),
            (self.wd_adamw_params, adamw_lr),
        ):
            params, grads, updates = [], [], []
            for p in group_params:
                if p.grad is not None:
                    params.append(p)
                    grads.append(p.grad)
                    updates.append(old_params[id(p)] - p.data)
            if params:
                self.cautious_wd.apply(params, grads, updates, lr=group_lr)

    def zero_grad(self, set_to_none: bool = True):
        self.adamw_optim_util.zero_grad(set_to_none=set_to_none)
        for p in self.muon_optimizer["params"]:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def state_dict(self):
        return {
            "adamw": self.adamw_optim_util.state_dict(),
            "muon_moment": [m.clone() for m in self.muon_optimizer["moment"]],
            "muon_lr": self.muon_optimizer["lr"],
        }

    def load_state_dict(self, state_dict):
        self.adamw_optim_util.load_state_dict(state_dict["adamw"])
        self.muon_optimizer["moment"] = [
            m.to(device=p.device, dtype=p.dtype)
            for m, p in zip(state_dict["muon_moment"], self.muon_optimizer["params"])
        ]
        if "muon_lr" in state_dict:
            self.muon_optimizer["lr"] = state_dict["muon_lr"]
            self.param_groups[-1]["lr"] = state_dict["muon_lr"]


class SchedulerWithMinLR(_LRScheduler):
    def __init__(
        self,
        optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        min_lr_ratio: float = 0.1,
    ):
        self.optimizer = optimizer
        self.num_warmup_steps = num_warmup_steps
        self.num_training_steps = num_training_steps
        self.min_lr_ratio = min_lr_ratio

        self.adamw_optimizer = optimizer.adamw_optim_util
        self.muon_optim = optimizer.muon_optimizer

        self.base_adamw_lr = self.adamw_optimizer.param_groups[0]["lr"]
        self.base_muon_lr = self.muon_optim["lr"]

        self._step_count = 0
        self._apply_lr()

    def _get_factor(self) -> float:
        step = self._step_count
        if step < self.num_warmup_steps and self.num_warmup_steps > 0:
            return (step + 1) / self.num_warmup_steps
        if self.min_lr_ratio >= 1.0:
            return 1.0
        steps_since_warmup = step - self.num_warmup_steps
        total_decay_steps = self.num_training_steps - self.num_warmup_steps
        if total_decay_steps <= 0:
            return 1.0
        progress = min(1.0, steps_since_warmup / total_decay_steps)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine)

    def get_lr(self):
        return self.base_muon_lr * self._get_factor()

    def _apply_lr(self):
        factor = self._get_factor()
        for param_group in self.adamw_optimizer.param_groups:
            param_group["lr"] = self.base_adamw_lr * factor
        muon_lr = self.base_muon_lr * factor
        self.muon_optim["lr"] = muon_lr
        self.optimizer.param_groups[-1]["lr"] = muon_lr

    def step(self):
        self._step_count += 1
        self._apply_lr()

    def state_dict(self):
        return {"_step_count": self._step_count}

    def load_state_dict(self, state_dict):
        self._step_count = state_dict["_step_count"]
        self._apply_lr()


def is_main_rank(rank: int) -> bool:
    return rank == 0


def get_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def setup_distributed(local_rank: int):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return True
    return False


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def train(
    model,
    train_loader,
    val_loader,
    output_dir: str,
    num_steps: int = 100000,
    learning_rate: float = 2e-4,
    learning_rate_norm_bias: float = 7.5e-5,
    warmup_steps: int = 4000,
    grad_clip: float = 0.75,
    weight_decay: float = 0.05,
    eval_interval: int = 1000,
    save_interval: int = 5000,
    log_interval: int = 100,
    device: str = "cuda",
    resume_from: Optional[str] = None,
    min_lr_ratio: float = 0.1,
    rank: int = 0,
    world_size: int = 1,
    use_amp: bool = True,
    grad_accum_steps: int = 1,
    use_compile: bool = False,
    model_config: Optional[dict] = None,
):
    optimizer = MuonCompositeOptimizer(
        model=model,
        lr=learning_rate,
        lr_norm_bias=learning_rate_norm_bias,
        weight_decay=weight_decay,
        compile_zeropower=use_compile,
    )

    scheduler = SchedulerWithMinLR(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps // grad_accum_steps,
        num_training_steps=max(1, num_steps // grad_accum_steps),
        min_lr_ratio=min_lr_ratio,
    )

    start_step = 0
    if resume_from:
        start_step = load_checkpoint(
            Path(resume_from),
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=device,
        )
        if is_main_rank(rank):
            print(f"Resumed from step {start_step}")

    log_dir = Path(output_dir) / "logs"
    metrics_path = log_dir / "metrics.jsonl"
    train_history, val_history = [], []
    if is_main_rank(rank):
        log_dir.mkdir(exist_ok=True, parents=True)
        if not resume_from and metrics_path.exists():
            metrics_path.unlink()  # fresh run: don't mix curves with a previous one
        if metrics_path.exists():
            for line in metrics_path.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "train_loss" in entry:
                    train_history.append((entry["step"], entry["train_loss"]))
                elif "val_loss" in entry:
                    val_history.append((entry["step"], entry["val_loss"]))

    device_type = (
        device.type
        if isinstance(device, torch.device)
        else ("cuda" if "cuda" in str(device) else "cpu")
    )
    use_amp_training = use_amp and device_type == "cuda" and torch.cuda.is_available()
    autocast_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    use_scaler = use_amp_training and autocast_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    if is_main_rank(rank):
        if use_amp_training:
            print(
                f"\tUsing AMP with dtype: {autocast_dtype} (GradScaler: {use_scaler})"
            )
        print(f"\tGradient accumulation steps: {grad_accum_steps}")
        print(
            f"\tEffective batch size: {train_loader.batch_size * grad_accum_steps * world_size}"
        )

    model.train()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    is_ddp = isinstance(model, DDP)
    raw_model = unwrap_model(model)

    train_iter = iter(train_loader)
    epoch = 0
    loss_accum = 0.0
    aux_accum = 0.0
    aux_count = 0
    micro_step = 0
    best_val_loss = min((v for _, v in val_history), default=float("inf"))

    def _run_eval_and_maybe_save(eval_step: int, ckpt_step: int, log_fn):
        nonlocal best_val_loss
        if world_size > 1:
            dist.barrier()

        val_loss, val_perplexity = evaluate(
            model,
            val_loader,
            device,
            rank,
            world_size,
            use_amp=use_amp_training,
            autocast_dtype=autocast_dtype,
        )

        if is_main_rank(rank):
            log_fn(
                f"Step {eval_step}: val_loss={val_loss:.4f}, val_perplexity={val_perplexity:.2f}"
            )
            val_entry = {
                "step": eval_step,
                "val_loss": val_loss,
                "val_perplexity": val_perplexity,
            }
            val_history.append((eval_step, val_loss))
            with open(metrics_path, "a") as f:
                f.write(json.dumps(val_entry) + "\n")
            save_loss_plots(Path(output_dir), train_history, val_history)

        if is_main_rank(rank) and val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                ckpt_step,
                Path(output_dir) / "best.pt",
                model_config=model_config,
            )

        model.train()

    nxt_save_step = (
        ((start_step // save_interval) + 1) * save_interval if save_interval > 0 else 0
    )
    nxt_eval_step = (
        ((start_step // eval_interval) + 1) * eval_interval if eval_interval > 0 else 0
    )

    if (
        eval_interval > 0
        and val_loader is not None
        and not resume_from
        and start_step == 0
    ):
        _run_eval_and_maybe_save(0, 0, print)

    pbar = tqdm(range(start_step, num_steps), desc="Training", disable=rank != 0)
    for step in pbar:
        # Reset train_iter once exhausted and advance epoch for fresh shuffling
        try:
            batch = next(train_iter)
        except StopIteration:
            epoch += 1
            if hasattr(train_loader, "sampler") and hasattr(
                train_loader.sampler, "set_epoch"
            ):
                train_loader.sampler.set_epoch(epoch)
            if hasattr(train_loader, "dataset") and hasattr(
                train_loader.dataset, "set_epoch"
            ):
                train_loader.dataset.set_epoch(epoch)
            train_iter = iter(train_loader)
            batch = next(train_iter)

        input_ids = batch["input_ids"].to(device, non_blocking=device_type == "cuda")
        is_sync_step = (micro_step + 1) % grad_accum_steps == 0
        aux_value = None
        sync_ctx = model.no_sync() if (is_ddp and not is_sync_step) else nullcontext()
        with sync_ctx:
            with torch.amp.autocast(
                device_type=device_type, dtype=autocast_dtype, enabled=use_amp_training
            ):
                diff_loss = model(input_ids, return_loss=True)
                total_loss = diff_loss
                if micro_step % CAUSAL_AUX_INTERVAL == 0:
                    aux = causal_aux_loss(raw_model, input_ids)
                    if aux is not None:
                        aux_value = aux.item()
                        total_loss = total_loss + CAUSAL_AUX_WEIGHT * aux
                loss = total_loss / grad_accum_steps
            (scaler.scale(loss) if use_scaler else loss).backward()

        loss_accum += diff_loss.item()
        if aux_value is not None:
            aux_accum += aux_value
            aux_count += 1
        micro_step += 1

        if micro_step % grad_accum_steps == 0:
            if use_scaler:
                scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            # Optim step
            if use_scaler:
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
            else:
                optimizer.step()
                scheduler.step()
            optimizer.zero_grad()

            if is_main_rank(rank):
                train_loss = loss_accum / grad_accum_steps
                entry = {"step": step, "train_loss": train_loss}
                if aux_count:
                    entry["train_aux_loss"] = aux_accum / aux_count
                train_history.append((step, train_loss))
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(entry) + "\n")
                pbar.set_postfix(
                    loss=f"{train_loss:.4f}",
                    lr=f"{optimizer.muon_optimizer['lr']:.2e}",
                )

            loss_accum = 0.0
            aux_accum = 0.0
            aux_count = 0

            # Save & eval only on clean optimizer-step boundaries (zero pending grads)
            if save_interval > 0 and step >= nxt_save_step:
                while nxt_save_step <= step:
                    nxt_save_step += save_interval
                if is_main_rank(rank):
                    save_checkpoint(
                        model,
                        optimizer,
                        scheduler,
                        step + 1,
                        Path(output_dir) / "latest.pt",
                        model_config=model_config,
                    )

            if eval_interval > 0 and val_loader is not None and step >= nxt_eval_step:
                while nxt_eval_step <= step:
                    nxt_eval_step += eval_interval
                _run_eval_and_maybe_save(step, step + 1, pbar.write)

    if world_size > 1:
        dist.barrier()

    if is_main_rank(rank):
        save_path = Path(output_dir) / "final.pt"
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            num_steps,
            save_path,
            model_config=model_config,
        )
        with open(metrics_path, "a") as f:
            json.dump({"training_complete": True, "final_step": num_steps}, f)
            f.write("\n")
        save_loss_plots(Path(output_dir), train_history, val_history)


def evaluate(
    model,
    val_loader,
    device: str = "cuda",
    rank: int = 0,
    world_size: int = 1,
    use_amp: bool = False,
    autocast_dtype=torch.bfloat16,
):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    raw_model = unwrap_model(model)
    device_type = (
        device.type
        if isinstance(device, torch.device)
        else ("cuda" if "cuda" in str(device) else "cpu")
    )

    cpu_rng = torch.get_rng_state()
    cuda_rng = (
        torch.cuda.get_rng_state(device)
        if (device_type == "cuda" and torch.cuda.is_available())
        else None
    )
    torch.manual_seed(1234)
    if cuda_rng is not None:
        torch.cuda.manual_seed(1234)

    with torch.no_grad():
        for batch in tqdm(
            val_loader, desc="Evaluating", leave=False, disable=rank != 0
        ):
            input_ids = batch["input_ids"].to(
                device, non_blocking=device_type == "cuda"
            )
            with torch.amp.autocast(
                device_type=device_type,
                dtype=autocast_dtype,
                enabled=use_amp and device_type == "cuda",
            ):
                loss = raw_model.diffusion_loss(input_ids)
            total_loss += loss.item() * input_ids.numel()
            total_tokens += input_ids.numel()

    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    torch.set_rng_state(cpu_rng)

    if world_size > 1:
        total_loss_tensor = torch.tensor(total_loss, device=device)
        total_tokens_tensor = torch.tensor(total_tokens, device=device)
        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tokens_tensor, op=dist.ReduceOp.SUM)
        total_loss = total_loss_tensor.item()
        total_tokens = total_tokens_tensor.item()

    if total_tokens == 0:
        return float("inf"), float("inf")

    avg_loss = total_loss / total_tokens
    perplexity = float(np.exp(min(avg_loss, 100.0)))
    return avg_loss, perplexity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CRUX model")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config file",
    )

    args, _ = parser.parse_known_args()

    try:
        config_path = Path(args.config)
        if config_path.exists():
            with open(config_path) as f:
                config = yaml.safe_load(f)
            print(f"Loaded configuration from {config_path}")
        else:
            config = None
            print(f"Config file {config_path} not found, using defaults")
    except ImportError:
        config = None
        print("Warning: pyyaml not installed, using CLI defaults")

    def get_default(key, section="training", default=None):
        if config and section in config and key in config[section]:
            val = config[section][key]
            if val is not None:
                return val
        return default

    parser.add_argument(
        "--architecture",
        type=str,
        default=get_default("architecture", section="model", default="light"),
        choices=["light", "heavy", "ablation"],
        help="Which CRUX variant to train (default: light)",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=get_default(
            "path", section="data", default="data/MiniPile_DensityPico"
        ),
        help="Path to dataset",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=get_default("dataset", section="data", default="codelion/sutra-1B"),
        help="HuggingFace dataset name",
    )
    parser.add_argument(
        "--streaming",
        action=argparse.BooleanOptionalAction,
        default=get_default("streaming", section="data", default=False),
        help="Stream the dataset instead of downloading it to disk",
    )
    parser.add_argument(
        "--val-docs",
        type=int,
        default=get_default("val_docs", section="data", default=500),
        help="Documents held out for validation when streaming",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=get_default("output_dir", section="training", default="results"),
        help="Output directory for results",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=get_default("num_steps", section="training", default=100000),
        help="Number of training steps",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=get_default("batch_size", section="data", default=8),
        help="Batch size",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=get_default("seq_len", section="data", default=512),
        help="Sequence length",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=get_default("learning_rate", section="training", default=1e-3),
        help="Learning rate for weights",
    )
    parser.add_argument(
        "--learning-rate-norm-bias",
        type=float,
        default=get_default(
            "learning_rate_norm_bias", section="training", default=0.006
        ),
        help="Learning rate for norms/biases",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=get_default("warmup_steps", section="training", default=2000),
        help="Warmup steps",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=get_default("grad_clip", section="training", default=1.0),
        help="Gradient clipping norm",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=get_default("weight_decay", section="training", default=0.01),
        help="Weight decay",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=get_default("eval_interval", section="training", default=100),
        help="Evaluation interval",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=get_default("save_interval", section="training", default=1000),
        help="Checkpoint save interval",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=get_default("log_interval", section="training", default=10),
        help="Logging interval",
    )
    parser.add_argument(
        "--local-rank",
        type=int,
        default=0,
        help="Local rank for distributed training (auto-set by torchrun via LOCAL_RANK)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--recursive-depth",
        type=int,
        default=get_default("recursive_depth", section="model", default=4),
        help="Depth of recursive processing (default: 4)",
    )
    parser.add_argument(
        "--num-middle-loops",
        type=int,
        default=get_default("num_middle_loops", section="model", default=8),
        help="Outer loop count of the Light model (default: 8)",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=get_default("hidden_size", section="model", default=384),
        help="Hidden size (default: 384)",
    )
    parser.add_argument(
        "--intermediate-size",
        type=int,
        default=get_default("intermediate_size", section="model", default=768),
        help="Intermediate size (default: 768)",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=get_default("num_layers", section="model", default=10),
        help="Number of transformer layers (default: 10)",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=get_default("num_heads", section="model", default=8),
        help="Number of attention heads (default: 8)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=get_default("dropout", section="model", default=0.1),
        help="Dropout rate (default: 0.1)",
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=get_default("diffusion_steps", section="model", default=16),
        help="Number of diffusion steps (default: 16)",
    )
    parser.add_argument(
        "--snr-min",
        type=float,
        default=get_default("snr_min", section="model", default=-9.0),
        help="Minimum SNR (default: -9.0)",
    )
    parser.add_argument(
        "--snr-max",
        type=float,
        default=get_default("snr_max", section="model", default=9.0),
        help="Maximum SNR (default: 9.0)",
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=get_default("min_lr_ratio", section="training", default=0.1),
        help="Minimum learning rate ratio (default: 0.1)",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=get_default("compile", section="training", default=False),
        help="Use torch.compile for model optimization (default: False)",
    )
    parser.add_argument(
        "--use-amp",
        action=argparse.BooleanOptionalAction,
        default=get_default("use_amp", section="training", default=False),
        help="Enable automatic mixed precision training",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=get_default("grad_accum_steps", section="training", default=1),
        help="Gradient accumulation steps (default: 1)",
    )
    grad_ckpt_default = get_default(
        "gradient_checkpointing",
        section="model",
        default=get_default(
            "gradient_checkpointing", section="training", default=False
        ),
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=grad_ckpt_default,
        help="Enable gradient checkpointing to reduce memory usage",
    )
    parser.add_argument(
        "--use-mask-token",
        action=argparse.BooleanOptionalAction,
        default=get_default("use_mask_token", section="model", default=False),
        help="Use a dedicated mask token instead of random tokens during noising",
    )
    parser.add_argument(
        "--span-mask-prob",
        type=float,
        default=get_default("span_mask_prob", section="model", default=0.5),
        help="Probability of replacing token masking with a contiguous span",
    )
    parser.add_argument(
        "--qk-norm",
        action=argparse.BooleanOptionalAction,
        default=get_default("qk_norm", section="model", default=False),
        help="RMSNorm q and k before attention",
    )
    parser.add_argument(
        "--relu-squared",
        action=argparse.BooleanOptionalAction,
        default=get_default("relu_squared", section="model", default=False),
        help="Use ReLU^2 instead of GELU in the FFN",
    )
    parser.add_argument(
        "--tied-value-skip",
        action=argparse.BooleanOptionalAction,
        default=get_default("tied_value_skip", section="model", default=False),
        help="Gate token embeddings into each looped pass (Light only)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=get_default("seed", section="training", default=42),
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--shuffle-buffer-size",
        type=int,
        default=get_default("shuffle_buffer_size", section="data", default=10000),
        help="Streaming shuffle buffer size in documents (default: 10000)",
    )

    args = parser.parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    is_distributed = setup_distributed(local_rank)

    if is_distributed:
        rank = get_rank()
        world_size = get_world_size()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        if args.device.startswith("cuda") and torch.cuda.is_available():
            device = torch.device(args.device)
            if device.index is not None:
                torch.cuda.set_device(device.index)
            else:
                torch.cuda.set_device(local_rank)
        else:
            device = torch.device("cpu")

    set_seeds(args.seed + rank)
    output_dir = Path(args.output_dir)
    if is_main_rank(rank):
        output_dir.mkdir(exist_ok=True, parents=True)

    if is_main_rank(rank):
        print(f"World size: {world_size}, Rank: {rank}, Distributed: {is_distributed}")

    tokenizer = get_tokenizer()

    if args.architecture == "light":
        from model import Crux
    elif args.architecture == "heavy":
        from model_heavy import Crux
    else:
        from model_ablation import Crux

    model_config = {
        "architecture": args.architecture,
        "vocab_size": len(tokenizer),
        "max_seq_len": args.seq_len,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "dropout": args.dropout,
        "diffusion_steps": args.diffusion_steps,
        "snr_min": args.snr_min,
        "snr_max": args.snr_max,
        "use_mask_token": args.use_mask_token,
        "recursive_depth": args.recursive_depth,
        "num_middle_loops": args.num_middle_loops,
        "span_mask_prob": args.span_mask_prob,
        "qk_norm": args.qk_norm,
        "relu_squared": args.relu_squared,
        "tied_value_skip": args.tied_value_skip,
    }

    model = Crux(
        vocab_size=len(tokenizer),
        max_seq_len=args.seq_len,
        use_mask_token=args.use_mask_token,
        recursive_depth=args.recursive_depth,
        num_middle_loops=args.num_middle_loops,
        gradient_checkpointing=args.gradient_checkpointing,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        diffusion_steps=args.diffusion_steps,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        span_mask_prob=args.span_mask_prob,
        qk_norm=args.qk_norm,
        relu_squared=args.relu_squared,
        tied_value_skip=args.tied_value_skip,
    )

    if is_main_rank(rank):
        print(f"Parameters: {count_params(model):,}")

    model = model.to(device)

    if args.compile:
        if is_main_rank(rank):
            print("Compiling model with torch.compile...")
        model = torch.compile(model)

    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )

    if is_main_rank(rank):
        print("Loading datasets...")

    train_dataset, val_dataset = create_datasets(
        tokenizer=tokenizer,
        data_path=args.data_path,
        seq_len=args.seq_len,
        hf_dataset_name=args.dataset,
        streaming=args.streaming,
        val_docs=args.val_docs,
        seed=args.seed,
        shuffle_buffer_size=args.shuffle_buffer_size,
    )

    if is_main_rank(rank):
        train_len = (
            "streaming"
            if isinstance(train_dataset, IterableDataset)
            else len(train_dataset)
        )
        val_len = (
            "streaming"
            if isinstance(val_dataset, IterableDataset)
            else len(val_dataset)
        )
        print(f"Train samples: {train_len}")
        print(f"Validation samples: {val_len}")

    train_loader = get_dataloader(
        dataset=train_dataset,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        shuffle=True,
        num_replicas=world_size,
        rank=rank,
        seed=args.seed,
    )
    val_loader = get_dataloader(
        dataset=val_dataset,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        shuffle=False,
        num_replicas=world_size,
        rank=rank,
        seed=args.seed,
    )

    if is_main_rank(rank):
        print("Configuration:")
        for arg in vars(args):
            print(f"\t{arg}: {getattr(args, arg)}")

    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=str(output_dir),
        num_steps=args.num_steps,
        learning_rate=args.learning_rate,
        learning_rate_norm_bias=args.learning_rate_norm_bias,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        weight_decay=args.weight_decay,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        device=device,
        resume_from=args.resume_from,
        min_lr_ratio=args.min_lr_ratio,
        rank=rank,
        world_size=world_size,
        use_amp=args.use_amp,
        grad_accum_steps=args.grad_accum_steps,
        use_compile=args.compile,
        model_config=model_config,
    )

    cleanup_distributed()


#####
# conda create --name crux python=3.11 -y
# conda activate crux
# pip install -r requirements.txt
#####
# Single GPU (plain python):
# CUDA_VISIBLE_DEVICES=2 python src/train.py
#####
# Multi-GPU with torchrun:
# torchrun --nproc_per_node=2 train.py
#####
# Multi-GPU with torchrun (4 GPUs):
# torchrun --nproc_per_node=4 train.py
#####
# To see detailed error traces with torchrun, set:
# TORCH_DISTRIBUTED_DEBUG=DETAIL torchrun --nproc_per_node=4 train.py
#####
# tmux new -s crux
# conda activate crux
# Detach from tmux session: Ctrl-b followed by d
# Reattach to tmux session: tmux attach -t crux
# tmux list-sessions
# tmux kill-session -t crux
#####
