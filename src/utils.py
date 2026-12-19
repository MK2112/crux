import os
import re
import sys
import torch
import random
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from typing import Optional


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return (
            x.float()
            * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
            * self.weight.float()
        ).to(x.dtype)


class ReLUSquared(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


def apply_rope_stream(
    x: torch.Tensor, num_sinks: int = 4, base: float = 10000.0
) -> torch.Tensor:
    seq_len = x.shape[2] - num_sinks
    if seq_len <= 0:
        return x
    head_dim = x.shape[-1]
    half = head_dim // 2
    if half == 0:
        return x
    device = x.device

    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]

    tokens = x[:, :, num_sinks:, :].float()
    t1, t2 = tokens[..., :half], tokens[..., half : half * 2]
    rot = torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
    if head_dim % 2 == 1:
        rot = torch.cat([rot, tokens[..., -1:]], dim=-1)
    rot = rot.to(x.dtype)
    if num_sinks > 0:
        return torch.cat([x[:, :, :num_sinks, :], rot], dim=2)
    return rot


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_mem_usage() -> dict:
    if torch.cuda.is_available():
        to_mib = 1 / (1024**2)
        return {
            "allocated": torch.cuda.memory_allocated() * to_mib,
            "reserved": torch.cuda.memory_reserved() * to_mib,
        }
    return {"allocated": 0, "reserved": 0}


def diffusion_noising(
    clean_ids,
    alphas_cumprod,
    timesteps,
    mask_token_id=None,
    vocab_size=None,
    span_prob=0.5,
    max_span=16,
    return_timesteps: bool = False,
):
    B, L = clean_ids.shape
    device = clean_ids.device
    mask_prob = (1.0 - alphas_cumprod[timesteps].float()).clamp(0.0, 1.0).view(B, 1)
    bern_mask = torch.bernoulli(mask_prob.expand(B, L)).bool()
    effective_timesteps = timesteps

    if span_prob > 0 and L > 1:
        max_span_eff = min(max_span, L - 1)
        use_span = torch.rand((B,), device=device) < span_prob
        span_lens = torch.randint(1, max_span_eff + 1, (B,), device=device)
        starts = torch.minimum(
            (torch.rand((B,), device=device) * (L - span_lens + 1).float()).long(),
            L - span_lens,
        )
        positions = torch.arange(L, device=device).unsqueeze(0)
        span_mask = (positions >= starts.unsqueeze(1)) & (
            positions < (starts + span_lens).unsqueeze(1)
        )
        mask = torch.where(use_span.unsqueeze(1), span_mask, bern_mask)

        mask_probs_all = 1.0 - alphas_cumprod.float()
        span_frac = span_lens.float().unsqueeze(1) / L
        span_t = (mask_probs_all.unsqueeze(0) - span_frac).abs().argmin(dim=-1)
        effective_timesteps = torch.where(use_span, span_t, timesteps)
    else:
        mask = bern_mask

    if L > 0:
        empty = ~mask.any(dim=1, keepdim=True)
        rand_pos = torch.randint(0, L, (B, 1), device=device)
        force_mask = torch.zeros_like(mask).scatter_(1, rand_pos, True)
        mask = mask | (force_mask & empty)

    if mask_token_id is not None:
        noisy_ids = torch.where(mask, mask_token_id, clean_ids)
    else:
        random_tokens = torch.randint(0, vocab_size, (B, L), device=device)
        noisy_ids = torch.where(mask, random_tokens, clean_ids)

    if return_timesteps:
        return noisy_ids, mask, effective_timesteps
    return noisy_ids, mask


def set_seeds(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    while hasattr(model, "module") or hasattr(model, "_orig_mod"):
        if hasattr(model, "module"):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
    return model


def clean_state_dict(state_dict: dict) -> dict:
    cleaned = {}
    for k, v in state_dict.items():
        while k.startswith("_orig_mod.") or k.startswith("module."):
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod.") :]
            elif k.startswith("module."):
                k = k[len("module.") :]
        cleaned[k] = v
    return cleaned


def detect_architecture(state_dict: dict) -> str:
    keys = clean_state_dict(state_dict).keys()
    if any("shared_middle." in k or "entry_layer." in k for k in keys):
        return "light"
    if any("recursive_norm." in k or "recursive." in k for k in keys):
        return "heavy"
    return "ablation"


def infer_model_kwargs(
    state_dict: dict,
    vocab_size: int,
    config: Optional[dict] = None,
    checkpoint_meta: Optional[dict] = None,
    overrides: Optional[dict] = None,
) -> tuple[str, dict]:
    state = clean_state_dict(state_dict)
    arch = detect_architecture(state)
    model_cfg = (config or {}).get("model", {})
    saved_cfg = checkpoint_meta or {}
    overrides = overrides or {}

    def pick(key, default):
        for source in (overrides, saved_cfg, model_cfg):
            if key in source and source[key] is not None:
                return source[key]
        return default

    emb = state["token_embedding.weight"]
    vocab_rows, hidden_size = emb.shape
    if vocab_rows < vocab_size:
        raise ValueError(
            f"Checkpoint embedding ({vocab_rows} rows) is smaller than the "
            f"tokenizer vocabulary ({vocab_size} tokens): it was trained with "
            "a different tokenizer."
        )
    use_mask_token = vocab_rows > vocab_size
    max_seq_len = state["positional_embedding.weight"].shape[0]
    diffusion_steps = state["alphas_cumprod"].shape[0]

    layer_indices = [
        int(m.group(1)) for k in state if (m := re.search(r"layers\.(\d+)\.", k))
    ]
    ffn_key = "entry_layer.ffn.0.weight" if arch == "light" else "layers.0.ffn.0.weight"
    intermediate_size = (
        state[ffn_key].shape[0] if ffn_key in state else pick("intermediate_size", 768)
    )
    num_layers = (
        pick("num_layers", 10)
        if arch == "light" or not layer_indices
        else max(layer_indices) + 1
    )

    qk_norm_key = next((k for k in state if k.endswith(".q_norm.weight")), None)
    qk_norm = qk_norm_key is not None
    if qk_norm_key is not None:
        head_dim = state[qk_norm_key].shape[0]
        num_heads = hidden_size // head_dim
    else:
        num_heads = pick("num_heads", 8)

    num_middle_loops = (
        state["loop_embedding.weight"].shape[0]
        if "loop_embedding.weight" in state
        else pick("num_middle_loops", 12)
    )
    recursive_depth = 0 if arch == "ablation" else pick("recursive_depth", 6)
    tied_value_skip = (
        False
        if arch != "light"
        else pick("tied_value_skip", "value_skip_gate" in state)
    )

    kwargs = {
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "dropout": pick("dropout", 0.0),
        "diffusion_steps": diffusion_steps,
        "snr_min": pick("snr_min", -8.0),
        "snr_max": pick("snr_max", 8.0),
        "use_mask_token": use_mask_token,
        "recursive_depth": recursive_depth,
        "num_middle_loops": num_middle_loops,
        "span_mask_prob": pick("span_mask_prob", 0.5),
        "qk_norm": qk_norm,
        "relu_squared": pick("relu_squared", True),
        "tied_value_skip": tied_value_skip,
    }
    return arch, kwargs


def load_crux_model(
    checkpoint_path: Path,
    vocab_size: int,
    config: Optional[dict] = None,
    device: str = "cpu",
    overrides: Optional[dict] = None,
    strict: bool = False,
):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    raw_state = checkpoint.get("model_state_dict", checkpoint)
    cleaned = clean_state_dict(raw_state)
    checkpoint_meta = (
        checkpoint.get("model_config") if isinstance(checkpoint, dict) else None
    )

    arch, model_kwargs = infer_model_kwargs(
        cleaned,
        vocab_size=vocab_size,
        config=config,
        checkpoint_meta=checkpoint_meta,
        overrides={**(overrides or {}), "dropout": 0.0},
    )

    src_dir = str(Path(__file__).parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    module_map = {
        "light": ("Light", "model"),
        "heavy": ("Heavy", "model_heavy"),
        "ablation": ("Ablation", "model_ablation"),
    }
    model_type, module_name = module_map[arch]
    __import__(module_name)
    model_cls = getattr(sys.modules[module_name], "Crux")
    model = model_cls(**model_kwargs)

    model_keys = set(model.state_dict().keys())
    stale = [k for k in cleaned if k not in model_keys]
    filtered = {k: v for k, v in cleaned.items() if k in model_keys}
    result = model.load_state_dict(filtered, strict=strict)
    if stale or result.missing_keys:
        print(
            f"  [checkpoint] ignored {len(stale)} stale key(s), "
            f"missing {len(result.missing_keys)} key(s)"
        )
    model = model.to(device)
    model.eval()
    return model, model_type, checkpoint


def diffusion_sample(
    model: torch.nn.Module,
    context_ids: torch.Tensor,
    num_tokens: int,
    diffusion_steps: Optional[int] = None,
    seed: Optional[int] = None,
    step_callback=None,
    temperature: float = 1.0,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if repetition_penalty <= 0.0:
        raise ValueError(f"repetition_penalty must be > 0.0, got {repetition_penalty}")
    device = context_ids.device
    B, context_len = context_ids.shape
    max_seq_len = model.positional_embedding.num_embeddings
    num_gen = min(num_tokens, max(0, max_seq_len - context_len))
    if num_gen <= 0:
        return context_ids[:, :max_seq_len]

    T = diffusion_steps if diffusion_steps is not None else model.diffusion_steps
    T = min(T, model.alphas_cumprod.shape[0])
    mask_id = getattr(model, "mask_token_id", None)

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    if mask_id is not None:
        init = torch.full((B, num_gen), mask_id, device=device, dtype=torch.long)
    else:
        init = torch.randint(
            0, model.vocab_size, (B, num_gen), generator=generator, device=device
        )

    current_ids = torch.cat([context_ids, init], dim=1)
    is_masked = torch.ones((B, num_gen), dtype=torch.bool, device=device)

    with torch.no_grad():
        for t in reversed(range(T)):
            if mask_id is not None and not is_masked.any():
                if step_callback is not None:
                    step_callback(t, T, current_ids, current_ids[:, context_len:])
                    continue
                break

            timesteps = torch.full((B,), t, device=device, dtype=torch.long)
            logits = model(current_ids, timesteps)
            gen_logits_f = logits[:, context_len:].float()

            if repetition_penalty != 1.0:
                vocab_n = gen_logits_f.size(-1)
                for b in range(B):
                    seen = current_ids[b]
                    if mask_id is not None:
                        seen = seen[seen != mask_id]
                    seen = seen[(seen >= 0) & (seen < vocab_n)]
                    if seen.numel() > 0:
                        uniq = torch.unique(seen)
                        scores = gen_logits_f[b, :, uniq]
                        gen_logits_f[b, :, uniq] = torch.where(
                            scores < 0,
                            scores * repetition_penalty,
                            scores / repetition_penalty,
                        )

            if temperature > 0.0 and temperature != 1.0:
                gen_logits_f = gen_logits_f / temperature

            probs = torch.softmax(gen_logits_f, dim=-1)

            if mask_id is not None:
                if t == 0:
                    pred = torch.argmax(probs, dim=-1)
                    gen_tokens = torch.where(
                        is_masked, pred, current_ids[:, context_len:]
                    )
                    is_masked = torch.zeros_like(is_masked)
                else:
                    if temperature == 0.0:
                        sampled = torch.argmax(probs, dim=-1)
                    else:
                        sampled = torch.multinomial(
                            probs.reshape(-1, probs.size(-1)),
                            num_samples=1,
                            generator=generator,
                        ).reshape(B, num_gen)
                    conf = torch.gather(probs, -1, sampled.unsqueeze(-1)).squeeze(-1)
                    conf = torch.where(
                        is_masked, conf, torch.full_like(conf, float("inf"))
                    )
                    target_masked = int(
                        round((1.0 - model.alphas_cumprod[t - 1].item()) * num_gen)
                    )
                    target_masked = min(num_gen, max(0, target_masked))
                    num_unmask = num_gen - target_masked

                    if num_unmask <= 0:
                        gen_tokens = current_ids[:, context_len:]
                    elif num_unmask >= num_gen:
                        gen_tokens = torch.where(
                            is_masked, sampled, current_ids[:, context_len:]
                        )
                        is_masked = torch.zeros_like(is_masked)
                    else:
                        topk_idx = torch.topk(conf, k=num_unmask, dim=-1).indices
                        unmask_now = torch.zeros_like(is_masked)
                        unmask_now.scatter_(1, topk_idx, True)
                        newly_unmasked = unmask_now & is_masked
                        gen_tokens = torch.where(
                            newly_unmasked, sampled, current_ids[:, context_len:]
                        )
                        is_masked = ~unmask_now
            else:
                if t == 0:
                    gen_tokens = torch.argmax(probs, dim=-1)
                else:
                    if temperature == 0.0:
                        sampled = torch.argmax(probs, dim=-1)
                    else:
                        sampled = torch.multinomial(
                            probs.reshape(-1, probs.size(-1)),
                            num_samples=1,
                            generator=generator,
                        ).reshape(B, num_gen)
                    keep_prob = model.alphas_cumprod[t - 1].item()
                    keep = (
                        torch.rand((B, num_gen), generator=generator, device=device)
                        < keep_prob
                    )
                    noise = torch.randint(
                        0,
                        model.vocab_size,
                        (B, num_gen),
                        generator=generator,
                        device=device,
                    )
                    gen_tokens = torch.where(keep, sampled, noise)

            current_ids = torch.cat([current_ids[:, :context_len], gen_tokens], dim=1)
            if step_callback is not None:
                step_callback(t, T, current_ids, gen_tokens)
            elif mask_id is not None and not is_masked.any():
                break

    return current_ids


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    step: int,
    path: Path,
    model_config: Optional[dict] = None,
):
    raw_model = unwrap_model(model)
    checkpoint = {
        "step": step,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
    }
    if model_config is not None:
        checkpoint["model_config"] = model_config
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    map_location=None,
) -> int:
    raw_model = unwrap_model(model)
    if map_location is None:
        try:
            map_location = next(raw_model.parameters()).device
        except StopIteration:
            map_location = "cpu"
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = clean_state_dict(checkpoint["model_state_dict"])
    raw_model.load_state_dict(state_dict)
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if (
        scheduler
        and "scheduler_state_dict" in checkpoint
        and checkpoint["scheduler_state_dict"] is not None
    ):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint["step"]
