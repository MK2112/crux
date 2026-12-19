import sys
import json
import yaml
import torch
import argparse
import torch.nn.functional as F

from pathlib import Path

SRC_DIR = str(Path(__file__).parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from utils import set_seeds, load_crux_model
from data import get_tokenizer, create_datasets


def load_crux(checkpoint_path, config, tokenizer, device):
    return load_crux_model(
        Path(checkpoint_path),
        vocab_size=len(tokenizer),
        config=config,
        device=device,
        strict=False,
    )


def _matched_timestep(model, mask_fraction: float, batch_size: int, device):
    mask_probs = 1.0 - model.alphas_cumprod.float()
    t = torch.argmin((mask_probs - mask_fraction).abs())
    return t.expand(batch_size).to(device=device, dtype=torch.long)


def ar_next_logits(model, prefix_ids):
    device = prefix_ids.device
    max_prefix = model.positional_embedding.num_embeddings - 1
    if prefix_ids.shape[0] > max_prefix:
        prefix_ids = prefix_ids[-max_prefix:]

    if model.mask_token_id is not None:
        query_tok = torch.tensor([model.mask_token_id], dtype=torch.long, device=device)
    else:
        g = torch.Generator(device=device).manual_seed(
            (int(prefix_ids.sum().item()) * 7919 + 12345) % (2**31 - 1)
        )
        query_tok = torch.randint(
            0, model.vocab_size, (1,), generator=g, device=device, dtype=torch.long
        )

    full_ids = torch.cat([prefix_ids, query_tok], dim=0).unsqueeze(0)
    timesteps = _matched_timestep(model, 1.0 / full_ids.shape[1], 1, device)
    hidden = model.backbone(full_ids, timesteps)
    return F.linear(hidden[:, -1, :], model.token_embedding.weight[: model.vocab_size])[
        0
    ]


def ar_loglikelihood(model, ctx_ids, cont_ids, bos_token_id=0):
    if len(cont_ids) == 0:
        return 0.0, True
    device = next(model.parameters()).device
    ctx = torch.as_tensor(ctx_ids, dtype=torch.long, device=device)
    cont = torch.as_tensor(cont_ids, dtype=torch.long, device=device)
    if len(ctx) == 0:  # stand-in for BOS so the query stream has a token
        ctx = torch.tensor([bos_token_id], dtype=torch.long, device=device)
    ids = torch.cat([ctx, cont])
    total, greedy = 0.0, True
    with torch.no_grad():
        for i in range(len(ctx), len(ids)):
            logits = ar_next_logits(model, ids[:i])
            log_probs = F.log_softmax(logits.float(), dim=-1)
            total += log_probs[ids[i]].item()
            if logits.argmax().item() != ids[i].item():
                greedy = False
    return total, greedy


def causal_aux_loss(model, input_ids, prefix_len=64):
    device = input_ids.device
    B, L = input_ids.shape
    max_win = min(prefix_len, L - 1, model.positional_embedding.num_embeddings - 1)
    if max_win < 1:
        return None

    win = int(torch.randint(1, max_win + 1, (1,), device=device).item())
    targets_idx = torch.randint(win, L, (B,), device=device)
    offsets = torch.arange(win, device=device).unsqueeze(0)
    prefix_idx = (targets_idx - win).unsqueeze(1) + offsets
    prefixes = torch.gather(input_ids, 1, prefix_idx)
    targets = torch.gather(input_ids, 1, targets_idx.unsqueeze(1)).squeeze(1)

    if model.mask_token_id is not None:
        query_tok = torch.full(
            (B, 1), model.mask_token_id, dtype=torch.long, device=device
        )
    else:
        query_tok = torch.randint(
            0, model.vocab_size, (B, 1), dtype=torch.long, device=device
        )

    full_ids = torch.cat([prefixes, query_tok], dim=1)
    timesteps = _matched_timestep(model, 1.0 / (win + 1), B, device)
    hidden = model.backbone(full_ids, timesteps)
    logits = F.linear(
        hidden[:, -1, :], model.token_embedding.weight[: model.vocab_size]
    )
    return F.cross_entropy(logits.float(), targets)


def diffusion_metrics(
    model, dataset, max_blocks=100, batch_size=8, fractions=(0.25, 0.5, 0.75, 1.0)
):
    device = next(model.parameters()).device
    model.eval()
    T = model.diffusion_steps
    blocks = []
    for example in dataset:
        blocks.append(
            torch.as_tensor(example["input_ids"], dtype=torch.long, device=device)
        )
        if len(blocks) >= max_blocks:
            break
    if not blocks:
        return {}
    n = len(blocks)
    mask_token = (
        torch.tensor(model.mask_token_id, dtype=torch.long, device=device)
        if model.use_mask_token
        else None
    )
    out = {}
    for frac in fractions:
        t = min(T - 1, max(0, int(frac * (T - 1))))
        correct = masked_count = masked_n = 0
        masked_loss_sum = all_loss_sum = 0.0
        for start in range(0, n, batch_size):
            batch = torch.stack(blocks[start : start + batch_size])
            timesteps = torch.full(
                (batch.shape[0],), t, device=device, dtype=torch.long
            )
            mask_prob = (
                (1.0 - model.alphas_cumprod[timesteps].float())
                .clamp(0.0, 1.0)
                .view(-1, 1)
            )
            mask = torch.bernoulli(mask_prob.expand_as(batch)).bool()
            if model.use_mask_token:
                noisy = torch.where(mask, mask_token, batch)
            else:
                random = torch.randint(0, model.vocab_size, batch.shape, device=device)
                noisy = torch.where(mask, random, batch)
            with torch.no_grad():
                hidden = model.backbone(noisy, timesteps)
                logits = F.linear(
                    hidden, model.token_embedding.weight[: model.vocab_size]
                )
            losses = F.cross_entropy(
                logits.float().reshape(-1, model.vocab_size),
                batch.reshape(-1),
                reduction="none",
            ).view_as(batch)
            all_loss_sum += losses.sum().item()
            masked_n += batch.numel()
            if mask.any():
                pred = logits.argmax(-1)
                correct += int((pred[mask] == batch[mask]).sum())
                masked_loss_sum += losses[mask].sum().item()
                masked_count += int(mask.sum())
        out[f"t{t:02d}"] = {
            "mask_fraction": round(masked_count / masked_n, 4),
            "masked_top1_acc": round(correct / max(masked_count, 1), 4),
            "masked_loss": round(masked_loss_sum / max(masked_count, 1), 4),
            "all_token_loss": round(all_loss_sum / masked_n, 4),
        }
    return out


def cloze_probe(model, dataset, max_blocks=100, batch_size=8, span_lengths=(4, 8, 16)):
    device = next(model.parameters()).device
    model.eval()
    blocks = []
    for example in dataset:
        blocks.append(
            torch.as_tensor(example["input_ids"], dtype=torch.long, device=device)
        )
        if len(blocks) >= max_blocks:
            break
    if not blocks:
        return {}
    n = len(blocks)
    mask_probs = 1.0 - model.alphas_cumprod.float()
    out = {}
    for span_len in span_lengths:
        correct = total = 0
        ce_sum = 0.0
        timesteps_used = []
        for start in range(0, n, batch_size):
            chunk = torch.stack(blocks[start : start + batch_size])
            B, L = chunk.shape
            if L < 2:
                continue
            cur_span = min(span_len, L - 1)
            t = int(torch.argmin((mask_probs - cur_span / L).abs()).item())
            timesteps = torch.full((B,), t, device=device, dtype=torch.long)
            starts = torch.randint(0, L - cur_span + 1, (B,), device=device)
            positions = starts[:, None] + torch.arange(cur_span, device=device)[None, :]
            noisy = chunk.clone()
            if model.use_mask_token:
                noisy.scatter_(
                    1, positions, torch.full_like(positions, model.mask_token_id)
                )
            else:
                random_tokens = torch.randint(
                    0, model.vocab_size, (B, cur_span), device=device
                )
                noisy.scatter_(1, positions, random_tokens)
            with torch.no_grad():
                hidden = model.backbone(noisy, timesteps)
                logits = F.linear(
                    hidden, model.token_embedding.weight[: model.vocab_size]
                )
            index = positions.unsqueeze(-1).expand(-1, -1, logits.size(-1))
            span_logits = torch.gather(logits, 1, index)
            targets = torch.gather(chunk, 1, positions)
            ce_sum += F.cross_entropy(
                span_logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            ).item()
            correct += int((span_logits.argmax(-1) == targets).sum())
            total += B * cur_span
            timesteps_used.append(t)
        out[f"span{span_len:02d}"] = {
            "timestep": round(sum(timesteps_used) / len(timesteps_used), 1),
            "target_mask_fraction": round(
                min(span_len, blocks[0].shape[0] - 1) / blocks[0].shape[0], 4
            ),
            "top1_acc": round(correct / max(total, 1), 4),
            "cross_entropy": round(ce_sum / max(total, 1), 4),
        }
    return out


def make_cloze_table(metrics):
    lines = [
        "| Span | Timestep | Target mask | Top-1 acc | CE |",
        "|-----:|---------:|------------:|----------:|---:|",
    ]
    for name, v in metrics.items():
        lines.append(
            f"| {name} | {v['timestep']:.1f} | {v['target_mask_fraction']:.3f} "
            f"| {v['top1_acc']:.4f} | {v['cross_entropy']:.4f} |"
        )
    return "\n".join(lines)


def make_diffusion_table(metrics):
    lines = [
        "| Timestep | Mask frac | Masked top-1 | Masked loss | All-token loss |",
        "|---------:|----------:|-------------:|------------:|---------------:|",
    ]
    for t, v in metrics.items():
        lines.append(
            f"| {t} | {v['mask_fraction']:.3f} | {v['masked_top1_acc']:.4f} "
            f"| {v['masked_loss']:.4f} | {v['all_token_loss']:.4f} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Diffusion-native CRUX evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-blocks", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seeds(args.seed)
    config = yaml.safe_load(Path(args.config).read_text())
    tokenizer = get_tokenizer()
    model, model_type, _ = load_crux_model(
        Path(args.checkpoint),
        vocab_size=len(tokenizer),
        config=config,
        device=args.device,
        strict=False,
    )

    print(f"Loaded {model_type} checkpoint from {args.checkpoint}")

    _, d = config.get("model", {}), config.get("data", {})
    _, val_dataset = create_datasets(
        tokenizer=tokenizer,
        data_path=d.get("path", "data/MiniPile_DensityTiny"),
        seq_len=d.get("seq_len", 512),
        hf_dataset_name=d.get(
            "dataset", "Marcus2112/minipile_density-proportioned_tiny"
        ),
        streaming=d.get("streaming", False),
        val_docs=d.get("val_docs", 500),
    )
    metrics = diffusion_metrics(
        model, val_dataset, max_blocks=args.max_blocks, batch_size=args.batch_size
    )
    table = make_diffusion_table(metrics)
    print("\n" + table)

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "diffusion_results.json").write_text(json.dumps(metrics, indent=2))
        (out / "diffusion_results_table.txt").write_text(table + "\n")
        print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
