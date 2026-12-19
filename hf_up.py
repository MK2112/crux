import sys
import json
import yaml
import torch
import argparse

from pathlib import Path

SRC_DIR = str(Path(__file__).parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data import get_tokenizer
from huggingface_hub import HfApi
from utils import clean_state_dict, detect_architecture, infer_model_kwargs


def infer_config(state, arch, tokenizer, config, checkpoint_meta=None):
    try:
        inferred_arch, kwargs = infer_model_kwargs(
            state,
            vocab_size=len(tokenizer),
            config=config,
            checkpoint_meta=checkpoint_meta,
            overrides={"dropout": config.get("model", {}).get("dropout", 0.1)},
        )
    except ValueError as e:
        raise SystemExit(str(e))
    return {
        "architecture": arch or inferred_arch,
        **kwargs,
        "_note": "Values absent from the checkpoint are read from config.yaml.",
    }


def make_model_card(repo_id, filename, cfg, step, num_params):
    return f"""---
library_name: pytorch
tags:
- text-generation
- diffusion
---

# CRUX ({cfg["architecture"]})

Nested recursive discrete-diffusion language model, trained with the Qwen3-8B tokenizer.

| Setting | Value |
| --- | --- |
| Architecture | `{cfg["architecture"]}` |
| Parameters | {num_params / 1e6:.1f}M |
| Context length | {cfg["max_seq_len"]} |
| Diffusion steps | {cfg["diffusion_steps"]} |
| Mask token | {cfg["use_mask_token"]} |
| Train step | {step} |

## Load

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("{repo_id}", "{filename}")
```

Then generate with the CRUX repo's script:

```bash
python generate.py "My name is" --checkpoint "$path" --num-tokens 5
```
"""


def main():
    parser = argparse.ArgumentParser(
        description="Upload a CRUX checkpoint to the HF Hub"
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint")
    parser.add_argument(
        "--repo-id", required=True, help="Target repo, e.g. <user>/crux-light"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Config for values not stored in the checkpoint",
    )
    parser.add_argument(
        "--filename",
        default=None,
        help="Filename for the checkpoint in the repo (default: original name)",
    )
    parser.add_argument(
        "--private", action="store_true", help="Create the repo as private"
    )
    parser.add_argument(
        "--token", default=None, help="HF token (defaults to HF_TOKEN or cached login)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect the inferred config without uploading",
    )

    args = parser.parse_args()

    checkpt_path = Path(args.checkpoint)
    if not checkpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {checkpt_path}")

    config_path = Path(args.config)
    config = (
        (yaml.safe_load(config_path.read_text()) or {}) if config_path.exists() else {}
    )

    tokenizer = get_tokenizer()
    checkpt = torch.load(checkpt_path, map_location="cpu", weights_only=False)
    raw_state = checkpt.get("model_state_dict", checkpt)
    state = clean_state_dict(raw_state)

    checkpt_meta = checkpt.get("model_config") if isinstance(checkpt, dict) else None

    arch = detect_architecture(state)
    cfg = infer_config(state, arch, tokenizer, config, checkpoint_meta=checkpt_meta)
    step = checkpt.get("step", "unknown") if isinstance(checkpt, dict) else "unknown"
    num_params = sum(v.numel() for k, v in state.items() if k != "alphas_cumprod")

    filename = args.filename or checkpt_path.name
    cfg_json = json.dumps(cfg, indent=2) + "\n"
    card = make_model_card(args.repo_id, filename, cfg, step, num_params)

    print(f"Architecture: {arch} ({num_params / 1e6:.1f}M params, step {step})")
    print(cfg_json)
    print(f"Files: {filename}, config.json, README.md -> {args.repo_id}")

    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return

    api = HfApi(token=args.token)
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)

    for content, name in [
        (str(checkpt_path), filename),
        (cfg_json.encode("utf-8"), "config.json"),
        (card.encode("utf-8"), "README.md"),
    ]:
        api.upload_file(
            path_or_fileobj=content,
            path_in_repo=name,
            repo_id=args.repo_id,
            commit_message=f"Upload CRUX {arch} checkpoint",
        )
    print(f"Done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
