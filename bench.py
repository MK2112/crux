import sys
import json
import yaml
import torch
import argparse

from tqdm import tqdm
from pathlib import Path

SRC_DIR = str(Path(__file__).parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from lm_eval.api.model import LM
from lm_eval import utils, simple_evaluate
from utils import set_seeds, load_crux_model, diffusion_sample
from eval_diffusion import (
    _matched_timestep,
    ar_loglikelihood,
    diffusion_metrics,
    make_diffusion_table,
    cloze_probe,
    make_cloze_table,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
decor_width = 70


def json_default(o):
    handler = getattr(utils, "handle_non_serializable", None)
    return handler(o) if handler else str(o)


class CruxHFLM(LM):
    def __init__(self, model, tokenizer, diffusion_steps=32, scoring="diffusion"):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self._device = device
        self.scoring = scoring
        self.batch_size = 1
        self.dtype = torch.float32

        if torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                self.dtype = torch.bfloat16
            else:
                self.dtype = torch.float16

        self.model.to(self.dtype)
        self._rank = 0
        self._world_size = 1
        self.diffusion_steps = diffusion_steps

    @property
    def device(self):
        return self._device

    @property
    def vocab_size(self):
        return self.model.vocab_size

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self.model.positional_embedding.num_embeddings

    def _masked_ll(self, ctx_enc, cont_enc):
        if len(cont_enc) == 0:
            return 0.0, True

        cont_enc = cont_enc[: self.max_length - 1]
        full_enc = ctx_enc + cont_enc

        if len(full_enc) > self.max_length:
            full_enc = full_enc[-self.max_length :]
            ctx_enc = full_enc[: -len(cont_enc)]

        start = len(ctx_enc)
        ids = torch.tensor([full_enc], device=self.device)
        noisy = ids.clone()
        mask_id = getattr(self.model, "mask_token_id", None)

        if mask_id is not None:
            noisy[0, start:] = mask_id
        else:
            g = torch.Generator(device=self.device).manual_seed(
                (sum(ctx_enc) * 7919 + 12345) % (2**31 - 1)
            )
            noisy[0, start:] = torch.randint(
                0,
                self.model.vocab_size,
                (len(cont_enc),),
                generator=g,
                device=self.device,
            )

        timesteps = _matched_timestep(
            self.model, len(cont_enc) / len(full_enc), 1, self.device
        )

        with torch.no_grad():
            hidden = self.model.backbone(noisy, timesteps)
            span = hidden[:, start : start + len(cont_enc), :].reshape(
                -1, hidden.size(-1)
            )
            logits = torch.nn.functional.linear(
                span, self.model.token_embedding.weight[: self.model.vocab_size]
            )
            log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)
            targets = ids[:, start : start + len(cont_enc)].reshape(-1, 1)
            selected = torch.gather(log_probs, 1, targets).squeeze(1)
            greedy = bool((logits.argmax(-1) == targets.squeeze(1)).all())
        return selected.sum().item(), greedy

    def loglikelihood(self, requests):
        res = []
        self.model.eval()
        for instance in tqdm(requests, desc="Loglikelihood", leave=False):
            context, continuation = instance.args
            ctx_enc = self.tokenizer.encode(context, add_special_tokens=False)
            cont_enc = self.tokenizer.encode(continuation, add_special_tokens=False)
            if self.scoring == "autoregressive":
                score, greedy = ar_loglikelihood(
                    self.model,
                    ctx_enc,
                    cont_enc,
                    bos_token_id=self.tokenizer.eos_token_id or 0,
                )
            else:
                score, greedy = self._masked_ll(ctx_enc, cont_enc)
            res.append((score, greedy))
        return res

    def loglikelihood_rolling(self, requests):
        self.model.eval()
        res, stride = [], max(1, self.max_length // 2)

        for instance in tqdm(requests, desc="Rolling Loglikelihood", leave=False):
            (string,) = instance.args
            enc = self.tokenizer.encode(string, add_special_tokens=False)
            if len(enc) < 2:
                res.append(0.0)
                continue
            total, pos = 0.0, 1
            while pos < len(enc):
                end = min(len(enc), pos + stride)
                context_start = max(0, end - self.max_length)
                context = enc[context_start:pos]
                continuation = enc[pos:end]
                if not context:
                    context = [self.tokenizer.eos_token_id or 0]
                if self.scoring == "autoregressive":
                    score, _ = ar_loglikelihood(
                        self.model,
                        context,
                        continuation,
                        bos_token_id=self.tokenizer.eos_token_id or 0,
                    )
                else:
                    score, _ = self._masked_ll(context, continuation)
                total += score
                pos = end
            res.append(total)
        return res

    def generate_until(self, requests):
        res = []
        self.model.eval()

        for instance in tqdm(requests, desc="Generate Until", leave=False):
            context, gen_kwargs = instance.args
            gen_kwargs = gen_kwargs or {}
            max_gen_tokens = gen_kwargs.get("max_gen_toks", 100)
            until = gen_kwargs.get("until", [self.tokenizer.eos_token])
            if isinstance(until, str):
                until = [until]
            until = [u for u in (until or []) if u]

            prompt_max_len = max(1, self.max_length - max_gen_tokens)
            tokens = self.tokenizer(
                context,
                return_tensors="pt",
                truncation=True,
                max_length=prompt_max_len,
            )
            context_ids = tokens.input_ids.to(self.device)
            context_len = context_ids.shape[1]

            generated = self._generate(
                context_ids,
                max_tokens=min(max_gen_tokens, self.max_length - context_len),
            )

            txt = self.tokenizer.decode(
                generated[0, context_len:], skip_special_tokens=True
            )
            for stop in until:
                if stop in txt:
                    txt = txt[: txt.index(stop)]

            res.append(txt)

        return res

    def _generate(self, context_ids, max_tokens=100):
        self.model.eval()
        return diffusion_sample(
            self.model,
            context_ids,
            num_tokens=max_tokens,
            diffusion_steps=self.diffusion_steps,
            seed=42,
        )

    def _denoise_step(self, noisy_ids, timestep):
        self.model.eval()
        with torch.no_grad():
            noisy_ids = noisy_ids.to(self.device)
            B = noisy_ids.shape[0]
            timesteps = torch.full((B,), timestep, device=self.device, dtype=torch.long)
            logits = self.model(noisy_ids, timesteps)
        return logits


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark CRUX model using lm-eval")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/bench",
        help="Directory for output results",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="arc_easy,hellaswag,winogrande,lambada_openai",
        help="Comma-separated list of evaluation tasks",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of examples per task (for testing)",
    )
    parser.add_argument(
        "--diffusion-blocks",
        type=int,
        default=100,
        help="Number of validation blocks for diffusion-native metrics",
    )
    parser.add_argument(
        "--diffusion-batch-size",
        type=int,
        default=8,
        help="Batch size for diffusion-native metrics",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=None,
        help="Override number of diffusion steps for generation (defaults to checkpoint)",
    )

    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--intermediate-size", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--recursive-depth", type=int, default=None)
    parser.add_argument("--num-middle-loops", type=int, default=None)
    parser.add_argument(
        "--use-mask-token",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--snr-min", type=float, default=None)
    parser.add_argument("--snr-max", type=float, default=None)
    parser.add_argument("--span-mask-prob", type=float, default=None)
    parser.add_argument(
        "--qk-norm",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--relu-squared",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--tied-value-skip",
        action=argparse.BooleanOptionalAction,
        default=None,
    )

    return parser.parse_args()


def main():
    args = parse_args()
    set_seeds(args.seed)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * decor_width)
    print("CRUX Model Evaluation")
    print("=" * decor_width)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Tasks: {args.tasks}")
    print(f"Device: {device}")
    print("=" * decor_width)

    from data import get_tokenizer

    tokenizer = get_tokenizer()
    vocab_size = len(tokenizer)

    print(f"Vocab size: {vocab_size}")
    print(f"Loading checkpoint {checkpoint_path.name}...")

    config = (
        yaml.safe_load(Path(args.config).read_text()) or {}
        if Path(args.config).exists()
        else {}
    )
    overrides = {
        k: v
        for k, v in {
            "recursive_depth": args.recursive_depth,
            "snr_min": args.snr_min,
            "snr_max": args.snr_max,
            "span_mask_prob": args.span_mask_prob,
            "relu_squared": args.relu_squared,
            "tied_value_skip": args.tied_value_skip,
        }.items()
        if v is not None
    }
    try:
        model, model_type, checkpoint = load_crux_model(
            checkpoint_path,
            vocab_size=vocab_size,
            config=config,
            device=device,
            overrides=overrides,
            strict=True,
        )
    except Exception as e:
        print(f"Error loading weights: {e}")
        sys.exit(1)

    print(f"\nLoaded {model_type} model")
    if isinstance(checkpoint, dict) and "step" in checkpoint:
        print(f"\tCheckpoint step: {checkpoint['step']}")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"\tParameters: {num_params:,}")

    tasks = [t.strip() for t in args.tasks.split(",")]
    print("\nRunning evaluation")
    print(f"\tTasks: {', '.join(tasks)}")
    if args.limit:
        print(f"\tLimit: {args.limit} examples per task")
    print()

    def evaluate_with(scoring):
        wrapper = CruxHFLM(
            model=model,
            tokenizer=tokenizer,
            diffusion_steps=args.diffusion_steps or model.diffusion_steps,
            scoring=scoring,
        )
        return simple_evaluate(
            model=wrapper,
            tasks=tasks,
            num_fewshot=0,
            batch_size=1,
            device=device,
            limit=args.limit,
            use_cache=None,
        )

    results = evaluate_with("diffusion")
    results_ar = evaluate_with("autoregressive")

    table = utils.make_table(results)
    table_ar = utils.make_table(results_ar)

    print("\n" + "=" * decor_width + "\nDiffusion-scored (native):\n" + table)
    print(
        "\n"
        + "=" * decor_width
        + "\nAutoregressive-scored (published-comparable protocol):\n"
        + table_ar
    )

    d_cfg = config.get("data", {})
    from data import create_datasets

    _, val_dataset = create_datasets(
        tokenizer=tokenizer,
        data_path=d_cfg.get("path", "data/MiniPile_DensityTiny"),
        seq_len=model.positional_embedding.num_embeddings,
        hf_dataset_name=d_cfg.get(
            "dataset", "Marcus2112/minipile_density-proportioned_tiny"
        ),
        streaming=d_cfg.get("streaming", False),
        val_docs=d_cfg.get("val_docs", 500),
    )

    val_blocks = []
    for example in val_dataset:
        val_blocks.append(example)
        if len(val_blocks) >= args.diffusion_blocks:
            break

    diff_metrics = diffusion_metrics(
        model,
        val_blocks,
        max_blocks=args.diffusion_blocks,
        batch_size=args.diffusion_batch_size,
    )
    diff_table = make_diffusion_table(diff_metrics)
    print("\n" + "=" * decor_width + "\nDiffusion-native metrics:\n" + diff_table)

    cloze_metrics = cloze_probe(
        model,
        val_blocks,
        max_blocks=args.diffusion_blocks,
        batch_size=args.diffusion_batch_size,
    )
    cloze_table = make_cloze_table(cloze_metrics)
    print("\n" + "=" * decor_width + "\nCloze / knowledge probe:\n" + cloze_table)

    outputs = {
        "bench_results.json": json.dumps(results, indent=2, default=json_default),
        "bench_results_table.txt": table,
        "bench_results_ar.json": json.dumps(results_ar, indent=2, default=json_default),
        "bench_results_table_ar.txt": table_ar,
        "diffusion_results.json": json.dumps(diff_metrics, indent=2),
        "diffusion_results_table.txt": diff_table + "\n",
        "cloze_results.json": json.dumps(cloze_metrics, indent=2),
        "cloze_results_table.txt": cloze_table + "\n",
    }
    for name, content in outputs.items():
        (output_dir / name).write_text(content)

    print("\n" + "=" * decor_width)
    for name in outputs:
        print(f"Saved {output_dir / name}")
    print("=" * decor_width)


if __name__ == "__main__":
    main()

##
# python bench.py --checkpoint results/checkpoint_40000.pt --tasks arc_easy --limit 100
# python bench.py --checkpoint results/checkpoint_40000.pt
# python bench.py --checkpoint results/checkpoint_40000.pt --tasks "arc_easy,arc_challenge,hellaswag,winogrande,lambada_openai"
# CUDA_VISIBLE_DEVICES=2 python bench.py --checkpoint results/checkpoint_40000.pt
##
