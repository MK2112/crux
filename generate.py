import sys
import yaml
import torch
import argparse

from pathlib import Path

SRC_DIR = str(Path(__file__).parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from model import Crux
from data import get_tokenizer
from utils import set_seeds, load_crux_model, diffusion_sample

device = "cuda" if torch.cuda.is_available() else "cpu"
decor_width = 70

def move_cursor(n):
    sys.stdout.write(f"\033[{n}A")


def _safe_decode(tokenizer, token_ids, mask_token_id=None):
    parts, buf = [], []
    for tok in token_ids.tolist():
        if mask_token_id is not None and tok == mask_token_id:
            if buf:
                parts.append(tokenizer.decode(buf, skip_special_tokens=True))
                buf = []
            parts.append("_")
        else:
            buf.append(tok)
    if buf:
        parts.append(tokenizer.decode(buf, skip_special_tokens=True))
    return "".join(parts)


def generate(
    model,
    tokenizer,
    prompt,
    num_tokens=50,
    seed=42,
    temperature=1.0,
    repetition_penalty=1.0,
):
    set_seeds(seed)

    max_seq_len = model.positional_embedding.num_embeddings
    prompt_toks = tokenizer.encode(
        prompt, return_tensors="pt", max_length=max_seq_len, truncation=True
    )
    seq_len = prompt_toks.shape[1]
    target_len = min(seq_len + num_tokens, max_seq_len)
    num_gen = target_len - seq_len
    diffusion_T = model.diffusion_steps

    input_device = next(model.parameters()).device

    print("\n" + "#" * decor_width)
    print(f'\nPrompt: "{prompt}"')
    print(f"Device: {input_device}")
    print(f"Generating: {num_gen} tokens")
    print(f"Target length: {target_len} tokens")

    if num_gen <= 0:
        print("Prompt already reached model max sequence length; nothing to generate.")
        return prompt

    print("\n" + "=" * decor_width)
    print("\n[DIFFUSION DENOISING]")
    print(f"Steps: {diffusion_T}")

    first_block = [True]

    def on_step(t, total_steps, current_ids, gen_tokens):
        # https://theasciicode.com.ar/extended-ascii-code/block-graphic-character-ascii-code-219.html
        if t % 4 != 0 and t != 0:
            return
        
        noise_level = 1.0 - model.alphas_cumprod[t].item()

        denom = max(1, total_steps - 1)
        progress = ((total_steps - 1 - t) / denom) * 100
        
        bar_len = 30
        filled = int(bar_len * progress / 100)
        bar = "█" * filled + "░" * (bar_len - filled)

        partial_output = _safe_decode(
            tokenizer, current_ids[0], mask_token_id=model.mask_token_id
        )
        first_gen_tok = gen_tokens[0, 0].item()
        tok_str = (
            "[MASK]"
            if (
                model.mask_token_id is not None and first_gen_tok == model.mask_token_id
            )
            else tokenizer.decode([first_gen_tok])
        )

        if not first_block[0]:
            move_cursor(5)
        first_block[0] = False

        sys.stdout.write(
            "\r\033[K"
            + f"┌─ Step {t:2d}/{total_steps - 1} ─┐ Noise: {noise_level:.3f} │ {bar} {progress:5.1f}%\n"
        )
        sys.stdout.write(
            "\r\033[K"
            + "├──────────────────────────────────────────────────────────────┤\n"
        )
        sys.stdout.write("\r\033[K" + f'│ Output: "{partial_output[:50]:<50} │\n')
        sys.stdout.write(
            "\r\033[K" + f"│ Token {seq_len}: {first_gen_tok:5d} → {tok_str:<10}\n"
        )
        sys.stdout.write(
            "\r\033[K"
            + "└──────────────────────────────────────────────────────────────┘\n"
        )
        sys.stdout.flush()

    current_ids = diffusion_sample(
        model,
        prompt_toks.to(input_device),
        num_tokens=num_gen,
        diffusion_steps=diffusion_T,
        seed=seed,
        step_callback=on_step,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
    )

    print("=" * decor_width)

    final_txt = _safe_decode(
        tokenizer, current_ids[0], mask_token_id=model.mask_token_id
    )
    generated_txt = _safe_decode(
        tokenizer, current_ids[0, seq_len:], mask_token_id=model.mask_token_id
    )

    print(f'\nPrompt: "{prompt}"')
    print(f'Generated: "{generated_txt}"')
    print(f"Total tokens: {len(current_ids[0])}")

    return final_txt


def main():
    parser = argparse.ArgumentParser(description="Generate text with CRUX model")
    parser.add_argument("prompt", type=str, nargs="+", help="Prompt text")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Optional config file for hyperparameters not stored in the checkpoint",
    )
    parser.add_argument(
        "--num-tokens",
        type=int,
        default=50,
        help="Number of tokens to generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (0.0 for greedy, <1.0 sharper, default: 1.0)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Repetition penalty on already-committed tokens (>1.0 discourages repeats, default: 1.0)",
    )

    args = parser.parse_args()

    prompt = " ".join(args.prompt)
    tokenizer = get_tokenizer()
    model = None

    config = (
        yaml.safe_load(Path(args.config).read_text()) or {}
        if args.config and Path(args.config).exists()
        else {}
    )

    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if checkpoint_path.exists():
            try:
                model, model_type, _ = load_crux_model(
                    checkpoint_path,
                    vocab_size=len(tokenizer),
                    config=config,
                    device=device,
                    strict=False,
                )
            except ValueError as e:
                raise SystemExit(str(e))
            print(f"Loaded {model_type} checkpoint from {checkpoint_path}")
        else:
            print(f"Warning: Checkpoint not found at {checkpoint_path}")

    if model is None:
        print("Using untrained model")
        model = Crux(
            vocab_size=len(tokenizer),
            max_seq_len=512,
            diffusion_steps=32,
            use_mask_token=True,
        )
        model = model.to(device)
        model.eval()

    print("\nModel:")
    print(f"\tVocab: {model.vocab_size}, Steps: {model.diffusion_steps}")
    print(f"\tLayers: {model.num_layers}, Hidden: {model.hidden_size}")

    _ = generate(
        model,
        tokenizer,
        prompt,
        num_tokens=args.num_tokens,
        seed=args.seed,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )

    print("\n" + "#" * decor_width)


if __name__ == "__main__":
    main()
