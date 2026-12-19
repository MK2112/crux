# CRUX: Nested Attention-Free Euler Refinement in Looped Diffusion Language Models

CRUX is a masked diffusion language model (MDLM) that implements a nested dual-stream looping architecture.
The nested loops are used to decouple global mixing from local token refinement.

For every denoising step, an outer loop runs $M$ shared dual-stream $O(L^2D)$ attention passes over a working token stream $x$ and a
concatenated context stream $c$. Nested inside each outer loop, an inner loop runs $R$ attention-free $O(LD^2)$ Euler ODE updates to
iteratively refine each token's state in $x$, conditioned on the aligned, read-only context in $c$.

Each of the $R$ inner Euler steps scales linearly in sequence length and uses step size $1/R$.<br>
We find that, for our architecture, the inner loops reduce the need for additional quadratic attention passes, accelerating long-context inference while enabling zero-shot test-time Euler compression ($R = 6 \rightarrow R = 2$) with virtually no quality loss. CRUX-Light improves validation perplexity, denoising/cloze probes, and multi-hop reasoning over a parameter-matched $4$-layer ablation and an iso-FLOP single-loop MDLM baseline, while closing $70.9\%$ of the validation loss gap to a $10$-layer non-looped reference with twice as many backbone parameters.

## Model Variants, Sutra-1B Results

We pretrained four models. All of them share the Qwen3-8B tokenizer ($V{=}151{,}669$, 58.24M embedding parameters), hidden width $D{=}384$, 8 heads, QK-RMSNorm, $\text{ReLU}^2$ FFN, stream-aligned RoPE, a cosine discrete schedule ($T{=}32$), and Polar-Express Muon + AdamW with cautious weight decay trained for 100k micro-steps on [`codelion/sutra-1B`](https://huggingface.co/datasets/codelion/sutra-1B) (for $\approx 410 \text{M}$ tokens) at $L{=}512$.

| Variant | Non-Emb / Total Params | Config ($M, R$) | Val NLL (PPL) $\downarrow$ | `t07` Top-1 / Loss | `span08` Top-1 / CE | RTX A6000 Backbone `L=512` / `L=4096` | Hugging Face Checkpoint |
|---|---:|:---:|---:|---:|---:|---:|---|
| **Ablation (4L plain)** | 8.09M / 66.33M | 4 non-looped outer layers, $R{=}0$ | 4.1108 (61.00) | 56.14% / 2.1990 | 21.00% / 4.7124 | 4.37 ms / 5.85 ms | [`crux-ablation-66m`](https://huggingface.co/Marcus2112/crux-ablation-66m) |
| **Single-Loop MDM** *(iso-FLOP)* | 8.09M / 66.34M | $M{=}25, R{=}0$ | 3.9873 (53.91) | 58.56% / 2.1019 | 21.75% / 4.5959 | 38.50 ms / 86.26 ms | [`crux-single_loop-66m`](https://huggingface.co/Marcus2112/crux-single_loop-66m) |
| **CRUX-Light** *(nested)* | 8.09M / 66.33M | $M{=}12, R{=}6$ | **3.9627 (52.60)** | **58.86% / 2.0476** | **23.00% / 4.5021** | **30.54 ms / 58.27 ms** *(1.26–1.48x vs. SL)* | [`crux-light-66m`](https://huggingface.co/Marcus2112/crux-light-66m) |
| **CRUX-Light** *(zero-shot* $R{=}2$ *)* | 8.09M / 66.33M | $M{=}12, R{=}2$ | *(within 0.0003 nats of* $R{=}6$ *)* | 58.28% / 2.0707* | 24.12% / 4.6455* | **24.43 ms / 49.54 ms** *(1.58–1.74x vs. SL)* | [`crux-light-66m`](https://huggingface.co/Marcus2112/crux-light-66m) |
| **CRUX-Heavy** *(10L ref.)* | 16.37M / 74.61M | 10 non-looped outer layers, 1x mid $R{=}6$ | 3.9019 (49.50) | 60.56% / 1.9349 | 21.50% / 4.4745 | 11.67 ms / 22.14 ms | [`crux-heavy-76m`](https://huggingface.co/Marcus2112/crux-heavy-76m) |

\* Zero-shot $R$-sweep evaluated on $100$ fixed validation blocks (seed `42`): Removing inner Euler refinement ($R{=}0$) degrades perplexity by $+64–72\%$, whereas compressing $R{=}6 \to R{=}2$ at test time matches $R{=}6$ within `0.0001–0.0003` nats while reducing step FLOPs by $33\%$ at $L{=}512$.

`CRUX-Heavy` is a 10-layer non-looped upper-bound reference with $2.02\times$ the backbone parameters and a single mid-network recursive block.
`CRUX-Light` instead keeps half the backbone parameters (`8.09M`) and loops one shared dual-stream middle layer $M{=}12$ times with $R{=}6$ nested Euler steps per loop. This closes *70.9%* of the validation NLL gap from the 4-layer ablation to `CRUX-Heavy`.

## Setup

```bash
git clone https://github.com/MK2112/crux.git
cd crux
pip install -r requirements.txt
```

## Training

Train `CRUX-Light` (`config.yaml`, streamed [`codelion/sutra-1B`](https://huggingface.co/datasets/codelion/sutra-1B)):
```bash
python src/train.py --config config.yaml
```

Train the other variants:
```bash
# Parameter-matched 4-layer ablation (8.09M non-emb)
python src/train.py --config config_ablation.yaml

# Iso-FLOP single-loop MDM baseline (M=25, R=0 at L=512)
python src/train.py --config config.yaml \
    --num-middle-loops 25 --recursive-depth 0 \
    --output-dir results/single_loop

# 10-layer non-looped upper-bound reference (16.37M non-emb)
python src/train.py --config config_heavy.yaml

# Resume from a checkpoint
python src/train.py --resume-from results/light/best.pt

# Run on 2 GPUs
torchrun --nproc_per_node=2 src/train.py --config config.yaml
```

## Benchmarking

`bench.py` evaluates checkpoints on EleutherAI's [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

```bash
python bench.py \
    --checkpoint results/light/best.pt \
    --config config.yaml \
    --output-dir results/bench_light \
    --tasks "arc_easy,hellaswag,winogrande,lambada_openai"
```

Evaluate zero-shot test-time Euler compression (`R=6` $\rightarrow$ `R=2`) on the same trained checkpoint:
```bash
python bench.py \
    --checkpoint results/light/best.pt \
    --config config.yaml \
    --recursive-depth 2 \
    --output-dir results/bench_light_r2 \
    --tasks "arc_easy,hellaswag,winogrande,lambada_openai"
```

## Inference

Generate text with real-time discrete denoising visualization (supports `--temperature`, `--repetition-penalty`, and `--seed`):

```bash
python generate.py "The scientific method begins with" \
    --checkpoint results/light/best.pt \
    --config config.yaml \
    --num-tokens 48 \
    --temperature 0.8 \
    --repetition-penalty 1.15 \
    --seed 42
```

## References

1. Sahoo, S. S., Arriola, M., Schiff, Y., et al. (2024). *Simple and Effective Masked Diffusion Language Models* (NeurIPS 2024). [arXiv:2406.07524](https://arxiv.org/abs/2406.07524).
2. Arriola, M., Gokaslan, A., Chiu, J. T., et al. (2025). *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* (ICLR 2025). [arXiv:2503.09573](https://arxiv.org/abs/2503.09573).
3. von Rütte, D., Fluri, J., Pooladzandi, O., Schölkopf, B., Hofmann, T., & Orvieto, A. (2025). *Scaling Behavior of Discrete Diffusion Language Models*. [arXiv:2512.10858](https://arxiv.org/abs/2512.10858).
4. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks* (ICLR 2024). [arXiv:2309.17453](https://arxiv.org/abs/2309.17453).
5. Jordan, K. (2024). *Muon: An optimizer for hidden layers in neural networks*. [Blog](https://kellerjordan.github.io/posts/muon/).
6. Amsel, N., Persson, D., Musco, C., & Gower, R. M. (2025). *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm*. [arXiv:2505.16932](https://arxiv.org/abs/2505.16932).
7. Chen, L., Li, J., Liang, K., et al. (2025). *Cautious Weight Decay*. [arXiv:2510.12402](https://arxiv.org/abs/2510.12402).
8. Sharma, A. (2026). *Scaling Pedagogical Pre-training: From Optimal Mixing to 10 Billion Tokens* (`codelion/sutra-1B`). [Hugging Face Blog](https://huggingface.co/blog/codelion/scaling-pedagogical-pretraining-10-billion-tokens) | [Dataset](https://huggingface.co/datasets/codelion/sutra-1B).
9. Yang, A., et al. (2025). *Qwen3 Technical Report*. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388).
10. EleutherAI. *lm-evaluation-harness*. [GitHub](https://github.com/EleutherAI/lm-evaluation-harness).
