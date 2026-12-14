# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @shouryamaanjain
- Branch of the public fork that holds the final code: work

## What changed and why

Every change sits on Halo's Muse Glimmer path, is on by default for the reference row's config and trains the same rows to the same losses as the base. The decoder layer runs on fused Triton kernels, and each LoRA B product rides in its base projection's GEMM. The LoRA dropout draws torch's exact Philox masks inside the kernels that read them, with Gluon kernels on Hopper. At 1,024 and 2,048 tokens each decoder layer replays its forward and backward from CUDA graphs. At longer rows the recompute takes back stashed projection outputs, with the attention's output and the dropout masks' bits beside o's, and the earliest layers keep their frozen weights in host memory and the next ones only their 12-bit planes on the GPU, so the head fits 8,192 and 16,384 tokens at batch 1, which the base does not. The fused head projects only the scored rows, and the optimizer's launches and the per-step checks left the GPU's critical path.

## Result

On one H100 SXM the head trains the reference row 2.76 times as fast as the base, the geometric mean of the five points both sides fit (+175.6%), each point the median of three interleaved repeats a side over steps 6 to 25.

| Point | Base tokens/s | Head tokens/s | Gain |
|---|---|---|---|
| 1,024 × 1 | 1,151 | 5,172 | 4.49× |
| 2,048 × 1 | 1,896 | 5,188 | 2.74× |
| 4,096 × 1 | 2,151 | 5,069 | 2.36× |
| 1,024 × 6 | 2,198 | 5,181 | 2.36× |
| 2,048 × 3 | 2,168 | 5,049 | 2.33× |

The head also trains 8,192 × 1 at 4,405 tokens/s and 16,384 × 1 at 3,634 tokens/s, which the base does not fit.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x1
```

It needs one GPU. I measured on an H100 SXM 80GB, where it takes about 3 minutes with empty Triton, QuACK and CuTe DSL caches and the model and dataset already in the HF cache. `python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd` measures every point on both commits.

## What it builds on

Nothing.

## Limits

The Gluon kernels need Hopper, bf16 and rank 64, and other GPUs run the Triton kernels. I tuned the graphs, the stash and the host-held weights on one H100 SXM at the reference row's widths only, and I measured no other row. A point's gain shrinks as its GEMMs grow, from 4.49× at 1,024 × 1 to 2.33× at 2,048 × 3. 32,768 tokens fit on neither side.

The result block prints each point's step-1 gradient norm without judging it. At 1,024 × 6 and 2,048 × 3 the head's is 26% and 37% below the base's: 1.383 against 1.867 and 1.203 against 1.906 in my runs. The base lands there too when its last bits change. With its layer-0 input jittered by one bf16 step at step 1, from its own generator so the dropout masks stay put, the base gave 1.352 to 1.398 at 1,024 × 6 and 1.117 to 1.133 at 2,048 × 3 (three seeds each, one step on the H100), and its step-1 loss moved by at most 0.1%. At those points a few prompt tokens carry most of the lower layers' gradient, and rounding decides which of them grows a massive activation from about layer 17 up. The head's step log has no entropy, which the trainer works out from logits that the fused head never forms.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shouryamaanjain, 2026-12-10
