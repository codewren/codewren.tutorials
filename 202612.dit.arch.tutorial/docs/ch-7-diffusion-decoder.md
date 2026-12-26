# Chapter 7 — Latents to Pixels: The Diffusion Video Decoder

The latent holds one number for about every 180 pixel values. Fine texture, small text and fast motion do not survive that, so the decoder cannot simply *unpack* them. It has to **invent plausible detail** that fits the latent. LTX-2.5 therefore makes its decoder a generative model: a second diffusion transformer that works in pixel space.

## Decoder at a glance

```mermaid
flowchart LR
  Z["Clean latent<br/>16 × 32 × 48"] --> S["Stages 1 to 4<br/>upsample, no noise"]
  S --> Y["Context y<br/>121 × 256 × 384"]
  N["Pixel noise<br/>121 × 1024 × 1536"] --> P["Patchify 4×4"]
  subgraph Five["Stage 5: diffusion, 8 blocks"]
    direction LR
    P --> B["Add context,<br/>local attention,<br/>feed-forward"]
  end
  Y --> B
  B --> X["Video<br/>121 × 1024 × 1536"]
```

![Diffusion video decoder: noise-free stages 1 to 4 give context to the diffusion stage 5](images/ch-7-diffusion-decoder.svg)

Stages 1 to 4 run once and work out *what* should appear *where*. Stage 5 turns noise into pixels while reading that context in every block.

## Why not a normal decoder?

A deterministic decoder trained by regression gives the average of all videos that match the latent, and averages are blurry ([Chapter 3](ch-3-flow-matching.md)). The usual fix adds an adversarial loss. The alternative is to treat decoding itself as denoising, an approach Epsilon-VAE studies for images [10].

LTX moved toward this in steps. The first LTX-Video already let its decoder perform the *last* denoising step [M4]. LTX-2.5 goes further, with a decoder that starts from pure noise in pixel space. The stated gains are sharper faces, legible text and less smearing in fast motion [B2].

## Formulas

**Context.** The deterministic stages map the un-normalized latent to a feature volume $y$.

**Noisy pixels.** The path is the one from [Chapter 3](ch-3-flow-matching.md), now in pixel space:

$$x_\sigma = (1 - \sigma) x + \sigma \epsilon$$

**Prediction.** The released decoder outputs the clean video directly rather than a velocity, conditioned on the context:

$$\hat{x} = \mathcal{D}(x_\sigma, \sigma, y)$$

**One step.** It runs once, at $\sigma = 1$, where $x_1 = \epsilon$:

$$\hat{x} = \mathcal{D}(\epsilon, 1, y)$$

So all information about the video comes from $y$, and the noise only selects *which* plausible detail appears. This works in one step because the decoder was distilled for it, and because $y$ already narrows the possibilities a great deal.

**Neighborhood attention.** Global attention over stage 5's grid is out of reach. Instead, each position attends to a small 3D window around itself [9]:

$$\text{cost per layer} = (\text{grid positions}) \times k_t k_h k_w$$

At the borders the window slides inward, so every position always sees a full window. Position is encoded with 3D RoPE, as in the DiT.

**Modulation.** Stage 5 uses shared adaLN with per-block tables, as in [Chapter 4](ch-4-dit-block.md), but only the scale and shift. Its residual connections have no gates.

## Running-example numbers

Released configuration [M2], for the 1024×1536 clip:

| Stage | Channels | Blocks | Grid | Window | Pairs per layer |
|---|---|---|---|---|---|
| 1 | 2,048 | 4 | 16 × 32 × 48 | 3 × 7 × 7 | 3.6 million |
| 2 | 1,024 | 6 | 16 × 64 × 96 | 3 × 7 × 7 | 14.5 million |
| 3 | 512 | 4 | 31 × 64 × 96 | 3 × 5 × 5 | 14.3 million |
| 4 | 512 | 2 | 61 × 128 × 192 | 3 × 5 × 5 | 112.4 million |
| 5 (diffusion) | 256 | 8 | 121 × 256 × 384 | 11 × 11 × 11 | 15.8 **billion** |

The counts leave out a little temporary padding. Stage 5 does more than 99% of the attention work. Its grid has 11.9 million positions; global attention would need $1.4 \times 10^{14}$ pairs per layer, about 8,900 times more than the windows use.

Decoding is therefore a memory problem. The pipeline [M1] cuts stages 4 and 5 into overlapping tiles and blends the seams, while stages 1 to 3 see the whole clip.

> **Reading the code?** The class defaults in the reference repository describe a smaller decoder: half the channels, a 3 × 7 × 7 window in stage 5, and two velocity steps. The checkpoint's own configuration overrides them. The table above uses the released values.

### Which decoder should you use?

| | Diffusion decoder | Convolutional decoder |
|---|---|---|
| Best for | Final renders | Previews, low memory |
| Quality | Higher, per Lightricks | Baseline |
| Speed and memory | Slower, more memory | Lighter |
| Extra dependency | `natten` recommended | None |

## Worked example: a sliding window by hand

Take a row of 6 positions and a window of 3.

| Position | Centered window | Window actually used |
|---|---|---|
| 0 | −1, 0, 1 | 0, 1, 2 |
| 2 | 1, 2, 3 | 1, 2, 3 |
| 5 | 4, 5, 6 | 3, 4, 5 |

Cost: $6 \cdot 3 = 18$ pairs instead of $6 \cdot 6 = 36$. The saving grows with size, since windows scale linearly and global attention scales quadratically.

**Reach.** With 8 layers and a window of 11, information travels $8 \cdot 5 = 40$ positions in each direction. That is $40 \cdot 4 = 160$ pixels in space, enough for texture. Large-scale structure must come from $y$.

## In code

```python
import numpy as np

stages = [((3, 7, 7), 4, (1, 2, 2)), ((3, 7, 7), 6, (2, 1, 1)), ((3, 5, 5), 4, (2, 2, 2)),
          ((3, 5, 5), 2, (2, 2, 2)), ((11, 11, 11), 8, None)]
grid, work = (16, 32, 48), []
for i, (window, blocks, up) in enumerate(stages, 1):
    work.append(np.prod(grid) * np.prod(window) * blocks)
    print(i, grid, f"{np.prod(grid):>10,} positions")
    if up:                                         # time upsampling drops one duplicate frame
        grid = (grid[0] * up[0] - (up[0] == 2), grid[1] * up[1], grid[2] * up[2])
print(f"stage 5 share of attention: {work[-1] / sum(work):.1%}")

def window(pos, size, length):                     # slide inward at the borders
    start = np.clip(pos - size // 2, 0, length - size)
    return list(range(start, start + size))
print([window(p, 3, 6) for p in (0, 2, 5)])
```

Output:

```text
1 (16, 32, 48)     24,576 positions
2 (16, 64, 96)     98,304 positions
3 (31, 64, 96)    190,464 positions
4 (61, 128, 192)  1,499,136 positions
5 (121, 256, 384) 11,894,784 positions
stage 5 share of attention: 99.7%
[[0, 1, 2], [1, 2, 3], [3, 4, 5]]
```

The frame counts 16, 31, 61, 121 retrace the encoder's path from [Chapter 1](ch-1-video-vae.md) in reverse.

## Key takeaways

- High compression makes decoding ambiguous, so LTX-2.5 generates detail instead of only reconstructing it.
- Four deterministic stages build a context; a fifth, diffusion stage turns pixel noise into video.
- The released model does this in **one** step and predicts clean pixels directly.
- Neighborhood attention makes pixel-space transformers affordable, and stage 5 still dominates decode cost.
- The noise seed now affects the decode too, so fix it when you need repeatable output.

How this decoder was trained has not been published in detail, as far as we found.

## References

**Peer-reviewed**

- **[9]** Hassani, A. et al. *Neighborhood Attention Transformer.* CVPR 2023, pp. 6185–6194. [doi:10.1109/CVPR52729.2023.00599](https://doi.org/10.1109/CVPR52729.2023.00599)
- **[10]** Zhao, L. et al. *Epsilon-VAE: Denoising as Visual Decoding.* ICML 2025. [PMLR 267](https://proceedings.mlr.press/v267/zhao25w.html)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M2]** Hugging Face Diffusers. *LTX-2.5 conversion script*, which records the released hyperparameters. [GitHub](https://github.com/huggingface/diffusers/blob/main/scripts/convert_ltx2_to_diffusers.py)
- **[M4]** Lightricks. *LTX-Video: Realtime Video Latent Diffusion.* Preprint, 2025. [arXiv:2501.00103](https://arxiv.org/abs/2501.00103)
- **[B2]** ComfyUI blog. *LTX-2.5 day-0 support in ComfyUI.* [blog.comfy.org](https://blog.comfy.org/p/ltx-25-day-0-support-in-comfyui)

---

[← Chapter 6: Sampling: Schedules, Guidance and Two Stages](ch-6-sampling.md) | [Chapter 8: End to End: Budget and a Mini Pipeline →](ch-8-end-to-end.md)
