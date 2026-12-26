# Chapter 8 — End to End: Budget and a Mini Pipeline

We have all the parts: a latent space [2], a transformer that denoises in it [1], and a flow to follow [6]. This chapter connects them, adds up the cost of one run, and finishes with a miniature text-to-video pipeline small enough to read in one sitting.

## One run, start to finish

```mermaid
flowchart LR
  P["Prompt"] --> T["Encode text<br/>once"]
  T --> A["Stage 1<br/>8 DiT calls<br/>6,144 tokens"]
  A --> U["Upsample<br/>latent 2×"]
  U --> B["Stage 2<br/>3 DiT calls<br/>24,576 tokens"]
  B --> D["Diffusion decoder<br/>1 step"]
  D --> V["121 frames<br/>1024 × 1536"]
```

![End-to-end run: prompt to 121 frames](images/ch-8-end-to-end.svg)

## Formulas

The whole pipeline is a short program. Encode the prompt to $c$ and draw noise, $z_1 = \epsilon$. For each step $i$ from 1 to $S$:

$$\hat{z} = z_{\sigma_i} - \sigma_i \hat{v}(z_{\sigma_i}, \sigma_i, c)$$

Take an ancestral step from $\sigma_i$ to $\sigma_{i+1}$ ([Chapter 6](ch-6-sampling.md)). After the last step, decode:

$$\hat{x} = \mathcal{D}(\epsilon, 1, y)$$

A useful cost model for the DiT adds up attention pairs over all steps and blocks:

$$\text{pairs} = S \cdot B \cdot N^2$$

## Running-example numbers

| Part | Runs | Size | Self-attention pairs per head |
|---|---|---|---|
| Text encoder | 1 | 1,024 token slots | small |
| DiT, stage 1 | 8 steps × 48 blocks | 6,144 tokens | 14.5 billion |
| DiT, stage 2 | 3 steps × 48 blocks | 24,576 tokens | 87.0 billion |
| Decoder, all stages [M2] | 1 step | up to 11.9 million positions | 127 billion |

The pair counts are not directly comparable as run time: a DiT token is 4,096 wide with 32 heads, while a stage 5 position is 256 wide with 4 heads. They do show where memory pressure appears.

**Weights.** 22 billion parameters at 2 bytes each take 44 GB. The README puts the full download for this pipeline at roughly 66 GiB, including the text encoder, both VAEs and the upsampler [M1].

### What to change when

| Symptom | First thing to try | Chapter |
|---|---|---|
| Out of memory while denoising | Weight offloading or quantization; fewer frames | 2, 4 |
| Out of memory while decoding | The convolutional decoder | 7 |
| Prompt is ignored | Guided pipeline with the full model | 6 |
| Good motion, soft detail | Diffusion decoder; check that stage 2 ran | 6, 7 |
| "Invalid number of frames" | Use one more than a multiple of 8, such as 121 | 1 |
| First frame drifts | Raise the conditioning strength | 5 |

## Worked example: doubling the clip length

Go from 121 to 241 frames at the same resolution.

1. Latent frames: $1 + 240/8 = 31$, up from 16.
2. Stage 2 tokens: $31 \cdot 32 \cdot 48 = 47616$, up from 24,576.
3. Token ratio: $31/16 = 1.94$.
4. Attention ratio: $1.94^2 = 3.75$.

Twice the video costs nearly four times the self-attention. The decoder's windows, by contrast, grow only in proportion to length [9].

## In code: a miniature text-to-video model

The "dataset" has 8 tiny videos: a bright dot on one of 4 rows, moving right or left. For such a small set the *ideal* denoiser has a closed form, a weighted average of the training videos, so nothing needs training. Everything else follows the real pipeline: causal encoding, flow-matching noise, the distilled schedule, ancestral steps, and a one-step diffusion decoder in the spirit of [10].

```python
import numpy as np
rng = np.random.default_rng(0)

# --- data: 8 videos of 9 frames, 8 x 9 pixels ---------------------------------
def dot(row, direction):
    v = np.zeros((9, 8, 9))
    for t in range(9):
        v[t, 2 * row, t if direction == "right" else 8 - t] = 1
    return v
labels = [(r, way) for way in ("right", "left") for r in range(4)]
videos = np.stack([dot(*l) for l in labels])

# --- encoder: halve time causally, then average 2 x 3 pixel blocks ------------
def encode(x):
    x = np.concatenate([x[:1], x]).reshape(5, 2, 8, 9).mean(1)
    return x.reshape(5, 4, 2, 3, 3).mean((2, 4))
raw = np.stack([encode(v) for v in videos])
mu, sd = raw.mean(), raw.std()
latents = (raw - mu) / sd
print("video", videos[0].shape, "-> latent", latents[0].shape)

# --- "DiT": ideal clean estimate, a softmax-weighted average of known latents --
def average(logits, values):
    p = np.exp(logits - logits.max())
    return np.tensordot(p / p.sum(), values, axes=1)
def denoise(z, s, prompt):
    keep = np.array([prompt in l for l in labels])
    dist = ((z - (1 - s) * latents[keep]) ** 2).sum((1, 2, 3))
    return average(-dist / (2 * s**2), latents[keep])

# --- sampler: distilled schedule with ancestral steps (eta = 1) ---------------
sigmas = [1.0, .99375, .9875, .98125, .975, .909375, .725, .421875, 0.0]
def sample(prompt):
    z = rng.normal(size=latents[0].shape)
    for s, s_next in zip(sigmas[:-1], sigmas[1:]):
        z_hat = denoise(z, s, prompt)
        if s_next == 0:
            return z_hat
        low = s_next**2 / s
        z = low / s * z + (1 - low / s) * z_hat
        scale = (1 - s_next) / (1 - low)
        z = scale * z + np.sqrt(s_next**2 - (low * scale)**2) * rng.normal(size=z.shape)

# --- decoders -----------------------------------------------------------------
def upsample_decode(z):                            # repeat values, no generation
    x = np.repeat(np.repeat(np.repeat(z * sd + mu, 2, 0)[1:], 2, 1), 3, 2)
    return x
def diffusion_decode(z, s=1.0):                    # one step from pure pixel noise
    x_s = rng.normal(size=videos[0].shape)
    fit = -((z - latents) ** 2).sum((1, 2, 3)) / (2 * 0.1**2)          # context
    noise_fit = -((x_s - (1 - s) * videos) ** 2).sum((1, 2, 3)) / (2 * s**2)
    return average(fit + noise_fit, videos)

for prompt in ("right", "left"):
    z = sample(prompt)
    x = diffusion_decode(z)
    best = np.abs(videos - x).sum((1, 2, 3)).argmin()
    print(f"prompt={prompt!r:8} made {labels[best]}  column of dot per frame:",
          x.max(1).argmax(-1))
    print("  peak brightness: upsampling %.2f, diffusion decoder %.2f"
          % (upsample_decode(z).max(), x.max()))
```

Output:

```text
video (9, 8, 9) -> latent (5, 4, 3)
prompt='right'  made (0, 'right')  column of dot per frame: [0 1 2 3 4 5 6 7 8]
  peak brightness: upsampling 0.17, diffusion decoder 1.00
prompt='left'   made (3, 'left')  column of dot per frame: [8 7 6 5 4 3 2 1 0]
  peak brightness: upsampling 0.17, diffusion decoder 1.00
```

The prompt sets the direction and the noise picks the row. Plain upsampling returns a dim smear, because averaging discarded the exact position; the decoder that knows what videos look like restores a sharp dot. Because the toy decoder is ideal and the latent identifies the video, one step is enough.

What the toy leaves out is the hard part: a real DiT must *learn* the denoiser from data, and generalize to videos it has never seen.

## Key takeaways

- A distilled run is 11 DiT calls and 1 decoder step.
- Stage 2 dominates denoising, and stage 5 of the decoder dominates decoding.
- Cost grows with the square of the token count in the DiT, but only linearly in the decoder.
- The core ideas (latent, flow, guidance or distillation, generative decoder) fit in about 60 lines.

**Where next?** Read the reference pipeline `distilled.py` in [M1] with this chapter open. Then try your own sizes in the snippets of Chapters 1 and 7 to predict tokens and memory before you render.

## References

**Peer-reviewed**

- **[1]** Peebles, W. & Xie, S. *Scalable Diffusion Models with Transformers.* ICCV 2023, pp. 4172–4182. [doi:10.1109/ICCV51070.2023.00387](https://doi.org/10.1109/ICCV51070.2023.00387)
- **[2]** Rombach, R. et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022, pp. 10674–10685. [doi:10.1109/CVPR52688.2022.01042](https://doi.org/10.1109/CVPR52688.2022.01042)
- **[6]** Lipman, Y. et al. *Flow Matching for Generative Modeling.* ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- **[9]** Hassani, A. et al. *Neighborhood Attention Transformer.* CVPR 2023, pp. 6185–6194. [doi:10.1109/CVPR52729.2023.00599](https://doi.org/10.1109/CVPR52729.2023.00599)
- **[10]** Zhao, L. et al. *Epsilon-VAE: Denoising as Visual Decoding.* ICML 2025. [PMLR 267](https://proceedings.mlr.press/v267/zhao25w.html)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M2]** Hugging Face Diffusers. *LTX-2.5 conversion script*, which records the released hyperparameters. [GitHub](https://github.com/huggingface/diffusers/blob/main/scripts/convert_ltx2_to_diffusers.py)

---

[← Chapter 7: Latents to Pixels: The Diffusion Video Decoder](ch-7-diffusion-decoder.md) | [Chapter 9: FAQ →](ch-9-faq.md)
