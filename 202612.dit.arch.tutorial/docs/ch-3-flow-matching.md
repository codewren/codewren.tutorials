# Chapter 3 — Noise to Video: Flow Matching

We can now turn a video into tokens. To *generate* one, we need a rule that turns random tokens into plausible ones. **Flow matching** is that rule: draw a straight line between data and noise, train a network to predict the direction of the line, then walk it backwards.

## Training and sampling

```mermaid
flowchart LR
  subgraph Train["Training: one random point on the line"]
    direction LR
    Z["Clean latent z"] --> M["Mix at a random<br/>noise level"]
    E["Noise"] --> M
    M --> N["DiT"] --> L["Compare with<br/>true velocity"]
  end
  subgraph Sample["Sampling: walk the line backwards"]
    direction LR
    A["Pure noise"] --> B["DiT predicts<br/>velocity"] --> C["Small step<br/>toward data"] -->|"repeat S times"| B
    C --> O["Clean latent"]
  end
  Train -->|"trained weights"| Sample
```

![Flow matching: training on one random point, then sampling backwards](images/ch-3-training-and-sampling.svg)

## Formulas

**The path.** Mix a clean latent with noise at level $\sigma$ between 0 and 1:

$$z_\sigma = (1 - \sigma) z + \sigma \epsilon$$

**The velocity.** Moving along this line as $\sigma$ grows, the direction never changes:

$$v = \frac{\mathrm{d} z_\sigma}{\mathrm{d}\sigma} = \epsilon - z$$

**The loss.** The network sees $z_\sigma$, $\sigma$ and the prompt $c$, and is trained by plain regression [6]:

$$\mathcal{L} = \mathbb{E} \lVert \hat{v}(z_\sigma, \sigma, c) - (\epsilon - z) \rVert^2$$

This straight-line version is called **rectified flow**, and it was shown to scale well for image transformers [7].

**From velocity to a clean estimate.** Rearranging the first two formulas gives

$$\hat{z} = z_\sigma - \sigma \hat{v}$$

The LTX code uses both forms [M1]: the DiT outputs $\hat{v}$, a wrapper converts it to $\hat{z}$, and guidance works on $\hat{z}$ ([Chapter 6](ch-6-sampling.md)).

**The Euler step.** To move from level $\sigma_i$ to a lower level $\sigma_{i+1}$:

$$z_{\sigma_{i+1}} = z_{\sigma_i} + (\sigma_{i+1} - \sigma_i) \hat{v}$$

### Why more than one step?

If each path is a straight line, why not jump from noise to data at once? Because the network cannot know *which* line it is on. Many videos could have produced the same noisy input, and regression answers with their **average**. At $\sigma = 1$ the input says nothing about the video, so $\hat{z}$ is the average of all videos matching the prompt: a blur. Each small step reveals a little more, and the average narrows to one video.

Keep this in mind for [Chapter 7](ch-7-diffusion-decoder.md), where the decoder must work in a single step.

## Running-example numbers

- The DiT predicts $\hat{v}$ for the whole clip at once: 786,432 values in stage 1 and 3,145,728 in stage 2.
- $\sigma$ is multiplied by 1,000 before it is embedded, a convention from earlier diffusion models.
- LTX-2.5's distilled model uses 8 steps in stage 1. The guided pipeline for the full model defaults to 30.

## Worked example: one value, by hand

Let $z = 2$, $\epsilon = -1$, $\sigma = 0.25$.

1. Mix: $z_\sigma = 0.75 \cdot 2 + 0.25 \cdot (-1) = 1.25$.
2. Velocity: $v = -1 - 2 = -3$.
3. Recover the clean value: $\hat{z} = 1.25 - 0.25 \cdot (-3) = 2$. ✓
4. Euler step to $\sigma = 0.1$: $1.25 + (0.1 - 0.25)(-3) = 1.7$. Direct mixing agrees: $0.9 \cdot 2 + 0.1 \cdot (-1) = 1.7$. ✓

With a perfect velocity, any step size works. Real predictions are averages, so they do not stay perfect.

## In code

Suppose the only possible latents are $-1$ and $+1$, equally likely. The ideal network then has a closed form, $\hat{z} = \tanh\left((1-\sigma) z_\sigma / \sigma^2\right)$, so we can sample without training anything.

```python
import numpy as np

def denoise(z_s, s):                               # ideal clean estimate for data {-1, +1}
    return np.tanh((1 - s) * z_s / s**2)

noise = np.random.default_rng(0).normal(size=20_000)
for S in (1, 2, 4, 8, 32):
    sigmas = np.linspace(1, 0, S + 1)
    z = noise.copy()
    for s, s_next in zip(sigmas[:-1], sigmas[1:]):
        v = (z - denoise(z, s)) / s                # velocity from the clean estimate
        z = z + (s_next - s) * v                   # Euler step
    gap = np.abs(np.abs(z) - 1).mean()             # distance to the nearest valid value
    print(f"S={S:2d}  mean |z|={np.abs(z).mean():.3f}  distance to data={gap:.3f}")
```

Output:

```text
S= 1  mean |z|=0.000  distance to data=1.000
S= 2  mean |z|=0.558  distance to data=0.442
S= 4  mean |z|=0.952  distance to data=0.048
S= 8  mean |z|=0.999  distance to data=0.001
S=32  mean |z|=1.000  distance to data=0.000
```

One step lands exactly on 0, the average of $-1$ and $+1$, which is not a valid sample. More steps reach the data.

## Key takeaways

- Training mixes data with noise and regresses the velocity $\epsilon - z$. There is no adversary and no simulation.
- $\hat{v}$ and $\hat{z}$ carry the same information; converting between them takes one line.
- Sampling integrates the velocity from $\sigma = 1$ to $\sigma = 0$ with Euler steps.
- A regression model asked to jump in one step returns an average. Few-step generation needs extra training, called distillation.

## References

**Peer-reviewed**

- **[6]** Lipman, Y. et al. *Flow Matching for Generative Modeling.* ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- **[7]** Esser, P. et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* ICML 2024. [PMLR 235](https://proceedings.mlr.press/v235/esser24a.html)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)

---

[← Chapter 2: Latents to Tokens: Patchify and 3D RoPE](ch-2-tokens-and-rope.md) | [Chapter 4: Inside the DiT Block →](ch-4-dit-block.md)
