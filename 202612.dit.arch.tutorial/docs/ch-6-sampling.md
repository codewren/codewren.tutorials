# Chapter 6 — Sampling: Schedules, Guidance and Two Stages

A trained DiT answers one question: "given this noisy latent, which way is clean?" The **sampler** decides how often to ask, at which noise levels, and how to combine the answers. This is where most speed and quality settings live.

## The two-stage pipeline

```mermaid
flowchart LR
  N["Noise<br/>6,144 tokens"] --> S1["Stage 1<br/>8 steps"]
  S1 --> U["Latent upsampler<br/>2× height and width"]
  U --> R["Add noise<br/>to level 0.909"]
  R --> S2["Stage 2<br/>3 steps<br/>24,576 tokens"]
  S2 --> D["Decoder"]
```

![Two-stage sampling: a small first stage, a latent upsampler and a short second stage](images/ch-6-two-stage-sampling.svg)

Stage 1 settles layout and motion cheaply. The upsampler enlarges the latent directly, with no trip through pixels. Stage 2 re-noises it and spends its few steps on detail. This is the **distilled** path; the guided path below uses the full model.

## Formulas

### Schedules

**Shift.** Many tokens carry redundant information, so a large video still shows its layout at a noise level that would hide it in a small image. Sampling should therefore spend more steps at high noise. A shift factor $m$ bends a uniform schedule $\sigma$ upwards [7]:

$$\sigma \leftarrow \frac{m \sigma}{1 + (m - 1) \sigma}$$

LTX's default is $m = \exp(2.05) \approx 7.77$. It then stretches the result so that the last non-zero level is 0.1.

**Distilled schedule.** The distilled model was trained for a short, fixed list:

```text
stage 1:  1.0  0.99375  0.9875  0.98125  0.975  0.909375  0.725  0.421875  0
stage 2:                                        0.909375  0.725  0.421875  0
```

![Noise level per step for the two distilled stages](images/ch-6-distilled-schedule.svg)

The first four steps cover only $1.0 - 0.975 = 0.025$ of the range. The last three cover 0.909.

### Guidance

Raw samples follow the prompt loosely. **Classifier-free guidance** runs the model twice, with the prompt and with a negative one, and exaggerates the difference. The DiT paper relies on it for its best results [1]:

$$\hat{z} = \hat{z}_c + (g - 1)(\hat{z}_c - \hat{z}_\varnothing)$$

With $g = 1$ this is the plain conditional answer. Large $g$ inflates contrast, so LTX pulls the standard deviation of the result part of the way back to that of $\hat{z}_c$.

The guided pipeline adds two more terms of the same shape: one compares with a run where self-attention is skipped in block 28, and one with a run where video and audio cannot see each other [M3]. That makes **4 model calls per step**.

The distilled model needs none of this. **Distillation** trains a model to reach in a few steps what the original needs many for, a standard way to speed up video models [B1]. One call per step is enough.

### Ancestral steps

A plain Euler step is deterministic. LTX-2.5's distilled pipeline instead steps *past* the target and adds fresh noise to come back, which helps wash out earlier mistakes. With noise fraction $\eta$, the lower level is

$$\sigma_\downarrow = \sigma_{i+1}\left( 1 + \eta\left( \frac{\sigma_{i+1}}{\sigma_i} - 1 \right) \right)$$

Step down to it by blending the current latent with the clean estimate:

$$z_{\sigma_\downarrow} = \frac{\sigma_\downarrow}{\sigma_i} z_{\sigma_i} + \left( 1 - \frac{\sigma_\downarrow}{\sigma_i} \right)\hat{z}$$

Then rescale and add new noise so that the level is exactly $\sigma_{i+1}$:

$$z_{\sigma_{i+1}} = \frac{1 - \sigma_{i+1}}{1 - \sigma_\downarrow} z_{\sigma_\downarrow} + \sqrt{\sigma_{i+1}^2 - \sigma_\downarrow^2\left( \frac{1 - \sigma_{i+1}}{1 - \sigma_\downarrow} \right)^2} \cdot \epsilon$$

Setting $\eta = 0$ gives back the Euler step. LTX-2.5 uses $\eta = 1$; earlier versions used plain Euler [M1].

## Running-example numbers

| | Distilled | Guided (full model, stage 1) |
|---|---|---|
| Steps | 8 | 30 |
| Model calls per step | 1 | 4 |
| Total calls | 8 | 120 |
| Guidance scale $g$ (video) | none | 3 |

For the distilled path, compare the two stages by attention pairs per layer:

| | Steps | Pairs per step | Total |
|---|---|---|---|
| Stage 1 | 8 | 37.7 million | 302 million |
| Stage 2 | 3 | 604 million | 1,812 million |

Stage 2 has fewer steps but does **6×** the self-attention work.

## Worked example

**Guidance.** $\hat{z}_c = 1.0$, $\hat{z}_\varnothing = 0.6$, $g = 3$: the result is $1.0 + 2 \cdot 0.4 = 1.8$.

**Shift.** $\sigma = 0.5$, $m = 7.77$: the result is $3.885 / 4.385 = 0.886$. The halfway point moves far toward the noisy end.

**Ancestral step** from 0.725 to 0.421875 with $\eta = 1$:

1. Ratio: $0.421875 / 0.725 = 0.5819$.
2. Lower level: $\sigma_\downarrow = 0.421875 \cdot 0.5819 = 0.2455$.
3. Blend weights: $0.2455 / 0.725 = 0.3386$ on the current latent, $0.6614$ on $\hat{z}$.
4. Rescale: $0.578125 / 0.7545 = 0.7662$.
5. Fresh noise: $\sqrt{0.4219^2 - (0.2455 \cdot 0.7662)^2} = 0.3776$.

## In code

```python
import numpy as np

def shifted(S, m=np.exp(2.05), last=0.1):
    s = np.linspace(1, 0, S + 1)[:-1]
    s = m * s / (1 + (m - 1) * s)
    s = 1 - (1 - s) * (1 - last) / (1 - s[-1])     # stretch: last non-zero level = 0.1
    return np.r_[s, 0]

print("4 steps:", shifted(4).round(3))
print("steps above 0.5 out of 30:", (shifted(30)[:-1] > 0.5).sum())

def guide(cond, uncond, g=3.0, rescale=0.7):
    out = cond + (g - 1) * (cond - uncond)
    return out * (rescale * cond.std() / out.std() + 1 - rescale)
print("guided:", guide(np.array([1., -1.]), np.array([.5, -.5])).round(3))

def step(z, z_hat, s, s_next, eta, noise):
    if s_next == 0:
        return z_hat
    low = s_next * (1 + eta * (s_next / s - 1))
    z = low / s * z + (1 - low / s) * z_hat
    scale = (1 - s_next) / (1 - low)
    return scale * z + np.sqrt(max(s_next**2 - (low * scale)**2, 0)) * noise

distilled = [1.0, .99375, .9875, .98125, .975, .909375, .725, .421875, 0.0]
ideal = lambda z, s: np.tanh((1 - s) * z / s**2)   # data {-1, +1}, from Chapter 3
rng = np.random.default_rng(0)
start = rng.normal(size=20_000)
for eta in (0, 1):
    z = start.copy()
    for s, s_next in zip(distilled[:-1], distilled[1:]):
        z = step(z, ideal(z, s), s, s_next, eta, rng.normal(size=z.shape))
    print(f"eta={eta}  distance to data={np.abs(np.abs(z) - 1).mean():.4f}")
```

Output:

```text
4 steps: [1.    0.867 0.632 0.1   0.   ]
steps above 0.5 out of 30: 26
guided: [ 1.3 -1.3]
eta=0  distance to data=0.2620
eta=1  distance to data=0.2909
```

Neither setting reaches the data here, while the uniform 8-step schedule of [Chapter 3](ch-3-flow-matching.md) missed by only 0.001. The distilled list ends with one long jump from 0.42 to 0, which suits a network *trained* for that jump. This toy denoiser was not, so it answers with an average. **Use the distilled schedule only with the distilled model.** Fresh noise does not help in this simple case either: here there are no accumulated network errors for it to wash out.

## Key takeaways

- Shifted schedules spend most steps at high noise, where layout and motion are decided.
- Guidance trades extra model calls for prompt adherence; distillation removes that cost.
- The distilled path makes 11 DiT calls in total: 8 at low resolution and 3 at full resolution.
- LTX-2.5's distilled pipeline re-injects noise at each step instead of following a fixed path.

## References

**Peer-reviewed**

- **[1]** Peebles, W. & Xie, S. *Scalable Diffusion Models with Transformers.* ICCV 2023, pp. 4172–4182. [doi:10.1109/ICCV51070.2023.00387](https://doi.org/10.1109/ICCV51070.2023.00387)
- **[7]** Esser, P. et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* ICML 2024. [PMLR 235](https://proceedings.mlr.press/v235/esser24a.html)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M3]** Lightricks. *LTX-2: Efficient Joint Audio-Visual Foundation Model.* Preprint, 2026. [arXiv:2601.03233](https://arxiv.org/abs/2601.03233)
- **[B1]** Hugging Face blog. *State of open video generation models in Diffusers.* [huggingface.co/blog/video_gen](https://huggingface.co/blog/video_gen)

---

[← Chapter 5: Conditioning: Text, Images and Audio](ch-5-conditioning.md) | [Chapter 7: Latents to Pixels: The Diffusion Video Decoder →](ch-7-diffusion-decoder.md)
