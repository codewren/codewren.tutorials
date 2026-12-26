# Chapter 1 — Pixels to Latents: The Causal Video VAE

Our clip holds 571 million pixel values. Attention over anything near that size is impossible, so the first network, a **variational autoencoder (VAE)**, learns to pack the clip into a small latent grid. This idea, running diffusion in a learned latent space, is what made high-resolution generation practical [2]. This chapter shows how the packing works and why time is treated differently from space.

## The encoder at a glance

```mermaid
flowchart LR
  X["Video<br/>3 × 121 × 1024 × 1536"] --> P["Patchify 4×4<br/>48 × 121 × 256 × 384"]
  P --> A["÷2 space<br/>256 × 121 × 128 × 192"]
  A --> B["÷2 time<br/>512 × 61 × 128 × 192"]
  B --> C["÷2 time and space<br/>1024 × 31 × 64 × 96"]
  C --> D["÷2 time and space<br/>1024 × 16 × 32 × 48"]
  D --> Z["Mean and normalize<br/>128 × 16 × 32 × 48"]
```

![Video VAE encoder shapes, from pixels to normalized latent](images/ch-1-vae-encoder.svg)

Shapes read channels × frames × height × width. Causal 3D convolution blocks sit between the resizing steps. Space shrinks by $4 \cdot 2 \cdot 2 \cdot 2 = 32$ and time by $2 \cdot 2 \cdot 2 = 8$.

The resizing steps lose nothing by themselves: they use **space-to-depth**, which moves neighbouring pixels into channels.

```text
one channel, 4 × 4            four channels, 2 × 2 each

 a b | c d                     a c    b d    e g    f h
 e f | g h        ----->       i k    j l    m o    n p
 ---------
 i j | k l
 m n | o p
```

![Space-to-depth: a 4 × 4 one-channel grid rearranged into four 2 × 2 channels](images/ch-1-space-to-depth.svg)

Real compression happens where a convolution must then squeeze those channels.

## Formulas

**Grid size.** The first frame gets a latent frame of its own, and each later group of $s_t$ frames shares one:

$$f = 1 + \frac{T - 1}{s_t}, \qquad h = \frac{H}{s_x}, \qquad w = \frac{W}{s_x}$$

So $T$ must be one more than a multiple of 8: 1, 9, 17, …, 121. A single image is the case $T = 1$, which lets one network handle both images and video.

**Compression ratio.**

$$\rho = \frac{3 T H W}{C f h w}$$

**Causality.** A latent frame may depend only on current and earlier pixel frames. Convolutions pad with copies of the first frame at the start and never look ahead. That is why the first latent frame can encode a still image, which image-to-video relies on ([Chapter 5](ch-5-conditioning.md)). CogVideoX uses the same causal design [4].

**Normalization.** Channels have different ranges, so each is standardized with statistics saved in the checkpoint. For channel $j$:

$$z_j = \frac{\mathcal{E}(x)_j - \mu_j}{\delta_j}$$

This matters later: diffusion mixes $z$ with unit-variance noise, so $z$ should have about unit variance too.

**Training loss.** A VAE balances reconstruction against a KL term that keeps the latent close to a standard Gaussian [3]:

$$\mathcal{L} = \mathcal{L}_{\text{rec}} + \lambda \mathcal{L}_{\text{KL}}$$

The encoder predicts a mean and a variance. LTX uses **one variance shared by all 128 channels**; the LTX-Video paper reports that with separate variances, some channels collapse to noise and carry no information [M4]. At inference the variance is discarded and only the mean is used.

## Running-example numbers

| | Pixels | Latent | Ratio |
|---|---|---|---|
| Stage 1 | 142,737,408 values | 786,432 values | 181.5 |
| Stage 2 | 570,949,632 values | 3,145,728 values | 181.5 |

For long clips $\rho$ approaches $3 \cdot 8 \cdot 32 \cdot 32 / 128 = 192$, the "1:192" quoted for the LTX family [M4]. Ours is lower because the first frame gets a whole latent frame to itself.

The trade-off is wide channels. Many video VAEs use 8×8 spatial compression with 16 channels and then merge 2×2 latent cells into a token. LTX does all of that work inside the VAE: 32×32 with 128 channels. The DiT gets fewer, denser tokens, and the decoder has more detail to restore. [Chapter 7](ch-7-diffusion-decoder.md) deals with that cost.

## Worked example: causal downsampling by hand

Take one pixel over five frames: `[2, 4, 6, 8, 10]`. Halve time once.

1. Duplicate the first frame: `[2, 2, 4, 6, 8, 10]`.
2. Average pairs: $(2+2)/2 = 2$, $(4+6)/2 = 5$, $(8+10)/2 = 9$.

The result `[2, 5, 9]` has $1 + (5-1)/2 = 3$ frames, and the first value depends only on the first frame. This is the skip path of LTX's downsampling layer when the channel count stays the same; a learned convolution is added to it [M1].

Now normalize the value 5 with $\mu_j = 1$ and $\delta_j = 2$: $(5 - 1)/2 = 2$.

## In code

```python
import numpy as np

def latent_shape(T, H, W, s_t=8, s_x=32, C=128):
    assert (T - 1) % s_t == 0 and H % s_x == 0 and W % s_x == 0
    return C, 1 + (T - 1) // s_t, H // s_x, W // s_x

for T, H, W in [(1, 1024, 1536), (121, 512, 768), (121, 1024, 1536)]:
    z = latent_shape(T, H, W)
    print((3, T, H, W), "->", z, "ratio", 3 * T * H * W / np.prod(z))

def halve_time(v):                      # causal: repeat frame 0, average pairs
    return np.r_[v[:1], v].reshape(-1, 2).mean(axis=1)

v = np.array([2., 4., 6., 8., 10.])
print(halve_time(v))
v[3:] = 99                              # change the last two frames:
print(halve_time(v))                    # earlier outputs stay the same

frames = np.arange(121.)
for _ in range(3):
    frames = halve_time(frames)
    print(len(frames), "frames")
```

Output:

```text
(3, 1, 1024, 1536) -> (128, 1, 32, 48) ratio 24.0
(3, 121, 512, 768) -> (128, 16, 16, 24) ratio 181.5
(3, 121, 1024, 1536) -> (128, 16, 32, 48) ratio 181.5
[2. 5. 9.]
[ 2.  5. 99.]
61 frames
31 frames
16 frames
```

Changing the last two frames leaves the earlier outputs untouched, which is causality. Halving 121 frames three times gives 16. A single image is compressed only 24×, because it gains nothing from the time axis.

## Key takeaways

- The encoder maps $3 \times T \times H \times W$ to $128 \times f \times h \times w$, with 8× in time and 32× per spatial axis.
- Frame counts must be one more than a multiple of 8, because the first frame is encoded alone.
- Causal convolutions make images and videos share one latent space.
- Per-channel normalization prepares latents for mixing with unit noise.
- According to the conversion script, the LTX-2.5 encoder is byte-identical to the LTX-2.3 one [M2]. The new part is the decoder.

## References

**Peer-reviewed**

- **[2]** Rombach, R. et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022, pp. 10674–10685. [doi:10.1109/CVPR52688.2022.01042](https://doi.org/10.1109/CVPR52688.2022.01042)
- **[3]** Kingma, D. P. & Welling, M. *Auto-Encoding Variational Bayes.* ICLR 2014. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- **[4]** Yang, Z. et al. *CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer.* ICLR 2025. [arXiv:2408.06072](https://arxiv.org/abs/2408.06072)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M2]** Hugging Face Diffusers. *LTX-2.5 conversion script*, which records the released hyperparameters. [GitHub](https://github.com/huggingface/diffusers/blob/main/scripts/convert_ltx2_to_diffusers.py)
- **[M4]** Lightricks. *LTX-Video: Realtime Video Latent Diffusion.* Preprint, 2025. [arXiv:2501.00103](https://arxiv.org/abs/2501.00103)

---

[← Chapter 0: Overview](ch-0-overview.md) | [Chapter 2: Latents to Tokens: Patchify and 3D RoPE →](ch-2-tokens-and-rope.md)
