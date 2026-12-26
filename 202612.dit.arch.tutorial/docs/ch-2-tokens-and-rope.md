# Chapter 2 — Latents to Tokens: Patchify and 3D RoPE

A transformer reads a list of vectors, not a 3D grid. This chapter turns the latent into that list and then gives each vector back its place in time and space with rotary position embeddings (RoPE).

## From grid to sequence

```mermaid
flowchart LR
  Z["Latent<br/>128 × 16 × 32 × 48"] --> F["Flatten grid<br/>24,576 × 128"]
  F --> L["Linear layer<br/>24,576 × 4,096"]
  L --> B["DiT blocks"]
  Z -.->|"grid coordinates"| R["3D RoPE angles<br/>time, height, width"]
  R -.->|"rotate Q and K"| B
```

![Latent grid to tokens, with 3D RoPE angles fed to the DiT blocks](images/ch-2-token-pipeline.svg)

Many DiTs merge 2×2 latent cells into one token (a patch size of 2) [1]. LTX uses **patch size 1** [M2]: every latent cell is a token, because the VAE already did the merging.

```text
latent grid f × h × w             token matrix U

 frame 0   frame 1                  row 0    (0,0,0)
 +--+--+   +--+--+                  row 1    (0,0,1)
 |0 |1 |   |4 |5 |                  row 2    (0,1,0)
 +--+--+   +--+--+     ----->       ...
 |2 |3 |   |6 |7 |                  row 7    (1,1,1)
 +--+--+   +--+--+                  width moves fastest, then height, then time
```

![Latent grid of two 2 × 2 frames flattened into an eight-row token matrix](images/ch-2-latent-to-tokens.svg)

## Formulas

**Token count.**

$$N = f \cdot h \cdot w$$

Self-attention compares every token with every other, so its cost grows with $N^2$.

**Rotary embedding.** Split a head's vector into pairs and rotate each pair by an angle set by the token's position $\tau$ [5]:

$$u_1 \leftarrow u_1 \cos\phi - u_2 \sin\phi, \qquad u_2 \leftarrow u_1 \sin\phi + u_2 \cos\phi, \qquad \phi = \omega \tau$$

Both updates use the old values of $u_1$ and $u_2$.

Rotating a query by $\phi_1$ and a key by $\phi_2$ changes their dot product by the difference $\phi_1 - \phi_2$ only. Attention therefore sees **relative** position, with no learned table.

**Three axes.** Each pair of dimensions is assigned to one axis (time, height or width), so different pairs answer "how far apart in time?" and "how far apart across?".

**LTX's variant** [M1]. Positions are first scaled to $[-1, 1]$ using a maximum $\tau_{\max}$ (20 seconds in time, 2,048 pixels in space). Frequencies grow geometrically from $\pi/2$ to $10000 \pi/2$:

$$\phi = \omega \left( \frac{2\tau}{\tau_{\max}} - 1 \right)$$

Time is measured in **seconds**, not frames, so the model is told the frame rate. Each token uses the middle of the span it covers.

## Running-example numbers

| | Stage 1 | Stage 2 |
|---|---|---|
| Tokens $N$ | 6,144 | 24,576 |
| Attention pairs $N^2$ | 37.7 million | 604 million |
| Pixels covered per token (on average) | 7,744 | 7,744 |

Doubling height and width gives 4× the tokens and **16×** the attention pairs. This is the main reason for generating at half resolution first.

RoPE dimensions: $d = 4096$ gives 2,048 pairs. Each axis gets $\lfloor 4096 / 6 \rfloor = 682$ of them. That uses 2,046 pairs, and the last 2 are left unrotated.

Time positions follow from the causal grid:

| Latent frame | Pixel frames covered | Middle | Seconds at 24 fps |
|---|---|---|---|
| 0 | 0 | 0.5 | 0.021 |
| 1 | 1 to 8 | 5 | 0.208 |
| 15 | 113 to 120 | 117 | 4.875 |

Frame 0 covers one pixel frame and the others cover eight, exactly as in [Chapter 1](ch-1-video-vae.md).

## Worked example: only the difference matters

Let the query and key both be $(1, 0)$. Rotate the query by 90° and the key by 30°:

- query → (cos 90°, sin 90°) = (0, 1)
- key → (cos 30°, sin 30°) = (0.866, 0.5)
- dot product = 0 · 0.866 + 1 · 0.5 = 0.5 = cos 60°

Move both tokens by another 40° (130° and 70°): the dot product is still cos 60° = 0.5.

## In code

```python
import numpy as np

C, f, h, w = 128, 16, 16, 24                       # stage 1
z = np.random.default_rng(0).normal(size=(C, f, h, w))
tokens = z.reshape(C, -1).T                        # (N, C), width fastest
back = tokens.T.reshape(C, f, h, w)
print(tokens.shape, np.array_equal(back, z))

start = np.maximum(0, np.arange(f) * 8 - 7)        # first pixel frame of each latent frame
end = np.arange(1, f + 1) * 8 - 7                  # one past the last
seconds = (start + end) / 2 / 24
print(seconds[[0, 1, 15]].round(3))

def rotate(u, phi):                                # u: (..., 2 * pairs)
    a, b = np.split(u, 2, axis=-1)
    return np.concatenate([a * np.cos(phi) - b * np.sin(phi),
                           a * np.sin(phi) + b * np.cos(phi)], axis=-1)

omega = 10000 ** np.linspace(0, 1, 4) * np.pi / 2  # 4 pairs instead of 682
angle = lambda t: omega * (2 * t / 20 - 1)
q, k = np.random.default_rng(1).normal(size=(2, 8))
for t in (0.5, 3.0):                               # same 0.25 s gap, different start
    print(round(rotate(q, angle(t)) @ rotate(k, angle(t + 0.25)), 6))
```

Output:

```text
(6144, 128) True
[0.021 0.208 4.875]
0.291634
0.291634
```

The two scores match: shifting both tokens in time changes nothing.

## Key takeaways

- One latent cell is one token. LTX needs no extra patch merging in the DiT.
- Attention cost grows with $N^2$: 4× the pixels per frame means 16× the pairs.
- 3D RoPE rotates queries and keys by angles from time, height and width, so attention sees relative position.
- Time is measured in seconds, which makes the frame rate an input to the model.

## References

**Peer-reviewed**

- **[1]** Peebles, W. & Xie, S. *Scalable Diffusion Models with Transformers.* ICCV 2023, pp. 4172–4182. [doi:10.1109/ICCV51070.2023.00387](https://doi.org/10.1109/ICCV51070.2023.00387)
- **[5]** Su, J. et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing 568, 127063, 2024. [doi:10.1016/j.neucom.2023.127063](https://doi.org/10.1016/j.neucom.2023.127063)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M2]** Hugging Face Diffusers. *LTX-2.5 conversion script*, which records the released hyperparameters. [GitHub](https://github.com/huggingface/diffusers/blob/main/scripts/convert_ltx2_to_diffusers.py)

---

[← Chapter 1: Pixels to Latents: The Causal Video VAE](ch-1-video-vae.md) | [Chapter 3: Noise to Video: Flow Matching →](ch-3-flow-matching.md)
