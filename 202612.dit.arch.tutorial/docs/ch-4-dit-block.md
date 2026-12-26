# Chapter 4 — Inside the DiT Block

The DiT is a stack of 48 identical blocks. Each one lets tokens look at each other, read the prompt, and then think alone, while a set of dials tells the block how noisy its input is. This chapter opens one block.

## One block, video stream

```mermaid
flowchart LR
  U["Token states"] --> S["Self-attention<br/>+ 3D RoPE"]
  S --> T["Cross-attention<br/>to text"]
  T --> A["Cross-attention<br/>to audio"]
  A --> F["Feed-forward<br/>4,096 to 16,384 to 4,096"]
  F --> O["To next block"]
  N["Noise level"] --> M["adaLN-single<br/>scale, shift, gate"]
  M -.-> S
  M -.-> T
  M -.-> A
  M -.-> F
```

![One DiT block: attention and feed-forward layers, each modulated by the noise level](images/ch-4-dit-block.svg)

Every sub-layer is residual: it adds a correction to the token states instead of replacing them. LTX-2 runs a narrower audio stream (width 2,048) beside this one, with the same layout.

## Formulas

**Normalize.** Each token is divided by its root mean square (RMSNorm), with no learned parameters:

$$\mathrm{norm}(u) = \frac{u}{\sqrt{\frac{1}{d}\sum_j u_j^2}}$$

where $j$ runs over the $d$ entries of $u$. Below, $\odot$ means entry-by-entry multiplication.

**Modulate.** The noise level controls each sub-layer through a scale $\gamma$, a shift $\beta$ and a gate $\alpha$:

$$u \leftarrow u + \alpha \odot \mathrm{layer}\big( (1 + \gamma) \odot \mathrm{norm}(u) + \beta \big)$$

This is **adaptive layer norm (adaLN)**. The DiT paper compared ways to inject the noise level, and adaLN with gates starting at zero worked best [1]. The gate lets a block do little at noise levels where it is not useful.

**Share the modulation network.** In the original DiT, every block has its own network that turns $\sigma$ into dials. PixArt-α computes them once for the whole model and gives each block only a small learned offset table [8]. LTX does the same (**adaLN-single**), with 9 vectors per block: scale, shift and gate for self-attention, text cross-attention and feed-forward.

**Attention.** Each of the $n$ heads computes

$$\mathrm{attention}(Q, K, V) = \mathrm{softmax}\left( \frac{Q K^\top}{\sqrt{d_k}} \right) V$$

For self-attention, $Q$, $K$ and $V$ all come from $U$. For cross-attention, $Q$ comes from the video and $K, V$ from text or audio.

LTX-2.5 adds two refinements [M1][M2]:

- **QK-norm:** queries and keys pass through RMSNorm before RoPE, which keeps scores in a stable range.
- **Gated heads:** each head's output is multiplied by $2 \cdot \mathrm{sigmoid}$ of a value predicted from the token, so a token can turn a head down to 0 or up to 2.

**Feed-forward.** Two linear layers with a GELU between them, applied to each token alone. In LTX-2.5 the video version has no bias terms.

## Running-example numbers

Counting weights from the published layer shapes:

| Per block, video stream | Parameters |
|---|---|
| Self-attention | 67.3 million |
| Text cross-attention | 67.3 million |
| Audio-to-video cross-attention | 25.3 million |
| Feed-forward | 134.2 million |
| Modulation tables | 0.07 million |
| **Total** | **294.1 million** |

Multiplying by 48 gives **14.1 billion**, matching the 14B video stream in the LTX-2 paper [M3]. The audio stream's blocks add 4.4 billion. With input, output and modulation layers, the DiT totals **19.0 billion**.

Where does "22B" come from? The text connectors ([Chapter 5](ch-5-conditioning.md)) add 2.0 billion by the same count, and the projection that feeds them plausibly supplies most of the rest. This breakdown is our reconstruction, not a published one.

**What adaLN-single saves.** A separate modulation layer per block would cost $48 \times 151.0$ million = 7.25 billion parameters. One shared layer plus the tables costs 152.8 million.

**Self-attention memory.** At stage 2, one layer has 604 million token pairs per head. Fused attention kernels compute these without ever storing the full matrix.

## Worked example: one modulated token

Let $u = (3, 4)$, $\gamma = 0.5$, $\beta = 0.1$, $\alpha = 0.2$, and let the layer be the identity.

1. Root mean square: $\sqrt{(9 + 16)/2} = 3.536$.
2. Normalize: $(0.849, 1.131)$.
3. Scale and shift: $1.5 \cdot 0.849 + 0.1 = 1.373$ and $1.5 \cdot 1.131 + 0.1 = 1.797$.
4. Gate and add: $(3 + 0.2 \cdot 1.373, 4 + 0.2 \cdot 1.797) = (3.275, 4.359)$.

With $\alpha = 0$ the block returns $(3, 4)$ unchanged.

**Attention in one line.** If a token's scores against two values are $\ln 3$ and $0$, softmax gives weights $3/4$ and $1/4$. For values 8 and 4 the output is $0.75 \cdot 8 + 0.25 \cdot 4 = 7$.

## In code

A complete single-stream block with random weights. RoPE is left out to keep it short.

```python
import numpy as np
rng = np.random.default_rng(0)
N, M, d, n = 6, 4, 16, 2                           # tiny: 6 video tokens, 4 text tokens

norm = lambda u: u / np.sqrt((u**2).mean(-1, keepdims=True) + 1e-6)
gelu = lambda u: 0.5 * u * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u**3)))
lin = lambda i, o: rng.normal(size=(i, o)) / np.sqrt(i)

def make_attention():
    q, k, v, out, gate = lin(d, d), lin(d, d), lin(d, d), lin(d, d), lin(d, n)
    def attend(u, ctx):
        split = lambda t: t.reshape(len(t), n, -1).transpose(1, 0, 2)
        Q, K, V = split(norm(u @ q)), split(norm(ctx @ k)), split(ctx @ v)
        s = Q @ K.transpose(0, 2, 1) / np.sqrt(d // n)
        p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        heads = (p @ V).transpose(1, 0, 2)         # (tokens, heads, d_k)
        heads = heads * (2 / (1 + np.exp(-(u @ gate))))[..., None]
        return heads.reshape(len(u), d) @ out
    return attend

self_attn, text_attn = make_attention(), make_attention()
up, down = lin(d, 4 * d), lin(4 * d, d)

def block(u, text, dials):                         # dials: 3 sub-layers x (scale, shift, gate)
    layers = (lambda t: self_attn(t, t), lambda t: text_attn(t, text), lambda t: gelu(t @ up) @ down)
    for layer, (scale, shift, gate) in zip(layers, dials):
        u = u + gate * layer((1 + scale) * norm(u) + shift)
    return u

U, text = rng.normal(size=(N, d)), rng.normal(size=(M, d))
dials = rng.normal(size=(3, 3, d)) * 0.1
print(block(U, text, dials).shape)
dials[:, 2] = 0                                    # close all gates
print(np.array_equal(block(U, text, dials), U))
```

Output:

```text
(6, 16)
True
```

With the gates closed the block is the identity, whatever the other weights are.

## Key takeaways

- A block is self-attention, text cross-attention, audio cross-attention and feed-forward, all residual.
- The noise level enters through scale, shift and gate vectors, not as an extra token.
- adaLN-single shares one modulation network across blocks and saves about 7 billion parameters here.
- Published layer shapes reproduce the official 14B figure for the video stream.

## References

**Peer-reviewed**

- **[1]** Peebles, W. & Xie, S. *Scalable Diffusion Models with Transformers.* ICCV 2023, pp. 4172–4182. [doi:10.1109/ICCV51070.2023.00387](https://doi.org/10.1109/ICCV51070.2023.00387)
- **[8]** Chen, J. et al. *PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis.* ICLR 2024. [arXiv:2310.00426](https://arxiv.org/abs/2310.00426)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M2]** Hugging Face Diffusers. *LTX-2.5 conversion script*, which records the released hyperparameters. [GitHub](https://github.com/huggingface/diffusers/blob/main/scripts/convert_ltx2_to_diffusers.py)
- **[M3]** Lightricks. *LTX-2: Efficient Joint Audio-Visual Foundation Model.* Preprint, 2026. [arXiv:2601.03233](https://arxiv.org/abs/2601.03233)

---

[← Chapter 3: Noise to Video: Flow Matching](ch-3-flow-matching.md) | [Chapter 5: Conditioning: Text, Images and Audio →](ch-5-conditioning.md)
