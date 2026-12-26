# Chapter 5 — Conditioning: Text, Images and Audio

So far the DiT makes *some* video. This chapter covers the inputs that make it *your* video: a prompt, an optional first frame, and the soundtrack generated alongside. Each uses a different mechanism.

## Three ways in

```mermaid
flowchart LR
  subgraph Text["Prompt"]
    direction LR
    P["1,024 token slots"] --> G["Gemma 4 12B<br/>features from all layers"] --> X["Projection"] --> K["Connector<br/>8 blocks"]
  end
  subgraph Image["First frame"]
    direction LR
    I["Image"] --> E["VAE encoder"] --> C["Clean tokens<br/>noise mask 0"]
  end
  subgraph Audio["Soundtrack"]
    direction LR
    N["Audio tokens<br/>25 per second"] --> S["Audio stream"]
  end
  K -->|"cross-attention"| D["Video stream of the DiT"]
  C -->|"replace tokens"| D
  S <-->|"cross-attention<br/>both directions"| D
```

![Three conditioning paths into the video stream: prompt, first frame and soundtrack](images/ch-5-conditioning.svg)

## Formulas

### Text: cross-attention

A language model reads the prompt, and the DiT's video tokens query the result in every block. Conditioning a latent diffusion model through cross-attention goes back to [2].

LTX prepares the text in three steps [M1][M3]:

1. **Features from every layer.** Gemma's hidden states from all layers are normalized, concatenated and projected to the DiT width. Early layers hold wording and sound, later ones hold meaning, and speech generation needs both.
2. **A connector.** Gemma reads left to right, so early words cannot see later ones. Eight extra transformer blocks with two-way attention fix that.
3. **Thinking tokens.** Prompts are padded to 1,024 slots. The padding is replaced with 128 learned vectors, repeated as needed [M2], which the connector can use as scratch space.

Video and audio get separate projections and connectors. In the cross-attention formula of [Chapter 4](ch-4-dit-block.md), $Q$ has $N$ rows and $K, V$ have $M$ rows, so the cost is $N \cdot M$ rather than $N^2$.

### Images: a noise level per token

Image-to-video needs no new layers. Because the VAE is causal, one image encodes to exactly one latent frame ([Chapter 1](ch-1-video-vae.md)). Put those tokens in place of latent frame 0 and tell the model they are already clean.

Each token gets a mask value $a$, and its own noise level:

$$\sigma_{\text{token}} = a \sigma$$

Tokens with $a = 0$ are treated as clean and tokens with $a = 1$ are generated. After each prediction, the known content is put back, where $z$ is the encoded image:

$$\hat{z} \leftarrow a \hat{z} + (1 - a) z$$

Values in between allow small changes: a conditioning strength of 0.95 means $a = 0.05$. This works because the adaLN dials can differ from token to token.

### Audio: a second stream

Sound and picture are generated together. The audio stream has its own, narrower blocks, and the two exchange information in every block through cross-attention in both directions [M3].

RoPE [5] in these layers uses **time only**. An audio token has a moment but no place in the image, so matching happens by time: a door slam lines up with the frame where the door closes.

## Running-example numbers

| Conditioning | Tokens | How it is used |
|---|---|---|
| Text | $M = 1024$ | Cross-attention: 6.3 million pairs in stage 1, 25.2 million in stage 2 |
| First frame, stage 1 | $16 \cdot 24 = 384$ | 6.25% of the 6,144 video tokens |
| First frame, stage 2 | $32 \cdot 48 = 1536$ | 6.25% of the 24,576 video tokens |
| Audio | $A = 126$ | 5.04 s × 25 tokens per second |

One latent video frame spans 8/24 = 0.333 s, or about 8.3 audio tokens.

## Worked example: masking by hand

The sampler is at $\sigma = 0.725$. Take one token of the supplied first frame and one token to generate.

| | First-frame token | Generated token |
|---|---|---|
| Mask $a$ | 0.05 | 1 |
| Its noise level | $0.05 \cdot 0.725 = 0.03625$ | 0.725 |
| Model's $\hat{z}$ | 0.60 | 0.60 |
| Known $z$ | 1.00 | none |
| After blending | $0.05 \cdot 0.60 + 0.95 \cdot 1.00 = 0.98$ | 0.60 |

The first-frame token changes by only 0.02; the generated token takes the model's answer in full.

## In code

```python
import numpy as np
rng = np.random.default_rng(0)

f, h, w, C = 16, 16, 24, 8                         # stage 1 grid, 8 channels for brevity
image = rng.normal(size=(h * w, C))                # tokens of the encoded first frame
noise = rng.normal(size=(f * h * w, C))

a = np.ones((f * h * w, 1)); a[: h * w] = 0        # latent frame 0 is given
known = np.zeros_like(noise); known[: h * w] = image

z = a * noise + (1 - a) * known                    # start: clean first frame, noise elsewhere
sigma = 0.725
print("noise levels in use:", np.unique(a * sigma))

z_hat = rng.normal(size=z.shape)                   # stand-in for the DiT's clean estimate
z_hat = a * z_hat + (1 - a) * known
print("first frame kept:", np.array_equal(z_hat[: h * w], image))
print("share of given tokens:", 1 - a.mean())

seconds = 121 / 24
print("audio tokens:", round(seconds * 16000 / 160 / 4))
```

Output:

```text
noise levels in use: [0.    0.725]
first frame kept: True
share of given tokens: 0.0625
audio tokens: 126
```

## Key takeaways

- **Text** enters through cross-attention, after a connector that adds two-way context and thinking tokens.
- **Images** enter as clean tokens with their own noise level. No extra parameters are needed.
- **Audio** is generated jointly, and the streams are aligned by time-only RoPE.
- LTX-2.5 needs its own fine-tuned Gemma 4 encoder. The stock Gemma release is not a substitute [M1]. It is tuned to keep every detail of long prompts [B2].

## References

**Peer-reviewed**

- **[2]** Rombach, R. et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022, pp. 10674–10685. [doi:10.1109/CVPR52688.2022.01042](https://doi.org/10.1109/CVPR52688.2022.01042)
- **[5]** Su, J. et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing 568, 127063, 2024. [doi:10.1016/j.neucom.2023.127063](https://doi.org/10.1016/j.neucom.2023.127063)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M2]** Hugging Face Diffusers. *LTX-2.5 conversion script*, which records the released hyperparameters. [GitHub](https://github.com/huggingface/diffusers/blob/main/scripts/convert_ltx2_to_diffusers.py)
- **[M3]** Lightricks. *LTX-2: Efficient Joint Audio-Visual Foundation Model.* Preprint, 2026. [arXiv:2601.03233](https://arxiv.org/abs/2601.03233)
- **[B2]** ComfyUI blog. *LTX-2.5 day-0 support in ComfyUI.* [blog.comfy.org](https://blog.comfy.org/p/ltx-25-day-0-support-in-comfyui)

---

[← Chapter 4: Inside the DiT Block](ch-4-dit-block.md) | [Chapter 6: Sampling: Schedules, Guidance and Two Stages →](ch-6-sampling.md)
