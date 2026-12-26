# Chapter 0 — Overview

This tutorial takes one real model, Lightricks' open-weights **LTX-2.5** (22B), and follows a video through it: pixels are compressed to a latent, a Diffusion Transformer (DiT) turns noise into a clean latent, and a second, smaller diffusion model turns that latent back into pixels.

It is written for engineers who know basic linear algebra and have met a transformer before. No diffusion background is needed. Snippets use only NumPy and run on a laptop; you do not need the weights.

## The pipeline

```mermaid
flowchart LR
  P["Prompt"] --> G["Text encoder<br/>Gemma 4 12B + connector"]
  I["First frame<br/>(optional)"] --> E["Video VAE encoder<br/>Ch 1"]
  Z["Gaussian noise"] --> T
  subgraph DiT["Denoising loop, Ch 2 to 6"]
    direction LR
    T["Tokens<br/>+ 3D RoPE"] --> B["48 DiT blocks"] --> S["Sampler step"]
    S -->|"repeat"| T
  end
  G --> B
  E --> T
  S --> D["Diffusion video decoder<br/>Ch 7"]
  D --> V["Video"]
```

![Full pipeline from prompt, first frame and noise to video](images/ch-0-pipeline.svg)

LTX-2.5 also generates a synchronized soundtrack in the same pass. This tutorial follows the video path and covers audio only where it touches video ([Chapter 5](ch-5-conditioning.md)).

## Chapters

| # | Chapter | Question it answers |
|---|---|---|
| 0 | [Overview](ch-0-overview.md) | What are we building, and which symbols do we use? |
| 1 | [Pixels to Latents: The Causal Video VAE](ch-1-video-vae.md) | How does a clip shrink by about 192×? |
| 2 | [Latents to Tokens: Patchify and 3D RoPE](ch-2-tokens-and-rope.md) | How does a latent grid become a sequence with positions? |
| 3 | [Noise to Video: Flow Matching](ch-3-flow-matching.md) | What does the network predict, and why does that produce video? |
| 4 | [Inside the DiT Block](ch-4-dit-block.md) | What happens inside each of the 48 blocks? |
| 5 | [Conditioning: Text, Images and Audio](ch-5-conditioning.md) | How do a prompt, a first frame and a soundtrack steer the result? |
| 6 | [Sampling: Schedules, Guidance and Two Stages](ch-6-sampling.md) | How do we go from noise to a clean latent in few steps? |
| 7 | [Latents to Pixels: The Diffusion Video Decoder](ch-7-diffusion-decoder.md) | Why is the decoder itself a diffusion model? |
| 8 | [End to End: Budget and a Mini Pipeline](ch-8-end-to-end.md) | What does a full run cost, and how do the parts connect? |
| 9 | [FAQ](ch-9-faq.md) | Why is the decoder so complex, and do other models do the same? |

Read them in order the first time. If you already know diffusion, Chapters 1, 4 and 7 hold most of what is specific to LTX-2.5.

## The running example

Every chapter uses the same clip, which matches the default settings of the distilled pipeline: **121 frames at 1024×1536 and 24 fps**, about 5 seconds. The pipeline first generates it at half resolution (stage 1), then refines it at full resolution (stage 2).

| Quantity | Stage 1 | Stage 2 |
|---|---|---|
| Pixels $T \times H \times W$ | 121 × 512 × 768 | 121 × 1024 × 1536 |
| Latent grid $f \times h \times w$ | 16 × 16 × 24 | 16 × 32 × 48 |
| Video tokens $N$ | 6,144 | 24,576 |
| Denoising steps $S$ (distilled) | 8 | 3 |

## Three facts to keep in mind

- **"8× compressed" describes time only.** The latent has 8× fewer frames, and is also 32× smaller in height and 32× smaller in width. With 128 channels, that is about 192× fewer numbers overall.
- **The decoder is a diffusion model.** LTX-2.5 replaces the usual deterministic VAE decoder with one that starts from pixel noise. A lighter convolutional decoder is also published.
- **One set of latents, two decoders.** Both decoders read the same latent space, so the choice does not affect the DiT.

## Notation

These are the only symbols used in the formulas. Each has one meaning throughout.

| Symbol | Meaning | LTX-2.5 value |
|---|---|---|
| $T, H, W$ | Frames, height and width in pixels | 121, 1024, 1536 |
| $f, h, w$ | Frames, height and width of the latent grid | 16, 32, 48 |
| $s_t, s_x$ | Compression factor in time, and in each spatial axis | 8, 32 |
| $C$ | Latent channels | 128 |
| $\rho$ | Compression ratio: pixel values divided by latent values | 181.5 here, 192 for long clips |
| $x, z$ | Clean video in pixels; clean normalized latent | |
| $\mathcal{E}, \mathcal{D}$ | Encoder; decoder | |
| $\mu_j, \delta_j$ | Mean and standard deviation of latent channel $j$ | stored in the checkpoint |
| $\epsilon$ | Gaussian noise, independent with unit variance | |
| $\sigma$ | Noise level: 0 is clean, 1 is pure noise | |
| $z_\sigma, x_\sigma$ | Latent, or pixels, mixed with noise at level $\sigma$ | |
| $v$ | Velocity, the direction from clean data to noise | |
| $\hat{v}, \hat{z}, \hat{x}$ | Network estimates of $v$, $z$, $x$ | |
| $j$ | Index of a channel or vector entry | |
| $S, i$ | Number of sampling steps; step index | |
| $N, A, M$ | Number of video, audio and text tokens | 24,576, 126, 1,024 |
| $d$ | Width of a video token inside the DiT | 4,096 |
| $n, d_k$ | Attention heads; width of one head | 32, 128 |
| $B$ | Number of DiT blocks | 48 |
| $U, u$ | Matrix of token states ($N \times d$); one row of it | |
| $Q, K, V$ | Query, key and value matrices | |
| $\tau, \tau_{\max}$ | Position of a token along one axis; largest position expected | seconds or pixels; 20 s or 2,048 px |
| $\omega, \phi$ | Rotary frequency; resulting rotation angle | |
| $\gamma, \beta, \alpha$ | Scale, shift and gate that adapt a block to $\sigma$ | |
| $c, \varnothing$ | Prompt conditioning; negative (or empty) prompt | |
| $a$ | Per-token noise mask: 1 generates the token, 0 keeps it fixed | |
| $g$ | Guidance scale | 3 for video in the guided pipeline |
| $m$ | Schedule shift factor | 7.77 by default |
| $\eta, \sigma_\downarrow$ | Fraction of fresh noise per step; the lower level reached before adding it | 1 (distilled) |
| $y$ | Context volume that the decoder builds from the latent | 256 channels |
| $k_t, k_h, k_w$ | Attention window size in the decoder | 11, 11, 11 in the last stage |
| $\mathcal{L}, \mathbb{E}, \lambda$ | Training loss; expectation; loss weight | |

## Where the facts come from

The weights sit behind a license agreement, so this tutorial does not read them. Architecture details come from two public sources: the official reference code **[M1]** and the Diffusers conversion script **[M2]**, which records the hyperparameters of the released checkpoint. Where they differ, the text follows **[M2]** and says so.

Two limits are worth knowing:

- We found no technical report for LTX-2.5. The LTX-2 paper **[M3]** describes the previous generation, and its training recipe may not match 2.5.
- Parameter counts are our own arithmetic from the published layer shapes, not vendor figures, unless stated.

## Key takeaways

- A text-to-video model is three networks: an encoder/decoder pair, a text encoder and a DiT.
- The DiT never sees pixels. It works on 6,144 or 24,576 tokens instead of 190 million pixel positions.
- LTX-2.5 uses diffusion twice: in latent space to create content, and in pixel space to render detail.

These ten papers are the backbone of the tutorial. Each chapter lists the ones it uses, with the same numbers.

## References

**Peer-reviewed**

- **[1]** Peebles, W. & Xie, S. *Scalable Diffusion Models with Transformers.* ICCV 2023, pp. 4172–4182. [doi:10.1109/ICCV51070.2023.00387](https://doi.org/10.1109/ICCV51070.2023.00387)
- **[2]** Rombach, R. et al. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022, pp. 10674–10685. [doi:10.1109/CVPR52688.2022.01042](https://doi.org/10.1109/CVPR52688.2022.01042)
- **[3]** Kingma, D. P. & Welling, M. *Auto-Encoding Variational Bayes.* ICLR 2014. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- **[4]** Yang, Z. et al. *CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer.* ICLR 2025. [arXiv:2408.06072](https://arxiv.org/abs/2408.06072)
- **[5]** Su, J. et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing 568, 127063, 2024. [doi:10.1016/j.neucom.2023.127063](https://doi.org/10.1016/j.neucom.2023.127063)
- **[6]** Lipman, Y. et al. *Flow Matching for Generative Modeling.* ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- **[7]** Esser, P. et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* ICML 2024. [PMLR 235](https://proceedings.mlr.press/v235/esser24a.html)
- **[8]** Chen, J. et al. *PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis.* ICLR 2024. [arXiv:2310.00426](https://arxiv.org/abs/2310.00426)
- **[9]** Hassani, A. et al. *Neighborhood Attention Transformer.* CVPR 2023, pp. 6185–6194. [doi:10.1109/CVPR52729.2023.00599](https://doi.org/10.1109/CVPR52729.2023.00599)
- **[10]** Zhao, L. et al. *Epsilon-VAE: Denoising as Visual Decoding.* ICML 2025. [PMLR 267](https://proceedings.mlr.press/v267/zhao25w.html)

**Model sources and blogs** (not peer-reviewed)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M2]** Hugging Face Diffusers. *LTX-2.5 conversion script*, which records the released hyperparameters. [GitHub](https://github.com/huggingface/diffusers/blob/main/scripts/convert_ltx2_to_diffusers.py)
- **[M3]** Lightricks. *LTX-2: Efficient Joint Audio-Visual Foundation Model.* Preprint, 2026. [arXiv:2601.03233](https://arxiv.org/abs/2601.03233)
- **[M4]** Lightricks. *LTX-Video: Realtime Video Latent Diffusion.* Preprint, 2025. [arXiv:2501.00103](https://arxiv.org/abs/2501.00103)
- **[B1]** Hugging Face blog. *State of open video generation models in Diffusers.* [huggingface.co/blog/video_gen](https://huggingface.co/blog/video_gen)
- **[B2]** ComfyUI blog. *LTX-2.5 day-0 support in ComfyUI.* [blog.comfy.org](https://blog.comfy.org/p/ltx-25-day-0-support-in-comfyui)

---

[Chapter 1: Pixels to Latents: The Causal Video VAE →](ch-1-video-vae.md)
