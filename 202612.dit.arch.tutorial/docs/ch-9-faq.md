# Chapter 9 — FAQ

Questions that come up after reading the main chapters. The answers draw on published papers, released code and weights, checked in December 2026.

- [Q0. Which part does what, and when does it run?](#q0-which-part-does-what-and-when-does-it-run)
- [Q1. Why is the decoder so much more complex than the encoder?](#q1-why-is-the-decoder-so-much-more-complex-than-the-encoder)
- [Q2. Is a diffusion VAE decoder common practice, or only LTX-2.5?](#q2-is-a-diffusion-vae-decoder-common-practice-or-only-ltx-25)

## Q0. Which part does what, and when does it run?

**Short answer:** the DiT runs many times and only ever sees latents. The VAE decoder runs once, at the end, and turns the final latent into video.

```mermaid
flowchart LR
  I["First frame<br/>(optional)"] -.-> E["VAE encoder<br/>only with an image"]
  E -.->|"clean tokens"| L["Noisy latent"]
  N["Random noise"] --> L
  subgraph Loop["Denoising loop: latents only"]
    direction LR
    L --> T["DiT<br/>every step"] --> S["Sampler step<br/>slightly cleaner latent"]
    S -->|"repeat"| L
  end
  S -->|"after the last step"| F["Final latent"]
  F --> D["VAE decoder<br/>once"]
  D --> V["Video"]
```

![Which part runs when: the DiT loops over latents, and the VAE decoder runs once at the end](images/ch-9-who-runs-when.svg)

| Part | When it runs | Input → output |
|---|---|---|
| VAE encoder | In training; at inference only if you supply an image or video | Pixels → latent |
| DiT | Every denoising step | Noisy latent → predicted velocity |
| Sampler | Every denoising step | Latent and velocity → slightly cleaner latent |
| VAE decoder | Once, after the last step | Final latent → video |

- **Text-to-video does not use the encoder.** It starts from noise that already has the latent's shape.
- **Every step yields a latent of the same shape** within a stage. Only the last one is normally decoded.
- **Step counts vary.** Full models typically take tens of steps, such as 30 in LTX's guided pipeline. The distilled LTX-2.5 pipeline takes 8, enlarges the latent 2× in height and width, then takes 3 more ([Chapter 6](ch-6-sampling.md)).

**Do not confuse the two diffusion networks in LTX-2.5:**

| | DiT | Diffusion VAE decoder |
|---|---|---|
| Works on | Latents | Pixels |
| Job | Create the content | Render the finished latent |
| Steps (distilled) | 8 + 3 | 1 |
| In other video models | Standard | Usually a plain convolutional network |

Q1 and Q2 are about the **VAE decoder**, not the DiT.

## Q1. Why is the decoder so much more complex than the encoder?

**Short answer:** the encoder discards information, and the decoder has to invent a plausible replacement. The second job is harder.

| | Encoder | Decoder |
|---|---|---|
| Task | Summarize pixels | Recreate plausible pixels |
| Valid answers | One latent per video | Many videos per latent |
| Natural tool | Deterministic network | Generative model |

**Why diffusion?** A decoder trained only on squared pixel error learns the average of every video that fits the latent:

$$\hat{x} = \mathbb{E}[x \mid z]$$

Averages are blurry. A diffusion decoder instead produces *one* sharp video that fits.

**Worked example.** One pixel is equally likely to be 0 or 1, and the latent does not say which.

| Decoder output | Expected squared error | Looks |
|---|---|---|
| Always 0.5 | $0.5 \cdot 0.25 + 0.5 \cdot 0.25 = 0.25$ | Gray, never correct |
| 0 or 1 at random | $0.5 \cdot 0 + 0.5 \cdot 1 = 0.5$ | Sharp, always plausible |

The gray answer has *half* the error, so squared error rewards blur.

**Why attention?** Diffusion does not require it; Q2 lists diffusion decoders built from convolutions. Attention picks which neighbors matter from the content, and it covers LTX-2.5's 11 × 11 × 11 window without a weight for each of its 1,331 positions ([Chapter 7](ch-7-diffusion-decoder.md)).

**Why not grow the encoder too?** The ViTok study scaled each half separately. A larger encoder gave minimal gains. A larger decoder improved reconstruction, with mixed benefits for generation [F1]. Keeping the encoder fixed also preserves the latent space, so the DiT does not need retraining: LTX-2.5's two decoders read the same latents.

Lightricks has not published its own reasons, as far as we found. This is the general argument from the literature.

## Q2. Is a diffusion VAE decoder common practice, or only LTX-2.5?

**Short answer:** neither. Most released video models we checked still use a normal, one-pass VAE decoder. LTX-2.5 is the only open-weights text-to-video model we found whose decoder goes from latent to pixels by diffusion, but the idea is not its own: several other groups have published diffusion decoders.

```mermaid
flowchart LR
  Z["Final latent"] --> A["One-pass decoder<br/>CogVideoX, HunyuanVideo,<br/>Wan, LTX-2"]
  Z --> B["Diffusion decoder<br/>LTX-2.5, CDT, One-DVA,<br/>Epsilon-VAE, SSDD, PiD"]
  A -->|"common practice"| X["Pixels"]
  B -->|"emerging"| X
```

![Two kinds of VAE decoder: the common one-pass decoder and the emerging diffusion decoder](images/ch-9-decoder-families.svg)

**Released video models**

| Model | Is the VAE decoder a diffusion model? |
|---|---|
| CogVideoX, HunyuanVideo, Wan 2.1 and 2.2 | No, one-pass convolutional |
| LTX-Video | Partly: a convolutional decoder that also does the last denoising step [M4] |
| LTX-2 | No, one-pass convolutional [M1] |
| **LTX-2.5** | **Yes**, starting from pure pixel noise. A one-pass decoder is also published |

**Others that decode with diffusion**

| Work | Media | Status |
|---|---|---|
| Cosmos [F7] (NVIDIA) | Video | Released with its autoregressive models. Diffusion turns coarse tokens into a finer latent, then a normal decoder makes the pixels |
| CDT [F4] | Video | Preprint, 2025 |
| One-DVA [F5] | Video | Preprint, 2026 |
| Epsilon-VAE [10] | Images | ICML 2025 |
| SSDD [F2] | Images | ECCV 2026 |
| PiD [F3] (NVIDIA) | Images | NeurIPS 2026, open weights |
| Consistency Decoder [F6] (OpenAI) | Images | Open weights, for Stable Diffusion |

**Why is it not standard yet?** A one-pass decoder is lighter and faster, and is often good enough. Diffusion pays off when the latent is so compressed that detail must be invented, which is the case for LTX-2.5 ([Chapter 7](ch-7-diffusion-decoder.md)).

"The only one we found" is the result of a search, not proof that no other exists. Closed models rarely document their decoders.

## Key takeaways

- Most video models still use a one-pass VAE decoder. A diffusion decoder is an emerging alternative, and LTX-2.5 is an early adopter.
- Squared error rewards blur, so decoders need either an adversarial loss or a generative model.
- Diffusion and attention are separate choices. LTX-2.5 makes both.
- The direction is shared: independent groups published diffusion decoders for images and video in 2025 and 2026.

## References

Numbers match [Chapter 0](ch-0-overview.md). Entries marked **F** are used only in this FAQ.

**Peer-reviewed**

- **[10]** Zhao, L. et al. *Epsilon-VAE: Denoising as Visual Decoding.* ICML 2025. [PMLR 267](https://proceedings.mlr.press/v267/zhao25w.html)
- **[F1]** Hansen-Estruch, P. et al. *Learnings from Scaling Visual Tokenizers for Reconstruction and Generation* (ViTok). ICML 2025. [PMLR 267](https://proceedings.mlr.press/v267/hansen-estruch25a.html)
- **[F2]** Vallaeys, T. et al. *SSDD: Single-Step Diffusion Decoder for Efficient Image Tokenization.* ECCV 2026. [arXiv:2510.04961](https://arxiv.org/abs/2510.04961)
- **[F3]** Lu, Y. et al. *PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion.* NeurIPS 2026. [arXiv:2605.23902](https://arxiv.org/abs/2605.23902)

**Preprints and model sources** (not peer-reviewed, as far as we could confirm)

- **[M1]** Lightricks. *LTX-2 reference code* (covers LTX-2.5; read at commit `c3a7efb`, 2026-11-24). [GitHub](https://github.com/Lightricks/LTX-2)
- **[M4]** Lightricks. *LTX-Video: Realtime Video Latent Diffusion.* Preprint, 2025. [arXiv:2501.00103](https://arxiv.org/abs/2501.00103)
- **[F4]** Yang, N. et al. *Rethinking Video Tokenization: A Conditioned Diffusion-based Approach* (CDT). 2025. [arXiv:2503.03708](https://arxiv.org/abs/2503.03708)
- **[F5]** Teng, Y. et al. *Adaptive 1D Video Diffusion Autoencoder* (One-DVA). 2026. [arXiv:2602.04220](https://arxiv.org/abs/2602.04220)
- **[F6]** OpenAI. *Consistency Decoder* model card. [Hugging Face](https://huggingface.co/openai/consistency-decoder)
- **[F7]** NVIDIA. *Cosmos World Foundation Model Platform for Physical AI.* 2025. [arXiv:2501.03575](https://arxiv.org/abs/2501.03575)

---

[← Chapter 8: End to End: Budget and a Mini Pipeline](ch-8-end-to-end.md) | [Back to Chapter 0: Overview →](ch-0-overview.md)
