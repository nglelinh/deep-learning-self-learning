---
layout: post
title: "26-03 Alignment: SFT to Preference Optimization"
chapter: '26'
order: 4
owner: Deep Learning Course
lang: en
categories:
- chapter26
---

Pretraining on the open internet teaches an LLM to imitate everything humanity has ever written—textbooks and conspiracy forums alike. Supervised Fine-Tuning (SFT) teaches it the *format* of a helpful assistant, yet SFT alone still struggles to distinguish a subtly hallucinated answer from a careful, honest one because both look fluent under cross-entropy. Preference alignment (RLHF, DPO, GRPO) adds the important comparative signal: given two fluent responses to the exact same prompt, push up the probability of the better one while anchoring to the reference model with a KL leash.

## Key ideas: The Three-Stage LLM Post-Training Pipeline

- **Part 1 — Supervised Fine-Tuning (SFT) & Loss Masking**: Fine-tunes on high-quality `(prompt, response)` dialogues while masking loss on prompt tokens (`label = -100`) so gradients train only assistant completions.
- **Part 2 — Bradley–Terry Reward Modeling**: Converts pairwise human rankings $$(y_w \succ y_l \mid x)$$ into a scalar reward function via $$\mathcal{L}_{\text{RM}} = -\mathbb{E}[\log\sigma(r_\phi(x, y_w) - r_\phi(x, y_l))]$$.
- **Part 3 — KL-Regularized Preference Optimization (PPO vs. DPO)**: Optimizes expected preference while penalizing $$\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$ to prevent reward hacking, verbosity inflation, and mode collapse.
- **Part 4 — Scope & Limits of Alignment**: Distinguishes behavioral shaping (tone, refusal, helpfulness) from factual grounding—alignment cannot invent knowledge absent from pretraining or retrieval.

### Worked example: Bradley–Terry Reward Loss & KL-Penalized Objective

Suppose for prompt $$x$$, a reward model scores the preferred answer $$r(x, y_w) = 2.5$$ and the rejected answer $$r(x, y_l) = 1.5$$.

1. **Reward margin & Bradley–Terry probability**:
   $$\Delta r = 2.5 - 1.5 = +1.0 \implies P(y_w \succ y_l) = \sigma(1.0) = \frac{1}{1 + e^{-1}} \approx 0.7311.$$
2. **Reward Model training loss**:
   $$\mathcal{L}_{\text{RM}} = -\ln(0.7311) \approx 0.3133\text{ nats}.$$
3. **KL-penalized RLHF net reward** with $$\beta = 0.05$$:
   Suppose our updated policy $$\pi_\theta$$ generates a response with reward $$r = 3.2$$, summed log-prob $$\log \pi_\theta(y \mid x) = -12.0$$, and reference log-prob $$\log \pi_{\text{ref}}(y \mid x) = -22.0$$ (so token-level KL proxy $$\log\frac{\pi_\theta}{\pi_{\text{ref}}} = +10.0$$).
   $$R_{\text{total}} = r - \beta\log\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = 3.2 - 0.05(10.0) = 3.2 - 0.5 = 2.7.$$
4. **Takeaway**: Even if the policy finds a strange phrasing that bumps raw reward from $2.5$ to $3.2$, drifting too far from $$\pi_{\text{ref}}$$ triggers a KL tax that keeps language natural and grounded.

# Alignment: SFT to Preference Optimization

Pretraining teaches *what text looks like*. SFT teaches *how to answer a request*. **Alignment** here means a further step: among many fluent answers, prefer the ones a rater (human or AI) would rank higher — helpful, harmless, honest enough for the product.

This lesson is a **map**, not a second RL course. The MDP, advantage, and PPO math live in Chapters 20–21; the 2022–2026 product stack is in **21-99**. Read those if you need derivations. Here we only place the stages in the LLM pipeline.

## 1. The usual three-stage picture

<div class="reel-video" style="text-align:center;margin:1.5rem 0;">
<video controls playsinline preload="metadata" style="width:100%;max-width:360px;height:auto;aspect-ratio:9/16;border-radius:8px;background:#060b18;" src="{{ site.baseurl }}/public/videos/reels/align-isometric-rlhf.mp4"></video>
</div>

56-second narrated visual walkthrough (Vietnamese voiceover): contrasting an unaligned Base LLM against an aligned assistant, walking through the SFT and RLHF stages with a Reward Model and KL penalty against reward hacking, and illustrating 3D isometric DPO raising preferred responses $$y_w$$ while pushing down rejected ones $$y_l$$ relative to the reference policy $$\pi_{\text{ref}}$$.

```
pretrained LM  →  SFT (demonstrations)  →  preference optimization
```

**Stage A — SFT.** Collect (prompt, demonstration) pairs. Minimize next-token loss on the demonstration tokens. You already met this in **26-02**. SFT is ordinary supervised learning on a curated distribution.

**Stage B — a preference model (classic RLHF).** Collect pairs $$(y_w, y_l)$$ for the same prompt: a *winner* and a *loser*. Train a reward model $$r_\phi$$ so that $$r_\phi(x, y_w) > r_\phi(x, y_l)$$, typically with a Bradley–Terry / logistic loss. Then treat the LM as a policy $$\pi_\theta$$ that emits tokens (actions) and optimize expected reward with a **KL penalty** toward the SFT reference, so the policy does not wander into gibberish that fools $$r_\phi$$.

[Ouyang et al., 2022](https://arxiv.org/abs/2203.02155) (InstructGPT) popularized this loop with PPO. Chapter 21 already has actor–critic; **21-99** writes the LM version.

**Stage C — preference optimization without a sampling loop.** [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290) (DPO) rewrite the constrained RL optimum as a classification loss on the same pairs $$(y_w, y_l)$$, comparing $$\pi_\theta$$ to a frozen reference $$\pi_{\mathrm{ref}}$$. No reward model and no PPO sampler at train time. Open-source stacks (for example trl) made this the default recipe for many 2024–2025 instruct models.

The next section writes the **high-level objectives** so you can read a paper abstract. You do **not** need to re-derive DPO here. Remember the contract:

$$\text{SFT fixes the support (what kind of answers exist); preferences reweight that support.}$$

If SFT data never show refusals, citations, or tool calls, preference training cannot invent those skills from a scalar “better/worse” alone.

## 2. Objectives you should be able to write (not obscure variants)

Treat the LM as a policy $$\pi_\theta(y\mid x)$$ that emits a token sequence $$y$$ given prompt $$x$$. Full PPO / advantage math stays in Chapters 20–21; **21-99** is the LM-shaped recap. We omit named cousins (IPO, KTO, ORPO, …) unless you open those papers yourself.

**Policy gradient (REINFORCE-shaped).** A return or advantage $$\hat{A}$$ multiplies the score function:

$$\nabla_\theta J(\theta) \approx \mathbb{E}_{x,y\sim\pi_\theta}\big[\,\hat{A}(x,y)\,\nabla_\theta \log\pi_\theta(y\mid x)\,\big].$$

For an autoregressive LM, $$\log\pi_\theta(y\mid x) = \sum_t \log\pi_\theta(y_t\mid x, y_{<t})$$ — the same sum as the SFT NLL, with a *weight* $$\hat{A}$$ instead of “always 1.”

**RLHF as KL-regularized reward.** After a reward model $$r_\phi$$ is fit on pairs, the usual goal ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)) is

$$\max_\theta\; \mathbb{E}_{x\sim\mathcal{D},\, y\sim\pi_\theta}\big[r_\phi(x,y)\big] - \beta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\big).$$

The KL term is why the policy does not collapse into a reward-hacking dialect that $$r_\phi$$ likes and humans do not. $$\pi_{\mathrm{ref}}$$ is typically the SFT checkpoint.

**PPO clip (the optimizer, not the product).** PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) maximizes a *clipped* surrogate on the probability ratio $$r_t(\theta) = \pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)$$:

$$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}\Big[\min\big(r_t(\theta)\,\hat{A}_t,\; \mathrm{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon)\,\hat{A}_t\big)\Big].$$

In the LM, $$a_t$$ is a token and $$s_t$$ is the prefix. InstructGPT used this loop; it is expensive (sampler, often a value head, instability).

**DPO (preferences without the sampler).** [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290) solve the KL-regularized problem in closed form and obtain a *classification* loss on the same pairs $$(y_w, y_l)$$:

$$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\Big).$$

Intuition: raise the implicit reward gap between winner and loser, measured in log-odds *relative to the reference*. No $$r_\phi$$ and no PPO rollout at train time. That is the contract; the derivation is in the paper and in **21-99**.

```mermaid
flowchart LR
  sft["SFT policy"] --> pairs["Preference pairs winner / loser"]
  pairs --> rm["RLHF: fit reward model"]
  rm --> ppo["PPO against reward minus KL"]
  pairs --> dpo["DPO: classify pairs vs reference"]
  ppo --> aligned["Aligned policy"]
  dpo --> aligned
```

## 3. What alignment is *not*

- **Not a replacement for retrieval.** Preferences do not add facts that were never in pretraining or in the prompt (Chapter 18-99).
- **Not a full safety proof.** Raters encode a policy; they do not certify robustness. Jailbreaks and distribution shift remain evaluation problems.
- **Not only RL.** RLHF is one implementation. DPO, other pairwise losses, and even careful SFT-only pipelines are alignment *in the product sense*.
- **Not the same as distillation.** Distillation copies a teacher’s behavior into a smaller student (**26-05**). Alignment changes *which* behaviors are preferred. You can distill an already-aligned teacher; that is common for small product tiers.

## 4. A self-study sketch you can draw on paper

For one prompt $$x$$:

1. Sample or write two completions $$y_1, y_2$$ from the SFT model.
2. A rater marks $$y_w \succ y_l$$.
3. *RLHF path:* fit $$r_\phi$$; run PPO on $$\pi_\theta$$ with reward $$r_\phi - \beta \log(\pi_\theta/\pi_{\mathrm{ref}})$$.
4. *DPO path:* push up $$\log\pi_\theta(y_w\mid x)$$ relative to $$\log\pi_\theta(y_l\mid x)$$, scaled against the same logs under $$\pi_{\mathrm{ref}}$$.

If you can explain why the KL / reference term exists (reward hacking, style collapse), you are ready for Chapter 21-99. If you only need the product story, stop here.

## 5. Where to go next in this course

- **Chapters 20–21** — states, actions, returns, PPO.
- **21-99** — RLHF, DPO, GRPO for reasoning models.
- **26-04** — serving the aligned policy cheaply.
- **26-05** — shrinking an aligned teacher without redoing preference collection from scratch.

## Further reading

- Ouyang et al., 2022. [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT / RLHF + PPO).
- Schulman et al., 2017. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Rafailov et al., 2023. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
- Topic-map inspiration (not quoted): [Alisa’s Book of LLMs](https://alisawuffles.notion.site/alisa-s-book-of-llms).

## Key takeaways

- Alignment in this chapter = SFT then preference reweighting.
- Write three lines: policy gradient $$\hat{A}\nabla\log\pi$$; RLHF = reward minus $$\beta\,\mathrm{KL}$$ to a reference; PPO clips the probability ratio.
- DPO is the same KL-regularized optimum as a logistic loss on $$(y_w, y_l)$$ — no reward model at train time.
- Skills come from data (and tools); preferences rank skills you already have.
- Full RL derivations stay in Chapters 20–21 — do not duplicate them here.

## Video tham khảo

- **xem trước** [Reinforcement Learning with Human Feedback (RLHF), Clearly Explained!!!](https://www.youtube.com/watch?v=qPN_XZcJf_s) — StatQuest with Josh Starmer, English. The three-stage picture (pretrain, SFT, preference) is this lesson.
- [Direct Preference Optimization (DPO) - How to fine-tune LLMs directly without reinforcement learning](https://www.youtube.com/watch?v=k2pD3k1485A) — Luis Serrano Academy, English. DPO, the preference objective the lesson asks you to be able to write.
- [Reinforcement Learning from Human Feedback (RLHF) Explained](https://www.youtube.com/watch?v=T_X4XFwKX8k) — IBM Technology, English. RLHF with a reward model, the stage DPO is offered as an alternative to.
