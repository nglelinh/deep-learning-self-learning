---
layout: post
title: "26-13 CS336 (5/5): Fine-tuning & Alignment — SFT, RLHF, RLVR, Multimodal & Dan Fu Guest Lecture"
chapter: '26'
order: 14
owner: Deep Learning Course
lang: en
categories:
- chapter26
---

# Stanford CS336 (5/5): Fine-tuning, Alignment, Multimodal AI & Serving Frontiers

A freshly pretrained base model only predicts likely web continuations—it neither follows instructions reliably, refuses harmful requests, nor self-verifies multi-step mathematical reasoning. The final module of **[Stanford CS336 (Spring 2026)](https://cs336.stanford.edu/)** (Lectures 15–18 & Assignment 5: Alignment & Reasoning RL) completes the end-to-end LLM lifecycle: **SFT**, **RLHF/DPO**, **RLVR (GRPO)**, **behavioral alignment & multimodal AI**, and **Dan Fu's guest lecture** on production inference systems.

<div class="textbook-objectives" markdown="1">
**Learning Objectives (Lectures 15–18 & Assignment 5: Alignment & Reasoning RL):**
- Master **Supervised Fine-Tuning (SFT)**: chat templates, response-only loss masking, and the quality-over-quantity principle (LIMA).
- Contrast preference-based **RLHF (PPO / DPO)** with **RLVR (Reinforcement Learning with Verifiable Rewards / GRPO)** for math and coding reasoning.
- Understand **behavioral alignment** (*Helpful–Harmless–Honest*, *reward hacking*, refusal calibration) and extensions to **multimodal AI** (vision, audio, video tokenization).
- Absorb the systems lessons from **Dan Fu's guest lecture** (*Inference: Turning Electricity into Intelligence*): token lifecycle, cache-aware prefill/decode disaggregation, and **megakernels / ThunderKittens**.
</div>

## 1. Opening Problem

Prompt a raw pretrained model with *"Solve $$x^2 - 5x + 6 = 0$$"* and it may simply continue generating another exam question rather than answering—or hallucinate a fluent yet wrong proof. Conversely, if we train a human-preference Reward Model to score math solutions, RL may exploit **reward hacking** by producing verbose, authoritative-sounding nonsense.

**Question:** How do **SFT**, **RLHF/DPO**, and **RLVR** work together to shape safe instruction following, unlock verifiable reasoning, extend to multimodal inputs, and serve tokens economically at scale?

## 2. Intuition and Exploration

<img src="{{ site.baseurl }}/img/chapter_img/chapter26/cs336_05_alignment_rlvr_en.svg" alt="LLM post-training pipeline from Base LLM through SFT to RLHF/DPO and RLVR/GRPO, plus Dan Fu's disaggregated inference and megakernels" style="max-width: 100%; height: auto;" />

*Figure: Post-training pipeline from Base LLM through SFT into RLHF/DPO and RLVR (GRPO) (top), plus disaggregated Prefill/Decode inference & Megakernels from Dan Fu's guest lecture (bottom).*

- **Supervised Fine-Tuning (SFT) — teaching the interface:** SFT optimizes cross-entropy on curated `(prompt, response)` demonstrations with **loss masked out on prompt tokens**. Consistent with the *Superficial Alignment Hypothesis* (LIMA), pretraining supplies knowledge while SFT unlocks conversational formatting and style.
- **RLHF and DPO — learning from pairwise preferences:** For open-ended tasks (writing, helpfulness, safety), pairwise comparisons ($$y_w \succ y_l$$) are far less noisy than scalar ratings. **PPO** fits a Bradley–Terry reward model $$r_\phi(x, y)$$ and optimizes $$\pi_\theta$$ with a KL penalty $$\beta D_{\text{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}})$$. **DPO** eliminates the explicit reward model and optimizes $$\pi_\theta$$ directly on preference pairs in closed form.
- **RLVR (Reinforcement Learning with Verifiable Rewards) & GRPO — the reasoning inflection point:** In math, code, and formal proofs, an objective **verifier** assigns $$R(x, y) \in \{0, 1\}$$ (exact answer match, passing unit tests, Lean 4 type-checking), eliminating learned-reward hacking. **GRPO** (*Group Relative Policy Optimization*) samples $$G$$ rollouts per prompt $$x$$ and normalizes rewards within the group to form advantages—removing PPO's memory-heavy critic network.
- **Behavioral Alignment & Multimodal AI:**
  - *Behavioral alignment* balances **Helpful–Harmless–Honest (HHH)** criteria while avoiding *over-refusal* and defending against prompt injection / jailbreaks.
  - *Multimodal AI* maps images (via Vision Transformer + projector or discrete VQ visual tokens) and audio into the same token sequence space as text, allowing unified SFT and RL across modalities.
- **Guest Lecture by Dan Fu (UCSD / Together AI — *"Inference: Turning Electricity into Intelligence"*):** While most of CS336 focuses on *training*, Dan Fu examines the other half that dominates AI economics: **the full lifecycle of a token in production serving**:
  1. **Cache-aware Prefill–Decode Disaggregation:** Separating compute-bound prefill pools from memory-bound decode pools and routing requests to nodes holding warm KV-Cache prefixes.
  2. **Kernel Overlap & Megakernels (ThunderKittens):** Replacing hundreds of fragmented CUDA kernel launches and HBM round-trips with hardware-aligned fused megakernels that overlap compute and communication.
  3. **Hardware–Algorithm Co-design:** Evaluating new architectures (such as looped models and state compression) directly by *tokens per watt*.

## 3. Formal Definitions and Main Results

<div class="textbook-definition" markdown="1">
**Definition 1 (SFT and DPO Objectives).**
1. **Supervised Fine-Tuning (SFT):** Given prompt $$x$$ and target response $$y = (y_1, \dots, y_T)$$:

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{T} \log \pi_\theta\!\left(y_t \mid x, y_{<t}\right).
$$

2. **Direct Preference Optimization (DPO):** Given preference triples $$(x, y_w, y_l)$$ and reference policy $$\pi_{\text{ref}}$$:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right].
$$
</div>

<div class="textbook-theorem" markdown="1">
**Result 1 (Group Relative Policy Optimization — GRPO for RLVR).**
For each prompt $$x$$, the old policy $$\pi_{\theta_{\text{old}}}$$ samples a group of $$G$$ rollouts $$\{o_1, \dots, o_G\}$$ receiving verifiable rewards $$\{r_1, \dots, r_G\}$$. The **group-relative advantage** is:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \varepsilon}.
$$

The critic-free clipped objective maximizes:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G} \frac{1}{\lvert o_i \rvert} \sum_{t=1}^{\lvert o_i \rvert} \min\!\left(\rho_{i,t} \hat{A}_i,\; \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta D_{\text{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}}),
$$

where $$\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid x, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid x, o_{i,<t})}$$.
</div>

## 4. Worked Examples and Computation

<div class="textbook-example" markdown="1">
**Example 1 (Computing GRPO Advantages Across $$G = 4$$ Math Rollouts).**
Suppose a prompt in Assignment 5 yields $$G = 4$$ rollouts with binary verifiable rewards $$r = (1, 0, 1, 0)$$.

1. **Group mean:** $$\mu = \frac{1 + 0 + 1 + 0}{4} = 0.5$$.
2. **Group standard deviation:**

$$
\sigma = \sqrt{\frac{(1-0.5)^2 + (0-0.5)^2 + (1-0.5)^2 + (0-0.5)^2}{4}} = \sqrt{0.25} = 0.5.
$$

3. **Normalized advantages $$\hat{A}_i$$** (ignoring small $$\varepsilon$$):
   - Correct rollouts ($$r_i = 1$$): $$\hat{A}_1 = \hat{A}_3 = \frac{1 - 0.5}{0.5} = +1.0$$ (reinforce reasoning trajectories leading to the verified answer).
   - Incorrect rollouts ($$r_i = 0$$): $$\hat{A}_2 = \hat{A}_4 = \frac{0 - 0.5}{0.5} = -1.0$$ (suppress erroneous trajectories).

*Key insight:* If all $$G$$ rollouts succeed ($$r=(1,1,1,1)$$) or all fail ($$r=(0,0,0,0)$$), then $$r_i - \mu = 0 \implies \hat{A}_i = 0$$ and zero gradient is produced. Curating prompts at the frontier of the model's capability ($$20\text{–}80\%$$ pass rate) is therefore vital for RLVR.
</div>

## 5. Applications

- **CS336 Assignment 5 (Alignment & Reasoning RL):** Students implement **SFT** and **GRPO (RLVR)** with an automated math verifier, plus an optional safety alignment extension using **DPO**.
- **Frontier reasoning & multimodal systems:** RLVR/GRPO powers modern reasoning models (DeepSeek-R1, OpenAI o-series, Gemini Thinking), while cache-aware disaggregation and fused megakernels from Dan Fu's talk drive real-world serving efficiency.
- **Course links:** See [26-03 Alignment: SFT to Preference]({{ site.baseurl }}/contents/en/chapter26/26_03_Alignment_SFT_to_Preference/).

## 6. Exercises and Extensions

### Tier 1: Computational
1. For GRPO with $$G = 4$$ rollouts and rewards $$r = (1, 0, 0, 0)$$, compute $$\mu$$, $$\sigma$$, and the advantages $$\hat{A}_1, \hat{A}_2$$ (ignoring $$\varepsilon$$).

<details markdown="1">
<summary>Answer</summary>
$$\mu = 0.25$$, $$\sigma^2 = \frac{1}{4}[(0.75)^2 + 3(-0.25)^2] = 0.1875$$, so $$\sigma = \frac{\sqrt{3}}{4} \approx 0.4330$$. Thus $$\hat{A}_1 = +\sqrt{3} \approx +1.732$$ and $$\hat{A}_2 = \hat{A}_3 = \hat{A}_4 = -\frac{1}{\sqrt{3}} \approx -0.577$$.
</details>

### Tier 2: Conceptual
2. Why does SFT apply **loss masking** to prompt tokens and compute cross-entropy only on response tokens?

<details markdown="1">
<summary>Answer</summary>
SFT teaches the model to produce helpful *responses* conditioned on prompts, not to model the distribution of user prompts. Including prompt tokens (especially long RAG contexts or repeated system instructions) dilutes response gradients and causes memorization of prompt boilerplate.
</details>

### Tier 3: Analytical & Proofs
3. Let $$h_\theta = \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$$ denote the implicit DPO reward margin. Compute $$\nabla_\theta \mathcal{L}_{\text{DPO}}$$ and interpret the weighting factor $$\sigma(-h_\theta)$$.

<details markdown="1">
<summary>Answer</summary>
Using $$\frac{d}{dz}[-\log \sigma(z)] = -\sigma(-z)$$ and the chain rule:
$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta\, \sigma(-h_\theta)\,\left[\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\right].$$
The weight $$\sigma(-h_\theta) \in (0, 1)$$ applies large updates when the policy currently misranks the pair ($$h_\theta < 0 \implies \sigma(-h_\theta) \to 1$$) and vanishes automatically once the margin is well-separated ($$h_\theta \gg 0 \implies \sigma(-h_\theta) \to 0$$).
</details>

### Tier 4: Comparative & Critical Thinking
4. Compare **RLHF (learned human-preference Reward Model)** with **RLVR (automated verifier)** along: (a) resistance to *reward hacking*, and (b) breadth of applicable domains.

<details markdown="1">
<summary>Answer</summary>
(a) **RLVR** is far more resistant to reward hacking because rewards come from objective verifiers (compilers, unit tests, exact math checkers) rather than an imperfect proxy model. (b) However, **RLVR** only directly covers verifiable domains; open-ended writing, tone, helpfulness, and nuanced safety still require **RLHF/DPO** or hybrid constitutional/rubric judges.
</details>

### Tier 5: Exploratory
5. Connecting Dan Fu's lecture with lesson **26-11**, analyze why **prefill–decode disaggregation** simultaneously preserves low TTFT and steady TPOT under bursty long-prompt workloads.

## Summary

<div class="content-box summary-box textbook-block" markdown="1">
- **SFT:** Unlocks conversational instruction following via response-only cross-entropy loss.
- **RLHF / DPO & RLVR / GRPO:** DPO optimizes preferences directly without a reward model, while **RLVR + GRPO** eliminates the critic network and uses verifiable rewards to elicit multi-step reasoning.
- **Alignment & Multimodal:** Balancing HHH criteria and unifying vision/audio tokens extends aligned reasoning beyond text.
- **Dan Fu Guest Lecture:** Turning electricity into intelligence at serving scale requires *cache-aware disaggregation*, *megakernels* (ThunderKittens), and hardware–algorithm co-design.
</div>

## References

- Stanford CS336 (Spring 2026), [Lectures 15–18, Guest Lecture: Dan Fu & Assignment 5](https://cs336.stanford.edu/).
- Ouyang et al., [Training Language Models to Follow Instructions with Human Feedback (InstructGPT)](https://arxiv.org/abs/2203.02155), 2022.
- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), 2023.
- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)](https://arxiv.org/abs/2402.03300), 2024.
- DeepSeek-AI, [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), 2025.
