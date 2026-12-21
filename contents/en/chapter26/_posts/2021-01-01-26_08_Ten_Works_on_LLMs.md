---
layout: post
title: 26-08 Ten Works on Large Language Models
chapter: '26'
order: 9
owner: Deep Learning Course
lang: en
categories:
- chapter26
---

# Ten Works on Large Language Models

The video [10 Bài Báo AI Quan Trọng Nhất Mọi AI Engineer Nên Đọc](https://www.facebook.com/share/v/1AJT1ZD2WC/?mibextid=wwXIfr) ("The 10 most important AI papers every AI engineer should read") by the Machine Learning Thực Chiến channel reviews ten works, from the Transformer architecture of 2017 to the Model Context Protocol of 2024. This lesson summarizes the main idea of each work in four thematic groups and points to the corresponding lessons in the course.

<img src="{{ site.baseurl }}/img/chapter_img/chapter26/ten_papers_llm_en.svg" alt="Ten works on large language models in four groups: architecture, model behaviour, knowledge and agents, adaptation and efficiency" style="max-width: 100%; height: auto;" />

*Figure: Ten works grouped by four themes; numbering follows the list in the video.*

| # | Work | Year | Main idea | Related lesson |
|---|---|---|---|---|
| 1 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | 2017 | Transformer architecture based on self-attention | [08-01-01 Transformer Theory]({{ site.baseurl }}/contents/en/chapter08/08_01_01_Transformer_Theory/) |
| 2 | [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) | 2020 | GPT-3, in-context learning | [26-02 Prompting and In-Context Learning]({{ site.baseurl }}/contents/en/chapter26/26_02_Prompting_and_In_Context_Learning/) |
| 3 | [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) | 2022 | InstructGPT: SFT, reward model, PPO | [26-03 Alignment]({{ site.baseurl }}/contents/en/chapter26/26_03_Alignment_SFT_to_Preference/) |
| 4 | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | 2021 | Parameter-efficient fine-tuning | [15-99 LoRA, QLoRA and Adapters]({{ site.baseurl }}/contents/en/chapter15/15_99_Modern_Applications/) |
| 5 | [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) | 2020 | Retrieval combined with generation | [18-99 NLP, RAG and Tokenizers]({{ site.baseurl }}/contents/en/chapter18/18_99_Modern_Applications/) |
| 6 | [The Rise and Potential of Large Language Model Based Agents](https://arxiv.org/abs/2309.07864) | 2023 | Survey of LLM-based agents | [25-99 Tool-Using Agents]({{ site.baseurl }}/contents/en/chapter25/25_99_Modern_Applications/) |
| 7 | [Switch Transformers](https://arxiv.org/abs/2101.03961) | 2021 | Mixture of experts with top-1 routing | [23-99 Mixture-of-Experts Routing]({{ site.baseurl }}/contents/en/chapter23/23_99_Modern_Applications/) |
| 8 | [DistilBERT](https://arxiv.org/abs/1910.01108) | 2019 | Distillation of BERT | [26-05 Model Distillation for LLMs]({{ site.baseurl }}/contents/en/chapter26/26_05_Model_Distillation_for_LLMs/) |
| 9 | [LLM.int8()](https://arxiv.org/abs/2208.07339) | 2022 | 8-bit quantization with outlier handling | [26-04 Serving and Efficiency]({{ site.baseurl }}/contents/en/chapter26/26_04_Serving_and_Efficiency/) |
| 10 | [Model Context Protocol](https://www.anthropic.com/news/model-context-protocol) | 2024 | Open standard connecting models to tools and data | [25-99 Tool-Using Agents]({{ site.baseurl }}/contents/en/chapter25/25_99_Modern_Applications/) |

## 1. Architecture

### 1.1 Attention Is All You Need (Vaswani et al., 2017)

Before the Transformer, sequence models were mainly RNNs, LSTMs or CNNs. An RNN processes tokens sequentially, which limits parallel execution on GPUs, and the path between two positions $$n$$ steps apart has length $$O(n)$$, which makes long-range dependencies hard to learn. The [Transformer](https://arxiv.org/abs/1706.03762) removes recurrence and uses self-attention, where each position recomputes its representation from all other positions in one operation:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V .
$$

All positions are processed in parallel, and the path between any two positions has length $$O(1)$$. The original architecture stacks an encoder and a decoder; later LLMs mostly use the decoder with a causal mask ([26-01]({{ site.baseurl }}/contents/en/chapter26/26_01_Pretraining_and_Tokenization/)).

### 1.2 Switch Transformers (Fedus, Zoph and Shazeer, 2021)

In a dense model every parameter is used for every token. [Switch Transformers](https://arxiv.org/abs/2101.03961) replace the FFN layer with a Mixture-of-Experts (MoE) layer of $$N$$ parallel FFNs. For a token representation $$x$$, a gating network computes $$h(x) = W_g x$$ and routes the token to the expert with the highest probability:

$$
i = \arg\max_j \; \operatorname{softmax}(h(x))_j, \qquad y = \operatorname{softmax}(h(x))_i \, E_i(x).
$$

Each token passes through a single expert, so the parameter count grows with $$N$$ while the FLOPs per token stay roughly constant. A load-balancing loss encourages tokens to be spread evenly across experts. The Switch model reached 1.6 trillion parameters.

## 2. Model behaviour

### 2.1 Language Models are Few-Shot Learners (Brown et al., 2020)

[GPT-3](https://arxiv.org/abs/2005.14165) is an autoregressive decoder with 175 billion parameters, evaluated without gradient updates. The paper distinguishes three settings:

- **Zero-shot:** the input contains only a natural-language description of the task.
- **One-shot:** exactly one demonstration is added.
- **Few-shot:** $$K$$ demonstrations are added, typically $$K$$ between 10 and 100 and limited by the context window.

<div class="textbook-theorem" markdown="1">
**In-context learning.** The model infers the task from demonstrations placed in the prompt and carries it out on a new input, while its weights remain fixed. This ability grows markedly with model scale.
</div>

This result shifted the focus from per-task fine-tuning to prompt design ([26-02]({{ site.baseurl }}/contents/en/chapter26/26_02_Prompting_and_In_Context_Learning/)).

### 2.2 InstructGPT (Ouyang et al., 2022)

A model trained only to predict the next token often does not follow the user's intent. [InstructGPT](https://arxiv.org/abs/2203.02155) aligns GPT-3 in three steps:

1. **SFT:** supervised fine-tuning on (instruction, demonstration) pairs written by human labelers.
2. **Reward model:** labelers rank several responses to the same prompt, and a reward model $$r_\phi$$ is trained on the pairwise comparisons.
3. **PPO:** the policy is optimized with reinforcement learning to increase the reward, with a KL penalty that keeps it close to the SFT model.

In human evaluations, outputs of the 1.3B-parameter InstructGPT were preferred to outputs of the 175B-parameter GPT-3. The objectives are detailed in [26-03]({{ site.baseurl }}/contents/en/chapter26/26_03_Alignment_SFT_to_Preference/).

## 3. Knowledge and agents

### 3.1 RAG (Lewis et al., 2020)

A language model stores knowledge in its parameters (parametric memory), which makes knowledge hard to update and answers hard to trace to a source. [RAG](https://arxiv.org/abs/2005.11401) adds an external non-parametric memory: a dense vector index of Wikipedia accessed by a Dense Passage Retriever. Given an input $$x$$, the retriever returns the top $$K$$ documents $$z$$, and a seq2seq generator (BART) produces the output $$y$$ by approximating a sum over documents:

$$
p(y \mid x) \approx \sum_{z \in \operatorname{top-}K} p_\eta(z \mid x)\, p_\theta(y \mid x, z).
$$

The paper studies two variants: RAG-Sequence uses the same document for the whole output sequence, while RAG-Token lets each token rely on a different document. Replacing the index changes the system's knowledge without retraining ([18-99]({{ site.baseurl }}/contents/en/chapter18/18_99_Modern_Applications/)).

### 3.2 LLM-based agents (Xi et al., 2023)

The [survey of LLM-based agents](https://arxiv.org/abs/2309.07864) proposes a framework with three components:

- **Brain:** the LLM handles storage, memory, planning and reasoning.
- **Perception:** receives text, image and audio input from the environment.
- **Action:** generates text, calls tools or APIs, or controls actuators.

The survey also reviews evaluation methods for agents and applications with single agents, multiple agents, and agents interacting with humans ([25-99]({{ site.baseurl }}/contents/en/chapter25/25_99_Modern_Applications/)).

### 3.3 Model Context Protocol (Anthropic, 2024)

Before MCP, each data source or tool needed its own integration with an LLM application. On [25 November 2024, Anthropic released the Model Context Protocol](https://www.anthropic.com/news/model-context-protocol), an open standard for two-way connections between data sources and AI applications. The architecture consists of **MCP servers**, which expose data or tools, and **MCP clients** (host applications such as assistants or IDEs) that connect to those servers. With one common protocol, $$M$$ applications and $$N$$ tools need $$M + N$$ connectors instead of $$M \times N$$ custom integrations. The specification is at [modelcontextprotocol.io](https://modelcontextprotocol.io/).

## 4. Adaptation and efficiency

### 4.1 LoRA (Hu et al., 2021)

Full fine-tuning stores a copy of the weights for each task. [LoRA](https://arxiv.org/abs/2106.09685) freezes the pretrained weights $$W_0 \in \mathbb{R}^{d \times k}$$ and learns a low-rank update:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} BA, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k).
$$

$$A$$ is initialized with random Gaussian values and $$B$$ with zeros, so $$\Delta W = 0$$ at the start. On GPT-3 175B, LoRA reduces the number of trainable parameters by about 10,000 times and GPU memory during training by about 3 times compared with full fine-tuning with Adam, and adds no inference latency because $$BA$$ can be merged into $$W_0$$ after training ([15-99]({{ site.baseurl }}/contents/en/chapter15/15_99_Modern_Applications/)).

### 4.2 DistilBERT (Sanh et al., 2019)

[DistilBERT](https://arxiv.org/abs/1910.01108) is a student with the same architecture as [BERT](https://arxiv.org/abs/1810.04805) but half the layers (6 instead of 12). Its loss combines three terms:

$$
\mathcal{L} = \mathcal{L}_{\text{ce}} + \mathcal{L}_{\text{mlm}} + \mathcal{L}_{\text{cos}},
$$

where $$\mathcal{L}_{\text{ce}}$$ is distillation on the teacher's soft distribution with temperature $$T$$, $$\mathcal{L}_{\text{mlm}}$$ is the masked language modeling loss, and $$\mathcal{L}_{\text{cos}}$$ is a cosine loss aligning the directions of student and teacher hidden states. The result is 40% smaller and 60% faster, while retaining about 97% of BERT's language understanding on GLUE ([26-05]({{ site.baseurl }}/contents/en/chapter26/26_05_Model_Distillation_for_LLMs/)).

### 4.3 LLM.int8() (Dettmers et al., 2022)

Standard 8-bit quantization degrades models from about 6.7B parameters upward, because a few hidden dimensions develop **emergent outlier features** with very large magnitudes. [LLM.int8()](https://arxiv.org/abs/2208.07339) splits the matrix multiplication into two parts: the outlier dimensions (about 0.1% of dimensions) are computed in FP16, and the rest is quantized vector-wise to INT8 and multiplied in integer arithmetic. This roughly halves model memory and allows inference with models up to 175B parameters without quality loss ([26-04]({{ site.baseurl }}/contents/en/chapter26/26_04_Serving_and_Efficiency/), [23-01]({{ site.baseurl }}/contents/en/chapter23/23_01_Model_Compression/)).

## Key points

1. Self-attention enables parallel processing and shortens the path between positions; MoE increases the parameter count without a proportional increase in FLOPs per token.
2. GPT-3 showed in-context learning through prompts; InstructGPT uses SFT and human feedback so that the model follows instructions.
3. RAG brings knowledge from an external index into generation; LLM-based agents combine brain, perception and action; MCP standardizes connections to tools.
4. LoRA, DistilBERT and LLM.int8() reduce the cost of fine-tuning, model size and inference memory respectively.

## Reference videos

- [10 Bài Báo AI Quan Trọng Nhất Mọi AI Engineer Nên Đọc](https://www.facebook.com/share/v/1AJT1ZD2WC/?mibextid=wwXIfr) — Machine Learning Thực Chiến, Vietnamese, about 15 minutes. Presents the ten works in this lesson in order, with figures from the original papers.
