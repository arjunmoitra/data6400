# Robust Fake Review Detection with LLMs

**Robustness analysis of zero-shot LLM classifiers for deceptive review detection — examining how prompt wording and review length affect prediction stability.**

*Collaborative research project. Authors: Jose Barral Morcillo, Victoria Gonzalez, Ooreoluwa Ayoola, Arjun Moitra — University of Guelph.*

---

## The problem

Most fake review detection research optimizes for accuracy on benchmark datasets and stops there. But accuracy on a clean test set tells you nothing about whether a model behaves consistently when you change how the question is asked. In real-world moderation systems, prompt sensitivity is a deployment risk — a model that changes its prediction based on prompt wording is not reliable at scale.

This project asks a different question: **how stable are LLM-based classifiers when you rephrase the same task five different ways?**

---

## Dataset

**DiFraud** — a labeled dataset of business-domain product reviews for deceptive content detection, with predefined train/validation/test splits. Binary classification task: REAL or FAKE.

---

## What we built

A robustness evaluation framework for zero-shot LLM fake review detection, covering:

- **5 semantically equivalent prompt templates** (Prompts A–E) varying in structure, framing, and level of detail — from minimal one-line instructions to expert-framed, detail-rich descriptions
- **Prompt disagreement metric** — measures how often different prompts produce different labels for the same review, quantifying prediction instability at the input level
- **Review length analysis** — reviews tokenized and grouped into short (≤42 tokens), medium (43–71), and long (>71) using quantile thresholds from training data
- **Comparative evaluation** across a supervised baseline (RoBERTa-base, fine-tuned) and two zero-shot LLMs

---

## Models evaluated

| Model | Role | Evaluation size |
|---|---|---|
| RoBERTa-base (fine-tuned) | Supervised baseline | Full test set |
| Qwen3.5-9B-Instruct (4-bit) | Zero-shot | 100 test reviews |
| Mistral-7B-Instruct-v0.3 | Zero-shot | 1,000 test reviews |

*Qwen2.5-7B-Instruct was used in preliminary pipeline validation before transitioning to Qwen3.5.*

---

## Results

### Overall performance

| Model | F1 Score | Recall |
|---|---|---|
| RoBERTa (baseline) | 0.72 | 0.83 |
| Qwen3.5 (avg across prompts) | 0.57 | 0.82 |
| Mistral-7B (avg across prompts) | 0.55 | 0.67 |

### Prompt sensitivity — the core finding

Prompt wording systematically shifts model behavior rather than producing random noise:

- **Qwen3.5** is highly sensitive to prompt complexity. Recall increases from 0.62 (Prompt B, minimal) to 1.00 (Prompt E, detailed) — but F1 only reaches 0.65 at best. The model is not getting better; it is over-classifying everything as FAKE.
- **Mistral-7B** shows more gradual sensitivity. Prompt A produces recall of 0.44; Prompt C reaches 0.70. More structured prompts improve recall without triggering the same precision collapse seen in Qwen3.5.

### Disagreement metric

| Model | Overall disagreement | Short reviews | Medium reviews | Long reviews |
|---|---|---|---|---|
| Mistral-7B | 34% | 25.0% | 35.5% | 44.8% |
| Qwen3.5 | ~11% | — | — | — |

Mistral-7B changes its prediction on 34% of reviews depending on which prompt is used — rising to 44.8% for long reviews. Qwen3.5 appears more consistent at 11%, but this is misleading: it is consistently wrong, with error rates of 51–54% on Prompts D and E, systematically mislabeling genuine reviews as FAKE.

### Review length

Medium-length reviews (43–71 tokens) yield the strongest performance across all models and all prompt configurations. Short reviews underperform due to limited context. Long reviews introduce noise that increases variability in zero-shot predictions.

---

## Key takeaways

1. **High recall is not a signal of quality.** Qwen3.5 achieves perfect recall (1.00) with Prompt E — but only by labeling nearly everything FAKE. F1 of 0.65 tells the real story.

2. **Prompt design acts as a control mechanism.** More detailed prompts push models toward aggressive detection. This is a choice that can be made deliberately — but it comes with a stability cost.

3. **The two models fail differently.** Mistral-7B is unstable (changes predictions under rewording). Qwen3.5 is consistent but biased (same wrong prediction regardless of prompt). Both failure modes are problematic for deployment, but for different reasons.

4. **Supervised models are more deployment-ready.** RoBERTa maintains stable F1 across review lengths (0.72–0.83) and does not exhibit prompt sensitivity by design. Zero-shot LLMs offer flexibility but require robustness-aware evaluation before real-world use.

---

## My contributions

- Zero-shot evaluation of **Mistral-7B-Instruct-v0.3** across all 5 prompt variants
- Zero-shot evaluation of **Qwen3.5-9B-Instruct** across all 5 prompt variants  
- Design and implementation of the **prompt disagreement metric**
- **Error analysis** — identifying the systematic pattern of genuine reviews being mislabeled as FAKE, and linking this to surface-level linguistic cues rather than deeper semantic understanding

*The RoBERTa-base supervised baseline was built by teammates.*

---

## Tech stack

Python · Hugging Face Transformers · PyTorch · scikit-learn · pandas · Google Colab (T4 GPU)

---

## Paper

Full report available in this repository. Submitted as part of DATA*6400 at the University of Guelph.

---
