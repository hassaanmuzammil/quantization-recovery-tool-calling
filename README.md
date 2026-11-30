# Distilling 2-Bit LLMs Back: The Role of Quantizer and Recovery Data and Their Effect on General Benchmarks and Tool Calling

**Contents**

- [Abstract](#abstract)
- [Research questions](#research-questions)
- [Main findings](#main-findings)
- [Method](#method)
- [Key results](#key-results)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)
- [Known issue](#known-issue-rope-base-when-serving-saved-checkpoints)
- [Future work](#future-work)
- [Glossary](#glossary)
- [References](#references)

## Abstract

Aggressive post-training quantization makes large language models cheaper to serve but degrades their accuracy. Recover-LoRA addresses this by quantizing a model's MLP gate/up projection layers to 2-bit precision and training small LoRA adapters through knowledge distillation against the full-precision version of the same model, using self-generated synthetic text and no labelled data. It reports recovering 80–95% of the lost accuracy on 9 of 12 general knowledge and reasoning benchmarks, but has not been evaluated on tool calling: selecting the correct function, populating its arguments, and abstaining when no available function applies.

This project tests whether quantization recovery generalizes to that deployment-critical structured capability, and asks two questions about how recovery is done. First, how does the choice of 2-bit quantizer affect the model before and after recovery? We compare uncalibrated round-to-nearest (RTN) with two calibrated methods, AWQ and GPTQ. Second, what should the recovery be trained on and with? We compare distillation on general instruction text (OpenHermes) with distillation on tool-calling data (xLAM), and distillation with labelled fine-tuning (SFT) on the same tool-calling data. All models are built from Qwen3-4B-Instruct-2507 and evaluated on MMLU, HellaSwag, IFEval, and the Berkeley Function Calling Leaderboard (BFCL), with failures classified by type rather than reported only as aggregate accuracy.

Before recovery, the quantizer matters a great deal: calibrated methods keep 81–89% of the full-precision score on general benchmarks and 51–62% on tool calling, against 66–76% and 3% for RTN. After distillation on general text, the quantizers largely converge at 88–92% of full precision on general benchmarks and 95–96% on tool calling for RTN and AWQ, so recovery makes up most of what calibration gains. The exception is GPTQ on parallel function calls, where recovery leaves a formatting failure in how consecutive calls are delimited. Distillation on general text restores tool calling without any tool-calling data; tool-calling data adds only a small gain (+2.5 points on BFCL) at a small cost in general ability (1–2 points). SFT on the same data matches distillation on making calls but recovers less general ability and nearly loses the ability to abstain (12% on irrelevance detection, against about 70% after distillation and 81% at full precision). Contrary to the concern that general-purpose benchmarks overstate what survives recovery, distillation-based recovery transfers to tool calling about as well as it does to general ability, provided the recovered model is served correctly; labelled fine-tuning is where the evaluation suite matters, since aggregate call accuracy hides its loss of abstention.

## Research questions

1. **Does recovery carry over to tool calling?** Does a model recovered with
   Recover-LoRA regain tool calling as well as it regains general ability?
2. **Does the quantization method matter?** How do RTN, AWQ and GPTQ compare
   before recovery, and does the difference survive recovery?
3. **What should recovery train on, and how?** Does tool-calling data
   recover more than general text, and is distillation (KD) or labelled
   fine-tuning (SFT) the better way to use it?

## Main findings

- **Recovery carries over to tool calling.** KD on general text restores
  tool calling to 95% of BF16, without any tool-calling data
  (Experiments 7, 9).
- **The quantizer matters before recovery, not after.** Before recovery,
  AWQ and GPTQ keep far more than RTN (BFCL 62% and 51% of BF16 vs 3%).
  After KD, all three land at about 90% of BF16 on general benchmarks
  (Experiments 7–9).
- **One exception: GPTQ on parallel calls.** After KD, GPTQ scores 26.5% on
  `parallel` (AWQ: 83.5%), because it drops the opening tag of later calls
  (Experiments 8, 9).
- **Tool-calling data helps only a little.** xLAM KD gains 2.5 points on
  BFCL over OpenHermes KD and loses 1–2 points on general benchmarks
  (Experiment 10).
- **KD beats SFT for recovery.** SFT on the same data matches KD on making
  calls, but loses more general ability (3–5 points) and almost all ability
  to decline (12% vs about 70%) (Experiment 11).

## Method

![Method: quantization, recovery training, evaluation](docs/figures/method.png)

## Key results

Score as a percentage of the full-precision (BF16) model. General = average
of HellaSwag, MMLU and IFEval; BFCL = average of the five call-required
categories.

| Model | General | BFCL |
|---|---:|---:|
| q2 RTN (no recovery) | 70% | 3% |
| q2 AWQ (no recovery) | 85% | 62% |
| q2 GPTQ (no recovery) | 85% | 51% |
| q2 RTN + KD (OpenHermes) | 91% | 95% |
| q2 AWQ + KD (OpenHermes) | 90% | 96% |
| q2 GPTQ + KD (OpenHermes) | 90% | 80% |

![Percentage of BF16 before and after KD](docs/figures/p1_fig1_percent_of_bf16.png)

Details: [experiments.md](docs/experiments.md) (Experiments 7–11) and
[progress_1.md](docs/progress_1.md).

## Documentation

| Document | What it contains |
|---|---|
| [docs/progress_1.md](docs/progress_1.md) | Latest progress report: quantizer comparison, the RoPE bug, key findings and figures |
| [docs/progress_0.md](docs/progress_0.md) | First progress report (its tool-calling results were later invalidated, see progress_1) |
| [docs/experiments.md](docs/experiments.md) | Every experiment with setup, full results and takeaways. Experiments 2–6 are marked deprecated |
| [docs/reproduce.md](docs/reproduce.md) | Commands to reproduce everything: environments, data, quantization, training, evaluation |
| [docs/bfcl.md](docs/bfcl.md) | BFCL reference: categories used, scoring, how to run it |
| [docs/recover_lora.md](docs/recover_lora.md) | How the Recover-LoRA training pipeline works |
| [docs/literature_survey.md](docs/literature_survey.md) | Related work |
| [docs/ai_audit_1.md](docs/ai_audit_1.md), [docs/ai_audit_2.md](docs/ai_audit_2.md) | Novelty and feasibility reviews of the proposal |
| [docs/Quantization_Recovery_Tool_Calling_Proposal.docx](docs/Quantization_Recovery_Tool_Calling_Proposal.docx) | Original project proposal |

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Quantization (`gate_up_quantization.py`, `calibrated_quantization.py`), LoRA training (`recover_lora.py`, `training.py`, `distillation.py`), merging (`merge_recover_lora.py`) |
| `scripts/` | Dataset download, BFCL formatting repair, figure generation, cluster helper commands |
| `benchmarks/` | General-benchmark runner (`run_benchmark.py`) and BFCL results/scores (`gorilla/`) |
| `docs/` | Reports, experiment log, reproduction guide, figures |

To reproduce the results, follow [docs/reproduce.md](docs/reproduce.md).

## Known issue: RoPE base when serving saved checkpoints

Checkpoints saved with transformers 5.x store `rope_theta` only under
`rope_parameters` in `config.json`. Serving stacks on transformers 4.x
(vLLM, SGLang) read only a top-level `rope_theta`, and silently fall back to
10,000 when it is missing. Qwen3 uses 5,000,000, so the model is served with
the wrong position encoding and its outputs break. This invalidated our
early BFCL results (Experiments 2–6).

**Fix:** `src/config_compat.py` writes a top-level `rope_theta` (and
`rope_scaling`) after every save. To fix an existing checkpoint, make a
`-vllm` copy as in [docs/reproduce.md](docs/reproduce.md) (step 9) and check
that its `config.json` has `"rope_theta": 5000000`. Upstream report:
https://github.com/vllm-project/vllm/issues/61231

## Future work

- **Newer models:** repeat the main pipeline on Qwen3.5-4B to test whether
  the findings hold for a newer model generation and architecture.
- **Real low-bit models:** apply KD with LoRA to a fully quantized 4-bit
  checkpoint (QLoRA-style, but distillation instead of SFT) to measure
  recovery at a real 3× size reduction.
- **More seeds:** repeat the main runs to confirm differences of 1–3 points.
- **BF16 + xLAM SFT control:** test whether labels can push even the
  full-precision model beyond its own baseline.
- **GPTQ `parallel` outlier:** re-score with formatting repaired and train a
  second seed, to tell a GPTQ-specific effect from run-to-run variation.
- **Re-run q4 on BFCL** with the RoPE fix.

## Glossary

**Models and quantization**

- **BF16 (full precision):** the original, unmodified model. It is the
  reference every other model is compared against.
- **Quantization:** storing a model's weights with fewer bits so it is
  smaller and cheaper to run. Fewer bits means more damage.
- **q2 / q4:** weights stored with 2 bits (4 possible values) or 4 bits (16
  possible values).
- **Gate/up projections:** two of the weight matrices inside each
  feed-forward (MLP) block. Following Recover-LoRA, only these are
  quantized; the rest of the model stays at full precision.
- **Group size 32:** weights are quantized in groups of 32, and each group
  gets its own scale, so one extreme weight only affects its own group.
- **RTN (round-to-nearest):** the simplest quantizer. Each weight is rounded
  to the closest allowed value. It uses no data.
- **Calibration:** running a small amount of text through the model before
  quantizing, so the quantizer knows which weights matter most.
- **AWQ (Activation-aware Weight Quantization):** a calibrated quantizer
  that protects the weights with the biggest effect on typical inputs by
  rescaling them before rounding.
- **GPTQ:** a calibrated quantizer that rounds weights one column at a time
  and adjusts the remaining weights to cancel the rounding error.

**Recovery**

- **Recovery:** training a damaged (quantized) model to win back the
  ability it lost.
- **LoRA adapter:** a small set of extra trainable weights added on top of
  frozen weights. Only the adapter is trained, which is cheap.
- **KD (knowledge distillation):** recovery by imitation. The original model
  (the **teacher**) and the damaged model (the **student**) read the same
  text, and the student is trained to predict the same next-token
  probabilities as the teacher. No correct answers are needed.
- **SFT (supervised fine-tuning):** ordinary training on labelled examples:
  the model is trained to reproduce the correct answer, with no teacher.
- **Merging:** folding a trained adapter back into the model's weights, so
  it can be served like a normal model.

**Data**

- **OpenHermes-10k:** 10,000 general instruction-following examples. No
  tool calling.
- **xLAM-10k:** 10,000 tool-calling examples (functions, a user request and
  the correct call), written in Qwen's own tool-calling format.

**Benchmarks and metrics**

- **MMLU:** multiple-choice general knowledge questions.
- **HellaSwag:** multiple-choice commonsense sentence completion.
- **IFEval:** checks whether answers follow explicit instructions
  (e.g. "answer in under 50 words").
- **BFCL (Berkeley Function Calling Leaderboard):** the tool-calling
  benchmark. The model gets a request and a list of functions, and must
  call the right function with the right arguments.
- **Call-required categories:** the BFCL categories where the right answer
  is a call: `simple_python`, `multiple`, `parallel`, `live_simple`,
  `live_multiple`.
- **`live_irrelevance` / abstention:** BFCL cases where no function fits, so
  the right answer is to make no call. A model that cannot produce valid
  calls also scores high here, so it is reported separately.
- **% of BF16:** a model's score divided by the BF16 score. It puts models
  that were damaged by different amounts on one scale.
- **Recovery %:** the share of the lost score that was won back:
  (recovered − damaged) / (BF16 − damaged).
- **Official vs formatting-repaired score:** the official BFCL score counts
  a malformed call as wrong. The repaired score is our own diagnostic: it
  fixes only the call's formatting and re-scores, to separate formatting
  errors from wrong content.
- **McNemar test:** a significance test for two models evaluated on the
  same test items.

**Serving**

- **vLLM:** the inference server BFCL uses to run the model.
- **RoPE / `rope_theta`:** how the model encodes the position of each token.
  Qwen3 uses `rope_theta` 5,000,000. Our early BFCL runs served models with
  10,000 by mistake, which broke their outputs; the results from those runs
  (Experiments 2–6) are marked deprecated.
- **`-vllm` copy:** a copy of a saved model with its config rewritten so the
  BFCL serving software reads the correct settings.

## References

- **Recover-LoRA:** Data-Free Accuracy Recovery of Degraded Language Models
  via Low-Rank Adaptation. [arXiv:2510.08600](https://arxiv.org/abs/2510.08600)
  (EMNLP 2025 Industry Track); extension [arXiv:2606.04238](https://arxiv.org/abs/2606.04238).
- **AWQ:** Lin et al., AWQ: Activation-aware Weight Quantization for LLM
  Compression and Acceleration. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
- **GPTQ:** Frantar et al., GPTQ: Accurate Post-Training Quantization for
  Generative Pre-trained Transformers. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
- **LoRA:** Hu et al., LoRA: Low-Rank Adaptation of Large Language Models.
  [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- **Knowledge distillation:** Hinton et al., Distilling the Knowledge in a
  Neural Network. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
- **QLoRA:** Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs.
  [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- **BFCL:** Patil et al., The Berkeley Function Calling Leaderboard (BFCL),
  ICML 2025. [proceedings](https://proceedings.mlr.press/v267/patil25a.html)
- **xLAM data (APIGen):** Liu et al., APIGen: Automated Pipeline for
  Generating Verifiable and Diverse Function-Calling Datasets.
  [arXiv:2406.18518](https://arxiv.org/abs/2406.18518)
- **OpenHermes:** Teknium, [teknium/openhermes](https://huggingface.co/datasets/teknium/openhermes) (Hugging Face dataset).
- **Qwen3:** Qwen Team, Qwen3 Technical Report. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
- **MMLU:** Hendrycks et al., Measuring Massive Multitask Language
  Understanding. [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)
- **HellaSwag:** Zellers et al., HellaSwag: Can a Machine Really Finish Your
  Sentence? [arXiv:1905.07830](https://arxiv.org/abs/1905.07830)
- **IFEval:** Zhou et al., Instruction-Following Evaluation for Large
  Language Models. [arXiv:2311.07911](https://arxiv.org/abs/2311.07911)

More related work: [docs/literature_survey.md](docs/literature_survey.md).
