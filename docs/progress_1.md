# Progress Report 2: Quantization Method and Recovery of Tool Calling

**Repository:** https://github.com/hassaanmuzammil/quantization-recovery-tool-calling
**Date:** 2026-11-29
**Previous report:** `docs/progress_0.md` (2026-11-23)

## 1. Summary

Since the last report we did two things.

First, we found a bug in how our BFCL evaluation served quantized models.
It made every quantized model look much worse at tool calling than it is.
With the bug fixed, the picture from the last report changes: distillation
on general text recovers tool calling about as well as it recovers general
ability.

Second, we compared three ways of quantizing the model to 2 bits: our
original round-to-nearest (RTN) and two calibrated methods, AWQ and GPTQ.
The calibrated methods do far less damage before recovery, but after
recovery all three end up in nearly the same place. The one exception is
GPTQ on parallel function calls, which recovery does not fix.

## 2. New terms

Terms from the previous report (q2, LoRA, KD, BF16, the BFCL categories and
so on) keep their meaning.

- **RTN (round-to-nearest):** our original quantizer, called "q2" in the
  last report. Each weight is rounded to the nearest of 4 levels spread
  evenly between its group's minimum and maximum. It uses no data.
- **Calibrated quantization:** quantizers that run a small amount of text
  (here 256 OpenHermes examples) through the model first, and use what they
  see to decide how to round. Both methods below are standard and widely
  used.
- **AWQ (Activation-aware Weight Quantization):** protects the weights that
  matter most for typical inputs by rescaling them before rounding. To do
  that it also adjusts the normalization layer that feeds gate/up, so that
  layer differs slightly from the original.
- **GPTQ:** rounds weights one column at a time and adjusts the remaining,
  not-yet-rounded weights of the same matrix to cancel the rounding error.
  It changes only the quantized gate/up weights.
- **% of BF16:** a model's score divided by the BF16 score. Unlike
  recovery %, it does not depend on how far the quantized model fell, so
  it lets us compare models quantized in different ways on one scale.
- **Call-required BFCL categories:** the five categories where the correct
  answer is a function call (all except `live_irrelevance`). When we average
  BFCL into one number we use only these, because `live_irrelevance`
  rewards making no call, so a model that cannot produce valid calls scores
  high on it.

## 3. A serving bug invalidated earlier tool-calling results

Recent versions of the Hugging Face library save a model's position-encoding
setting (`rope_theta`) in a new place in the model's configuration file.
The older version used by our BFCL serving software does not look there.
When it does not find the setting, it silently falls back to a default of
10,000 instead of the 5,000,000 that Qwen3 was trained with. Every
quantized or recovered model that we saved ourselves was therefore served
with the wrong position encoding. The BF16 model was not affected, because
it is loaded from the original download.

The effect is large. The same AWQ model scores 1.55% on BFCL `live_simple`
with the wrong setting and 46.51% with the right one, and the faulty runs
fail in exactly the way we had attributed to quantization: calls the
benchmark cannot parse. The fix is a few lines: we now write the setting in
both places when saving.

**What this changes in the previous report:**

- **Invalid:** every BFCL score for a quantized or recovered model, the
  formatting analysis built on them (including the extra-`}` error), and
  Findings 1–5, which rest on those scores.
- **Still valid:** all general benchmark results (MMLU, HellaSwag, IFEval
  are run with the newer library) and Finding 6 (our recovered general
  scores match the paper's).
- **Not yet re-run:** q4, xLAM-10k KD and xLAM-10k SFT. Their tool-calling
  results, and so the conclusions about tool-calling training data (RQ2),
  are open again.

## 4. Experiments

All three quantizers use the same setting as before: 2-bit, groups of 32
weights, gate/up projections only. Each quantized model is then recovered
with the same KD recipe as before (rank-64 LoRA on gate/up, OpenHermes-10k,
1 epoch, learning rate `5e-4`). Full details are in `docs/experiments.md`
(Experiments 7–9).

| Model | Quantizer | Recovery | Status |
|---|---|---|---|
| q2 RTN | RTN (no data) | none | Done (re-run on BFCL) |
| q2 RTN + KD | RTN | KD, effective batch 64, 1× H100 | Done (re-run on BFCL) |
| q2 AWQ | AWQ (256 calibration examples) | none | Done |
| q2 AWQ + KD | AWQ | KD, effective batch 32, 2× A100 | Done |
| q2 GPTQ | GPTQ (same 256 examples) | none | Done |
| q2 GPTQ + KD | GPTQ | KD, effective batch 32, 2× A100 | Done |

Each number below is the average over a benchmark's reported scores: two
for HellaSwag, five for MMLU, four for IFEval, and the five call-required
BFCL categories. All BFCL scores use the corrected setting.

| Benchmark | BF16 | q2 RTN | q2 AWQ | q2 GPTQ | RTN + KD | AWQ + KD | GPTQ + KD |
|---|---:|---:|---:|---:|---:|---:|---:|
| HellaSwag | 60.82 | 46.05 | 53.31 | 51.84 | 56.30 | 56.27 | 55.53 |
| MMLU | 71.57 | 49.18 | 59.89 | 57.86 | 63.37 | 64.40 | 63.00 |
| IFEval | 87.16 | 58.06 | 72.91 | 77.77 | 79.79 | 77.41 | 79.83 |
| BFCL (5 categories) | 87.33 | 2.20 | 54.42 | 44.08 | 82.82 | 83.79 | 69.11 |

All values are percentages.

## 5. Key findings

**1. Calibration greatly reduces the damage of 2-bit quantization.** Before
any recovery, AWQ and GPTQ keep 81–89% of BF16 on the general benchmarks,
against 66–76% for RTN. The difference is largest for tool calling: RTN
keeps 3% of BF16's BFCL score, AWQ 62% and GPTQ 51%. Between the two
calibrated methods there is no clear winner: AWQ is ahead on HellaSwag,
MMLU and BFCL, GPTQ on IFEval.

**2. After recovery, the choice of quantizer barely matters.** KD brings all
three models to 88–92% of BF16 on every general benchmark, and RTN and AWQ
to 95–96% on BFCL. On the general benchmarks, the models that started far apart
end up within about 2.5 points of each other, close to the run-to-run
variation we have seen. Recovery therefore makes up most of what calibration gains.

![Percentage of BF16 before and after KD](figures/p1_fig1_percent_of_bf16.png)

*Figure 1. Each model's score as a percentage of BF16, before recovery
(left) and after OpenHermes-10k KD (right). Before recovery the three
quantizers are far apart, especially on BFCL; after recovery they are close
together, except GPTQ on BFCL (Finding 4).*

This strengthens the "upper bound" idea from Finding 6 of the last report.
There, two different 2-bit recipes (ours and the paper's) recovered to the
same general scores. Here, three more quantizers do the same, with very
different starting points. Recovery of a 2-bit gate/up model seems to
approach a ceiling of roughly 90% of BF16 regardless of how the model was
quantized.

**3. General-text distillation recovers tool calling well.** This reverses
Finding 1 of the last report, where recovery looked strongly
capability-dependent (17% of the `live_simple` loss recovered). With the
bug fixed, RTN + KD recovers 90% of the `live_simple` loss and keeps 95% of
BF16 across the five call-required categories, more than it keeps on the
general benchmarks. This happens without any tool-calling training data.
Malformed calls almost disappear (7 of 258 `live_simple` cases, down from
243 before recovery); most remaining errors are wrong argument values.

![BFCL by category after KD](figures/p1_fig2_bfcl_categories_after_kd.png)

*Figure 2. Official BFCL accuracy by category after KD, next to BF16.
RTN + KD and AWQ + KD are within a few points of BF16 in every category.
GPTQ + KD matches them except on `parallel`.*

**4. The outlier: GPTQ after recovery fails at parallel calls.** GPTQ + KD
scores 26.50% on `parallel` (BF16: 92.50%, AWQ + KD: 83.50%), even though it
matches the other recovered models on single-call categories. Only 5 of its
failures are scored as the wrong function or arguments; the rest are
formatting failures at the boundary between one call and the next. Most of its
failures write the first call correctly, then write the following calls
without their opening `<tool_call>` tag, so the benchmark sees only one
call:

```text
<tool_call>
{"name": "calculate_bmi", "arguments": {"height": 6.0, "weight": 80}}
</tool_call>
{"name": "calculate_bmi", "arguments": {"height": 5.6, "weight": 60}}
```

![How BFCL parallel outputs were scored](figures/p1_fig3_parallel_outcomes.png)

*Figure 3. What happened to each of the 200 `parallel` cases. Before
recovery, both calibrated models often leave the last call unclosed (yellow).
Recovery fixes this for AWQ, but GPTQ + KD instead starts omitting the
opening tag of later calls (pink, 105 cases). Only 5 of its 200 outputs
are scored as the wrong function or arguments.*

The data does not tell us why this happens to GPTQ and not to AWQ. KD on
general text never shows the model a tool call, so the tokens between two
calls are only changed as a side effect of training, and a single run may
land on either side. The cheapest test is a second training seed. If the
score rises towards AWQ's, the outlier is run-to-run variation; if not, it
is specific to how GPTQ damages the model.

**5. Recovered models decline less often than BF16.** On `live_irrelevance`,
where no offered function fits, BF16 correctly makes no call in 81.11% of
cases. The recovered models do so less often: 72.62% (RTN + KD), 68.10%
(AWQ + KD) and 53.51% (GPTQ + KD). Recovery restores the ability to call
functions somewhat more than the judgement of when not to.

## 6. Caveats and open issues

- **Single runs:** every number comes from one training run and one
  evaluation. A repeated evaluation of the same model moved IFEval by about
  2 points, so differences of that size are not conclusive.
- **RTN recovery recipe differs:** RTN + KD was trained with effective
  batch 64 on one H100; AWQ + KD and GPTQ + KD with effective batch 32 on two
  A100s. The comparison after recovery is close but not exactly matched.
- **Calibration and KD data overlap in kind:** AWQ and GPTQ are calibrated
  on OpenHermes text, the same kind of text used for KD (no examples are
  shared). Calibrating on tool-calling text might change the picture for
  tool calling.
- **Earlier experiments still to re-run:** q4, xLAM-10k KD and xLAM-10k SFT
  on BFCL (Section 3).

## 7. Next steps

1. **Re-run BFCL for q4, xLAM KD and xLAM SFT** with the fix, to settle RQ2
   (does tool-calling training data help?) on correct numbers.
2. **Understand the GPTQ outlier:** re-score `parallel` with formatting
   repaired to confirm that only the format is wrong, then train GPTQ + KD
   with a second seed.
3. **Match the RTN recipe:** re-train RTN + KD with effective batch 32 so
   all three recovered models differ only in the quantizer.
4. **Add seeds** to the main comparisons, so that differences of a few
   points can be tested properly.

## 8. Questions for feedback

1. Given that general-text KD now recovers most tool calling, is RQ2
   (tool-calling training data) still the most useful question, or should
   we shift towards what limits recovery at about 90% of BF16?
2. Is the convergence in Finding 2 worth testing directly, for example with
   more quantizers or another bit width, as evidence of a recovery ceiling?
3. How much effort should go into the GPTQ `parallel` outlier, given that it
   may be single-run variation?
4. Should the comparison include calibration on tool-calling text, or keep
   calibration on general text as the standard setting?
