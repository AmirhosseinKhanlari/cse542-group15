# Selective familiarity and conditional error prediction: mathematical note

**Status:** research note for the `research/selective-familiarity` branch. This note fixes definitions and derives the
claims that the experiments test. It deliberately separates population statements (theorems) from empirical
hypotheses (things that can be true or false in a finite dataset), and it separates estimation bias from variance and
from selection bias.

Notation follows the research brief.

| Symbol | Meaning |
| --- | --- |
| `D_train` | historical reference set used by exact retrieval (the workload's `REF` rows) |
| `x` | one flow's binned feature vector |
| `d_k(x)` | distance from `x` to its `k`-th nearest reference row (number of differing valid features) |
| `S(x)` | unfamiliarity score; the experiments use `S = d_1` unless stated otherwise |
| `f(x)` | deployed classifier's predicted label |
| `E(x)` | `1[f(x) != y]`, the classification-error indicator |
| `U(x)` | classifier uncertainty available without retrieval (the experiments use `U = 1 - max_probability`) |
| `pi` | `P(E = 1)`, the baseline error probability |
| `tau` | unfamiliarity threshold |
| `A_tau` | selection event `{S > tau}` (the unfamiliar tail) |
| `p_tau` | `P(A_tau)` |

All probabilities are over a well-defined evaluation distribution. The derivation does not assume independence between
`S`, `U` and `E`; it only assumes that the events have positive probability where required.

## 1. Marginal enrichment: when does a tail over-represent errors?

### Theorem 1 (tail enrichment Bayes identity)

Assume `0 < pi < 1` and `p_tau = P(S > tau) > 0`. Then

```
P(E = 1 | S > tau) > pi
    <=>  P(S > tau | E = 1) > P(S > tau | E = 0).
```

**Proof.** By Bayes' theorem,

```
P(E = 1 | S > tau) = P(S > tau | E = 1) * pi / p_tau,
```

and by the law of total probability,

```
p_tau = P(S > tau | E = 1) * pi + P(S > tau | E = 0) * (1 - pi).
```

Therefore

```
P(E = 1 | S > tau) > pi
<=> P(S > tau | E = 1) * pi > pi * p_tau                 (multiply by p_tau > 0)
<=> P(S > tau | E = 1) > p_tau                           (divide by pi > 0)
<=> P(S > tau | E = 1) > P(S > tau | E = 1) * pi
                          + P(S > tau | E = 0) * (1 - pi)
<=> P(S > tau | E = 1) * (1 - pi)
        > P(S > tau | E = 0) * (1 - pi)
<=> P(S > tau | E = 1) > P(S > tau | E = 0).             (divide by 1 - pi > 0)
```

The strict inequality is the one in the brief. If `pi = 0` or `pi = 1` the ratio `P(E|A)/pi` is degenerate, and if
`p_tau = 0` the conditional probability `P(E|A_tau)` is undefined. Both conditions are stated explicitly because
selection rules that choose an empty tail are common at extreme quantiles in finite samples.

### Equivalent operational forms

Define the **error enrichment ratio**

```
R(tau) = P(E = 1 | S > tau) / pi
       = P(S > tau | E = 1) / p_tau.
```

Then `R(tau) > 1` exactly when the unfamiliar tail has a higher error rate than the population. Two consequences are
used in the analysis:

- **Captured errors.** The fraction of all errors captured by the tail is
  `C(tau) = P(S > tau | E = 1) = R(tau) * p_tau`. Thus a tail can have a large `R` but capture few errors if `p_tau`
  is tiny. The experiments report both quantities at every coverage.
- **Likelihood-ratio form.** With `LR(tau) = P(S > tau | E = 1) / P(S > tau | E = 0)`,
  `P(E|A_tau) = pi * LR / (pi * LR + 1 - pi)`. `LR = 1` is the null of equal selection rates; `LR > 1` is the
  familiar "errors are more likely to be unfamiliar" statement.

### What Theorem 1 does and does not say

- It is a population identity. It does **not** say that a useful threshold exists. `R(tau) > 1` can hold at a threshold
  that is operationally useless because `p_tau` is tiny or because the absolute error rate remains low.
- It does **not** say that `S` adds information beyond `U`. A classifier can be uncertain precisely on unfamiliar
  inputs, so `S` and `E` can be correlated while `S` is redundant given `U`.
- It says nothing about direction of causation. Unfamiliarity may be a consequence of errors (e.g., an unusual class
  is both hard and far from the reference) rather than a cause.
- The threshold must be fixed independently of the evaluation labels. Selecting `tau` to maximise the observed
  enrichment on the same rows produces an optimistically biased estimate. The experiments calibrate `tau` on `CAL`
  rows and evaluate on `STREAM`; the fixed-budget ranking is reported separately and labelled retrospective.

### Finite-sample version: bias, variance and selection

For `n` rows with a fixed selected set `A` of size `m`, let `p = P(E = 1 | A)`, `q = P(E = 1 | A^c)`, and
`pi = (m p + (n - m) q) / n`. The plug-in estimator is

```
R_hat = (sum_{i in A} E_i / m) / (sum_i E_i / n).
```

This is a ratio of two correlated proportions. It is consistent, but it is **not universally biased upward**. A
delta-method expansion gives

```
E[R_hat] - R  ~=  p (n - m) q (p - q) / (n^2 pi^3) + O(n^-2).
```

The sign therefore depends on whether the selected set is enriched (`p > q`, positive term) or depleted
(`p < q`, negative term), and the term is `O(1/n)`. For an enriched tail it is usually positive, but it is not the
dominant low-coverage problem.

The dominant problems at small `m` are different:

1. **Variance.** `Var(R_hat)` is of order `1/m` (the leading term is `R^2 (1-p)/(m p)`), so the confidence interval
   can be very wide. If `m` is small and `E[selected] = 0`, `R_hat` is zero; if the first error appears, the ratio can
   jump sharply. Neither event is evidence about the population.
2. **Selection bias.** Choosing `tau`, the coverage, the tail, or the best of several metrics after looking at the
   evaluation labels makes the reported maximum optimistic. This is the winner's curse, and it is not the same as the
   `O(1/n)` ratio bias above. Conditioning the analysis on a significant result has a similar effect.
3. **Support and regularity.** With fewer than 50 selected rows or fewer than 10 selected errors, ratios are reported
   as `insufficient`, not as estimates.

The experiments therefore calibrate thresholds on `CAL`, use cluster-bootstrap intervals on `STREAM`, pre-register the
coverage grid and Holm-correct it, and separate the deployable-threshold estimate from the retrospective fixed-budget
curve.

### Discrete familiarity scores: attainable coverage and tie-breaking

`S = d_1` is a count of differing binned features. It takes at most `p + 1` values, where `p` is the number of
features (109 in feature set B). Its distribution therefore has atoms, often a large atom at zero. This has three
consequences.

1. **A threshold has an attainable coverage, not an arbitrary one.** For the high tail, a threshold `tau` selects
   `{S > tau}` and has coverage `P(S > tau)`. As `tau` moves through the support, coverage jumps by the mass of each
   atom. The attainable coverages are the upper-tail masses `{P(S > s) : s in support}` plus `0` and `1`. A nominal
   coverage such as 0.5% may lie strictly between two attainable values. A deployable threshold then selects either
   more or fewer rows than requested. The realised rate must be reported; it is not correct to describe the policy as
   exactly 0.5% when the threshold selects 0.8%.
2. **Fixed-budget ranking is a different policy.** Selecting the exact top `m = round(c n)` rows by score is always
   possible, but if the boundary falls inside an atom it splits a tie group. The resulting set is a
   threshold-plus-tie-break rule, not a pure distance threshold. It is label-free and deployable if `m` is fixed in
   advance and the tie-break is part of the policy, but it is not the same as "use the distance threshold that gives
   0.5% on calibration".
3. **Tie-breaking must not carry label information.** The experiments use a fixed splitmix64 key
   `hash64(20261203, row_uid)`. The key is computed from the row identifier and a frozen seed only. It never uses the
   label, the prediction, the probability, or the familiarity score. The same key is used for every method and both
   tails. Tests verify that permuting the input row order does not change the selected row set, and the analysis
   reports the boundary tie-group size and the selected fraction from that group. A hash is a deterministic
   pseudo-random tie-break, not true randomisation; if row identifiers were correlated with the label, splitting a tie
   group could still select a biased subset. That is checked as a composition diagnostic after evaluation, not assumed
   away.

**Matched budgets.** Selection comparisons use the same `m` for every method (`m = round(c n)`) and the same tie key.
This is the primary fair comparison and is labelled retrospective because the evaluation stream was inspected in
earlier experiments. The deployable-threshold analysis is reported alongside it with its realised coverage. If two
deployable policies realise materially different coverages, they are not compared as if the budgets were equal; the
matched-`m` comparison and a coverage-stratified summary are reported instead.

## 2. Conditional information: does familiarity add anything beyond uncertainty?

Let `U` be any classifier-derived uncertainty available without retrieval. The question is whether

```
P(E = 1 | U, S) != P(E = 1 | U),
```

equivalently whether the conditional mutual information

```
I(E; S | U) = H(E | U) - H(E | S, U)
```

is positive.

### Proposition 1 (conditional independence implies no incremental selection value, including randomised policies)

Assume `E` is conditionally independent of `S` given `U`. Let `g(u) = P(E = 1 | U = u)`. A selection policy is a
measurable function `pi(u, s) in [0, 1]`, where `pi(u, s)` is the probability of selecting a row with `U = u` and
`S = s`; the policy may use external randomness independent of `E`. Its expected coverage is
`c = E[pi(U, S)]`.

Then the selected error probability is

```
P(E = 1 | selected) = E[pi(U, S) g(U)] / c = E[m(U) g(U)] / c,
where m(u) = E[pi(u, S) | U = u].
```

The achievable `m` are exactly the measurable functions `u -> [0, 1]` (take `pi(u, s) = m(u)`), and the coverage
constraint is `E[m(U)] = c`. The optimal policy is a threshold on `g(U)` with randomised tie-breaking at the
threshold:

- choose `t` such that `P(g(U) > t) <= c <= P(g(U) >= t)`;
- select every row with `g(U) > t`;
- select no row with `g(U) < t`;
- select a row with `g(U) = t` with probability
  `q = (c - P(g(U) > t)) / P(g(U) = t)` when the denominator is positive.

This attains the maximum of `E[m(U) g(U)]` subject to the coverage constraint. No function of `S` improves the
population selected error probability once `U` is known.

**Proof.** Conditional independence gives `P(E = 1 | U, S) = g(U)` almost surely, hence the first equality. For the
optimisation, suppose a feasible `m` has `m(u) < 1` and `m(u') > 0` for two points with `g(u) > g(u')`. Transferring a
small amount of selection probability from `u'` to `u` leaves `E[m(U)]` unchanged and increases `E[m(U) g(U)]` by the
difference in `g` times the transferred mass. Repeating this exchange until no such pair remains yields the threshold
form. The level set `g(U) = t` may have positive probability when `U` is discrete or when `g(U)` has atoms; the
fractional `q` is then exactly what is needed to satisfy the coverage constraint. Existence of `t` follows from the
quantile definition. QED.

**Why randomisation is necessary.** A deterministic function of `U` selects whole atoms of the distribution of `U`.
If the budget falls strictly inside an atom, no deterministic policy attains it exactly. For example, let
`P(U = 1) = 0.5`, `g(0) = 0.1`, `g(1) = 0.9`, and `c = 0.25`. The deterministic policies have coverage `0`, `0.5`, or
`1`; the best feasible deterministic policy at coverage at least `0.25` is to select `U = 1` at coverage `0.5`. The
randomised policy that selects `U = 1` with probability `0.5` attains coverage `0.25` and selected error probability
`0.9`, which is the population optimum. If `U` is continuous and the threshold has zero mass, `q = 0` and a
deterministic threshold is optimal. In the experiments, `U = 1 - max_probability` is discrete at the floating-point
level and the hash tie-break implements the fractional boundary rule for the fixed-budget analysis.

**What this does not say.** Proposition 1 is a statement about the population and about a policy that knows the true
`g`. It does not say that an estimated `g` is sufficient in finite samples, that a particular model of `U` captures all
available uncertainty, or that `S` is useless as a proxy for the unobserved part of `P(E | U, S)`. It only says that if
the conditional independence holds and `g` is known, `S` cannot improve selection.

### Conditional mutual information and held-out log-loss

Let

```
p(u)   = P(E = 1 | U = u),
q(u, s) = P(E = 1 | U = u, S = s),
```

and let `L(r)` be the expected Bernoulli log-loss (natural logarithms) of a predictor `r`:

```
L(r) = E[-E log r(U, S) - (1 - E) log(1 - r(U, S))].
```

For the true conditional probabilities,

```
L(p) = H(E | U),      L(q) = H(E | U, S),
I(E; S | U) = H(E | U) - H(E | U, S) = L(p) - L(q).
```

For fitted predictors `p_hat` and `q_hat`,

```
L(p_hat) = H(E | U)     + E[KL(p(U)     || p_hat(U))],
L(q_hat) = H(E | U, S)  + E[KL(q(U, S)  || q_hat(U, S))],
```

so the expected held-out log-loss improvement is

```
L(p_hat) - L(q_hat)
    = I(E; S | U)
      + E[KL(p(U) || p_hat(U))]
      - E[KL(q(U, S) || q_hat(U, S))].
```

On a finite held-out sample, add sampling error `eps_n`:

```
Delta_hat = I(E; S | U) + Delta_KL + eps_n,
Delta_KL  = E[KL(p || p_hat)] - E[KL(q || q_hat)].
```

This is the key correction to the earlier draft. `Delta_hat` is **not in general a lower bound** on conditional mutual
information. It is a lower bound only under the additional assumption that the `U+S` model's expected KL
approximation error is no larger than the `U`-only model's, for example when the models are nested and fitted
consistently and the larger model does not overfit. If `q_hat` is worse than `p_hat`, the difference can exceed the
true CMI; if `q_hat` is better, it can fall below it. If both models are correctly specified and consistent,
`Delta_KL -> 0` and `Delta_hat -> I`, but spline models are not guaranteed to be correctly specified.

The experiments therefore report two separate objects:

- **Empirical incremental predictive value:** the held-out difference in log-loss, Brier score and AUROC between the
  `U+S` and `U`-only models, with paired cluster-bootstrap intervals. This is a property of the fitted model classes
  on the evaluation population. It is the quantity relevant to a decision that would actually use one of these models.
- **Estimated conditional mutual information:** a stratified estimator on discretised `(U, S)` and a separate
  permutation diagnostic. This estimates `I(E; S_bin | U_bin)`, not the full `I(E; S | U)`.

**Correction after review:** coarsening the conditioning variable does not preserve the proposed inequality.
For example, if `U` is a fair bit, `E = U`, `S = U`, and `U_bin` is constant, then
`I(E; S | U) = 0` but `I(E; S | U_bin) = log(2)`. Thus the coarsened CMI is not generally a lower
bound on the continuous-conditioning CMI. It remains a descriptive, distinct estimand.
The stratified plug-in estimator is still biased in
finite samples; the Miller-Madow correction subtracts `(r - 1)(c - 1) / (2n)` nats per stratum, but it does not
guarantee an unbiased estimate. The estimate is reported with a support check and is not used as a decision statistic.

**Permutation diagnostic and its null.** The stratified permutation test shuffles `S_bin` within each `U_bin` and
compares the resulting statistic with the observed one. Its null is

```
H0_bin: E independent of S_bin given U_bin,
```

and its validity requires exchangeability of `S_bin` across `E` within each bin. This is **not** the null
`H0: E independent of S given U`. Coarsening `U` can create dependence within a bin even when `H0` holds, because the
bin is a mixture over `U`; conversely, dependence can average out within a coarse bin. A rejection therefore does not
prove `I(E; S | U) > 0`, and a failure to reject does not prove `I(E; S | U) = 0`. The permutation p-value is reported
as a descriptive diagnostic for the chosen discretisation, not as a confirmatory test of H2.

### Negative results: four distinct conclusions

Failure to demonstrate incremental predictive value is not evidence of conditional independence. The report uses the
following categories, fixed before evaluation.

| Observation | What it supports | What it does not support |
| --- | --- | --- |
| `Delta AUROC >= 0.01` with 95% lower bound `> 0`, and a log-loss or Brier improvement with lower bound `> 0`, and conditional enrichment in the high-confidence stratum | Evidence of incremental information for the tested models and population | A claim that the improvement is large enough for a particular operational cost, or that it generalises to another classifier |
| One-sided 95% upper bound on `Delta AUROC < 0.01` and on `Delta log-loss < 0.005` (or Brier `< 0.001`), with adequate support and model diagnostics passing | Evidence that any improvement is smaller than the pre-declared practical threshold for the tested models | `I(E; S | U) = 0`; a different model class, a different `U`, or a different population may still carry incremental information |
| Confidence interval includes both `0` and the practical threshold, or the minimum detectable effect exceeds the threshold | Insufficient statistical power / inconclusive | Either presence or absence of a meaningful effect |
| Calibration slope/intercept, ECE, overlap, or optimisation diagnostics fail; the `U+S` model is worse than the `U`-only model in ways consistent with overfitting | A failure of the fitted models or the estimation procedure | Any conclusion about `I(E; S | U)` |

The phrase "no evidence of incremental value" is a statement about the experiment. It is not the same as "evidence of
no incremental value", and neither is the same as conditional independence.

### Why this matters for the experiment

A marginal association between `S` and `E` is not evidence for H2. The experiments therefore:

1. compare capacity-matched `U`-only and `U+S` error models trained on `CAL` and evaluated on `STREAM`;
2. report conditional enrichment inside pre-defined `U` strata (including the high-confidence stratum where a
   selective policy would actually be used);
3. report the empirical incremental predictive value and the discretised CMI estimate separately, with the
   decomposition above and the permutation diagnostic clearly labelled;
4. use fixed-budget selection at the same `m` for every method and the same label-independent tie key, and report the
   deployable-threshold analysis with its realised coverage.

A naive histogram estimator of conditional mutual information in many bins is severely biased upward at finite `n`.
That is why the CMI estimate is coarse, supported, and corrected, and why it is not the primary decision statistic.

## 3. Counterexamples

The constructions below are implemented and tested in
`experiments/selective_familiarity/counterexamples.py` and `tests/test_selective_familiarity.py`. Population values
are exact where stated; any finite-sample simulation is labelled as such and is not used to define the counterexample.

### 3.1 Covariate shift without increased unfamiliarity

**Construction.** The reference contains two exact modes: 50% at `x = 0` with label 0 and 50% at `x = 1` with label 1.
The deployed distribution shifts to 90% at `x = 0` and 10% at `x = 1`. The classifier predicts label 0 for `x < 0.5`
and label 1 otherwise.

**Result.** `d_1(x) = 0` for every deployed point because both modes are in the reference. The classifier is perfect on
both distributions, so `P(E = 1)` does not increase either. A covariate shift occurred, but the unfamiliarity score and
the error rate are unchanged.

**Assumption and implication.** This is a shift *within the support of the reference*. It shows that "the input
distribution changed" and "flows are unfamiliar" are different statements. A drift detector based only on `d_1` can
miss a pure prior shift (or a shift between known modes). If the classifier is imperfect and its error rate differs
between the two modes, the aggregate error can change through **class composition** even with `d_1 = 0`; that is a
composition effect, not evidence that familiarity predicts errors.

A variant with labels flipped at the same inputs (`P(y|x)` changes) produces increased error with `d_1 = 0`. That is
concept shift, not covariate shift, and it is a reminder that `S` measures input novelty, not label change.

### 3.2 Increased unfamiliarity without increased classification error

**Construction.** Fix a dimension `m >= 1` of irrelevant features. The reference contains two points,

```
(0, 0, ..., 0)  with label 0,
(1, 0, ..., 0)  with label 1,
```

where the first coordinate is `x_1` and the remaining `m` coordinates are irrelevant. The classifier uses only `x_1`.
Deployment points have `x_1` in `{0, 1}` (balanced) and every irrelevant coordinate set to a value in a different
bin from `0` (the synthetic test uses bin index `2`).

**Result.** The classifier is still perfect because the label depends only on `x_1`. The Hamming distance is exactly
`m`: the first coordinate matches one of the two reference points, and each of the `m` irrelevant coordinates differs
from both reference points. Thus `d_1 = m`, while `P(E = 1) = 0`. For `m = 1` the distance is one, not "large"; the
point of the construction is that it grows linearly with the number of irrelevant features, up to the dimension of the
representation.

**Assumption and implication.** The distance is computed over all features in the representation, including features
that are irrelevant or redundant for the label. Novelty in irrelevant features raises `S` without raising `E`. A
single-feature perturbation can increase the binned Hamming distance by at most one; an arbitrarily large distance
requires many differing features, not one feature with a large numeric value. This is why a marginal `S`-`E`
association can be weak, and why a strong association would still need a conditional analysis. It also shows that a
radius-based retrieval trigger can fire on harmless novelty.

### 3.3 Weak global AUROC despite a useful extreme tail

**Construction.** The population is a two-component mixture:

- **Bulk:** 99.5% of rows, `S ~ Uniform(0, 1)`, `E ~ Bernoulli(0.1)`, independent of `S`.
- **Tail:** 0.5% of rows, `S = 2`, `E = 1` deterministically.

**Exact population values.** Let `b = 0.995`, `t = 0.005`, and `e_b = 0.1`. Then:

```
pi = t * 1 + b * e_b = 0.005 + 0.0995 = 0.1045.
Tail error rate = 1.
Enrichment R = 1 / pi = 2000 / 209 = 9.56937799...
Captured errors = t / pi = 10 / 209 = 0.04784689... = 4.784689...%.
```

For the AUROC, the error distribution puts mass `t / pi` on the tail and `b e_b / pi` on the bulk errors, while every
non-error is in the bulk. A tail error beats every non-error, and two bulk scores are tied in distribution:

```
AUROC = [t * 1 + b e_b * (1/2)] / pi
      = [0.005 + 0.04975] / 0.1045
      = 219 / 418
      = 0.52392344...
```

The exact average precision is

```
AP = t / pi + (b e_b / pi) * integral_0^1
         (t + b e_b u) / (t + b u) du
   = 0.16587792...,
```

which is close to the finite-sample value 0.164 quoted in the earlier draft. A seeded 200,000-row simulation is a
finite-sample estimate and will differ from these population values; the tests assert the exact formulas, not a noisy
simulation.

| Quantity | Exact population value |
| --- | ---: |
| Baseline error `pi` | 0.1045 |
| Error rate in the top 0.5% tail | 1.000 |
| Enrichment `R` in the top 0.5% tail | 9.569 |
| Fraction of all errors captured by the top 0.5% | 4.785% |
| Global AUROC of `S` for `E` | 0.5239 |
| Global AUPRC of `S` for `E` | 0.1659 |

The global ranking metric is barely above chance, yet the extreme tail is perfectly enriched. Conversely, the tail
captures only 4.785% of errors because it is only 0.5% of the population.

**Assumption and implication.** This is a mixture in which the score is uninformative for most of the mass and
perfectly informative in a small region. Global AUROC and AUPRC are averages that can hide such a region; a selective
analysis must report coverage, enrichment and captured-error fraction together. A practically useful tail must be
both enriched and large enough, or the absolute number of captured errors is negligible.

### 3.4 Strong marginal familiarity-error correlation without incremental information

**Construction.** A latent `U` is 1 with probability 0.2. Given `U = 1`, `E ~ Bernoulli(0.9)` and
`S ~ Normal(2, 0.7)`; given `U = 0`, `E ~ Bernoulli(0.1)` and `S ~ Normal(0, 0.7)`. `S` is independent of `E` given
`U` by construction.

**Exact population values.** The marginal error probability is `pi = 0.2 * 0.9 + 0.8 * 0.1 = 0.26`. The marginal
AUROC of `S` is `0.8182...`, the marginal AUROC of `U` is `0.8326...`, and the AUROC of `S` within each `U` stratum is
exactly `0.5`. The first two follow from the Gaussian mixture; the within-stratum value follows from independence.

| Quantity | Population value |
| --- | ---: |
| Baseline error `pi` | 0.260 |
| Global AUROC of `S` for `E` | 0.818 |
| Global AUROC of `U` for `E` | 0.833 |
| AUROC of `S` within `U = 0` | 0.500 |
| AUROC of `S` within `U = 1` | 0.500 |

`S` looks strongly predictive in the marginal analysis, but within each uncertainty stratum it is uninformative.
`I(E;S|U) = 0`; any selection policy that already knows `U` gains nothing from `S`.

**Assumption and implication.** `U` must be observed by the policy, and the construction assumes the correct
conditional model. In practice `U` is a noisy, possibly miscalibrated classifier score, so `S` can still be a useful
proxy for the unobserved part of the conditional error probability. The counterexample is a warning against reading a
high marginal AUROC as incremental value; it is not a claim that every real classifier's `U` is sufficient.

### 3.5 Degenerate cases and discrete scores

- If `pi = 0`, there are no errors to enrich; every enrichment ratio is undefined or infinite by convention. Report
  absolute counts, not ratios.
- If `pi = 1`, every row is an error; enrichment is identically 1.
- If `p_tau = 0`, the conditional error probability is undefined. This occurs at coverage levels below the smallest
  attainable tail mass (for example, a discrete score with a large atom at its maximum).
- If `S` is constant, every threshold selects either everything or nothing; `S` cannot rank rows.
- If `S` is discrete, a threshold realises only the tail masses of its atoms. A nominal coverage that falls inside an
  atom is not attainable by any threshold, and the realised coverage must be reported. Fixed-budget ranking can split
  the atom with a label-independent tie-break, but that is a different policy.

The analysis scripts guard these cases and report `NA` or `insufficient` rather than dividing by zero.

## 4. From population statements to empirical hypotheses

| Statement | Type | What would falsify it | What a failure would mean |
| --- | --- | --- | --- |
| Theorem 1 | Mathematical identity | Nothing; it is a consequence of Bayes' theorem under its assumptions | Not applicable |
| H1: a useful threshold exists | Empirical | Enrichment is not materially above 1 at the pre-registered coverage, or its CI includes 1, or captured-error fraction is negligible | No useful selective tail was demonstrated at that budget; it does not show that no tail exists at another budget |
| H2: `I(E;S|U) > 0` | Empirical | `U+S` does not improve held-out error prediction over capacity-matched `U` at the practical threshold, conditional enrichment is absent, and the CMI estimate is unsupported | Failure to demonstrate incremental value for the tested models; not evidence of `I(E;S|U) = 0` |
| H3: operational utility | Empirical/decision | No improvement in labeling or drift detection at matched budget/false-alarm rate, or improvement is smaller than its cost | The statistical signal, if any, does not translate into an operational gain |

A statistically significant but operationally negligible result is not GO. The decision rules, equivalence bounds and
minimum practically meaningful improvements are fixed in the [preregistration](preregistration.md).

## 5. Systems caveat

Selecting observations **after** computing their exact kNN scores does not reduce retrieval cost. The score is needed
for every flow to decide whether to select it. A genuine saving requires a separate mechanism, for example:

- a radius query that answers only "is `d_1 <= r`?" and can terminate early (with an exactness/correctness argument);
- a cheaper approximate pre-filter followed by exact verification on the selected region;
- conditional retrieval only for a subset chosen by a signal that does not itself require retrieval.

The experiments measure statistical usefulness first. No backend is optimised in this investigation, and no retrieval
cost saving is claimed from post-hoc selection. The discrete-score and tie-breaking discussion in Section 1 applies
to any operational threshold: a threshold policy should report the coverage it actually attains, not the coverage it
was nominally asked to attain.
