# Pre-Registered Predictions: Student Distillation Variants on `SentNoB`

This document pre-registers our theoretical ranking and mechanistic expectations for the four `csebuetnlp/banglabert_small` student training objectives **prior to writing or executing any student training code**.

---

## 1. Experimental Setup & Student Objectives

All models are trained on the cleaned, leak-free `SentNoB` training split (`10,415` examples), selected on the cleaned validation split (`1,503` examples), and evaluated once on the untouched official test split (`1,586` examples) across $K = 3$ sentiment classes (`0 = Neutral`, `1 = Positive`, `2 = Negative`). Let $y \in \{0, 1, 2\}$ denote the human gold label, $t \in \mathbb{R}^3$ the cached logits of the fine-tuned `csebuetnlp/banglabert` teacher, $s \in \mathbb{R}^3$ the student logits, and $T > 0$ the distillation temperature selected via validation sweep.

| Variant | Student Objective $\mathcal{L}(s; y, t)$ | Target Signal Added Relative to Simpler Variant |
| :--- | :--- | :--- |
| **`S1`** | $\text{CE}(y, s)$ | One-hot human gold label $e_y$ only (baseline). |
| **`S2`** | $0.5\,\text{CE}(y, s) + 0.5\,\text{CE}(\arg\max_k t_k, s)$ | Hard teacher pseudo-label $\hat{y}_t = \arg\max_k t_k$ mixed 50/50 with gold. |
| **`S4`** | $0.5\,\text{CE}(y, s) + 0.5\,T^2\,\text{KL}\!\left(\tilde{p}^{(T)} \parallel \text{softmax}(s/T)\right)$ | Teacher's temperature-scaled top-1 confidence $p_{\text{top}}$, with uniform non-top mass $(1 - p_{\text{top}})/2$ on each of the 2 remaining classes. |
| **`S3`** | $0.5\,\text{CE}(y, s) + 0.5\,T^2\,\text{KL}\!\left(\text{softmax}(t/T) \parallel \text{softmax}(s/T)\right)$ | Full softened teacher distribution $p^{(T)} = \text{softmax}(t/T)$, preserving exact relative mass between the 2 non-top classes. |

---

## 2. Pre-Registered Test Macro-F1 Ranking

$$\mathbf{S3 > S4 > S2 > S1}$$

**Expected Effect-Size Structure:**
- We predict **soft-target students (`S3`, `S4`) will outperform hard-target students (`S2`, `S1`)**, with the **`S2` $\to$ `S4`** transition contributing the largest single improvement.
- We predict **`S3 > S4`** and **`S2 > S1`** in expected value, but anticipate **narrow margins** on both steps—small enough that either gap could approach or overlap the 3-seed standard deviation (`± std`).

---

## 3. Theoretical Justification by Pairwise Transition

### 3.1 Why `S3 > S4` (Ordinal Inter-Class Geometry in $K = 3$ Sentiment, Tempered by In-Sample Overconfidence)
- **Single non-top degree of freedom:** Because `SentNoB` has $K = 3$ classes and probabilities lie on the 2-simplex, fixing the teacher's top probability $p_{\text{top}} = \max_k p^{(T)}_k$ leaves **only one scalar degree of freedom**: how the residual mass $1 - p_{\text{top}}$ splits between the second-most-likely class and the least-likely class. `S4` destroys this single degree of freedom by forcing both non-top probabilities to $(1 - p_{\text{top}})/2$, whereas `S3` preserves their exact ratio.
- **Ordinal structure of sentiment:** Unlike arbitrary 3-way object categories, `Negative`, `Neutral`, and `Positive` lie along an ordered polarity axis:
  - When a social-media comment is mildly `Positive` (or mildly `Negative`) with hedging or mixed clauses, `Neutral` is a far more plausible runner-up than the opposite polarity (`Negative` or `Positive`).
  - Conversely, on sarcastic or polarized ironic comments, the teacher may split probability between `Positive` and `Negative` while assigning minimal mass to `Neutral`.
  - Uniformly averaging the two non-top classes in `S4` pushes `banglabert_small` equally toward the plausible boundary neighbor and the implausible opposite pole. Preserving the runner-up asymmetry in `S3` conveys richer decision-boundary geometry ("dark knowledge").
- **Why the `S3 - S4` margin may be narrow:** The teacher is fine-tuned on the *same* `10,415` training examples on which it generates distillation logits. A full-sized `banglabert` encoder typically exhibits high in-sample confidence on its training set ($p_{\text{top}}$ close to $1$ at $T = 1$). Even after softening at $T > 1$, small residual mass $1 - p_{\text{top}}$ on memorized training rows compresses the absolute KL difference between $p^{(T)}$ and $\tilde{p}^{(T)}$, limiting how much extra signal `S3` can extract beyond `S4`.

### 3.2 Why `S4 > S2` (Instance-Adaptive Confidence Regularization vs. Discrete Hard Targets)
- **Unbounded logit pressure in `S2`:** `S2` trains purely against discrete targets $0.5\,e_y + 0.5\,e_{\hat{y}_t}$. Whenever the teacher agrees with the gold annotation ($\hat{y}_t = y$), `S2`'s target is strictly one-hot $[1, 0, 0]$, pushing the student's logits toward infinity with identical certainty on unmistakable praise and on noisy, colloquial, or code-mixed Bangla comments.
- **Instance-adaptive label smoothing in `S4`:** Even without asymmetric runner-up ratios, `S4` transfers the teacher's per-example certainty $p_{\text{top}}(x)$ at temperature $T > 1$ (scaled by $T^2$ so KL gradient magnitudes remain $O(1)$ relative to cross-entropy). Clean, unambiguous sentences keep sharp targets, whereas ambiguous or noisy comments receive higher-entropy targets with larger $(1 - p_{\text{top}})/2$ off-diagonal mass. This acts as data-driven, example-specific label smoothing that prevents the lower-capacity `banglabert_small` student from overfitting noisy social-media decision boundaries and improves Macro-F1 across minority (`Neutral`) and majority polarities alike.

### 3.3 Why `S2 > S1` (Selective Gradient Damping on Noisy / Ambiguous Gold Labels)
- **Equivalence on teacher-gold agreement:** By linearity of cross-entropy in the target distribution,
  $$0.5\,\text{CE}(y, s) + 0.5\,\text{CE}(\hat{y}_t, s) = \text{CE}\!\left(0.5\,e_y + 0.5\,e_{\hat{y}_t},\, s\right).$$
  On every training row where the fine-tuned teacher's argmax matches the gold label ($\hat{y}_t = y$), $0.5\,e_y + 0.5\,e_{\hat{y}_t} = e_y$, making `S2`'s loss **mathematically identical** to `S1`. Because `banglabert` was fine-tuned on `train`, $\hat{y}_t = y$ will hold on the vast majority (likely $>90\%$) of training examples.
- **Denoising effect on disagreements:** `S2` and `S1` diverge exclusively on the small minority of training rows where $\hat{y}_t \neq y$. Although Part A removed multi-row contradictory duplicates, single-occurrence crowd-annotated Bangla social-media comments still contain human labeling errors and genuinely borderline sentiment. Examples where a converged `banglabert` teacher contradicts the gold label are disproportionately enriched for mislabeled or boundary cases; replacing a hard one-hot target $e_y$ with a hedged $[0.5, 0.5]$ target across $\{y, \hat{y}_t\}$ dampens harmful gradient updates from noisy annotations. Because only a small fraction of training rows differ, the gain over `S1` should be positive but modest.
