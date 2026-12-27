# Pre-Registered Predictions: Student Models (`S1`–`S4`) on `SentNoB`

This file records our predicted ranking of the four `csebuetnlp/banglabert_small` student models **before writing or running any student training code**.

---

## 1. Quick Overview of the Four Students

All four students share the exact same architecture (`banglabert_small`), cleaned training split (`10,415` rows), and cleaned validation split (`1,503` rows). They differ only in the training target they learn from (`0 = Neutral`, `1 = Positive`, `2 = Negative`):

- **`S1` (Gold labels only):** Standard cross-entropy on the human gold label.
- **`S2` (Gold + Teacher hard prediction):** Half cross-entropy on the gold label + half cross-entropy on the teacher's top predicted class (`argmax(t)`).
- **`S4` (Gold + Teacher top confidence only):** Uses the distillation loss at temperature `T`, keeping the teacher's top-1 probability `p_top` unchanged, but replacing the two remaining class probabilities with their equal average `(1 - p_top) / 2`.
- **`S3` (Full distillation):** Uses the full softened teacher distribution `softmax(t / T)`, keeping both the teacher's top confidence and the exact split between the two remaining classes.

---

## 2. Predicted Test Macro-F1 Ranking

**`S3 > S4 > S2 > S1`**

**Expected gap sizes:**
- We expect **soft-label students (`S3`, `S4`) to beat hard-label students (`S2`, `S1`)**, with **`S2 -> S4` giving the biggest improvement**.
- We expect **`S3 > S4`** and **`S2 > S1`**, but both gaps will likely be **small** and could be close to the random variation across 3 seeds (`± std`).

---

## 3. Why We Expect This Order

### Why `S3 > S4` (Keeping the runner-up class clue in a 3-class sentiment task)
- **Only one difference between `S3` and `S4`:** Because `SentNoB` has only 3 classes and probabilities add up to 1, once `p_top` is fixed, the only thing left is how the remaining probability `1 - p_top` is divided between the 2nd and 3rd classes. `S3` keeps that split; `S4` erases it by averaging them equally.
- **Sentiment has a natural order:** `Negative`, `Neutral`, and `Positive` sit on a scale. If a Bangla comment is mildly `Positive`, `Neutral` is usually a much more sensible second choice than `Negative`. By keeping higher probability on the realistic runner-up class, `S3` gives the student useful boundary information ("dark knowledge") that `S4` throws away.
- **Why the gain may be small:** Our teacher (`banglabert`) is trained on the same `10,415` training rows. Large models usually become overconfident on their own training data (`p_top` very close to 1). Even after temperature scaling (`T > 1`), if `1 - p_top` is small on most training sentences, `S3` and `S4` will have very similar target vectors.

### Why `S4 > S2` (Per-sentence confidence beats all-or-nothing hard targets)
- **`S2` forces 100% certainty on most rows:** Whenever the teacher agrees with the gold label, `S2` gives a strict `[1, 0, 0]` target—treating clear praise and messy, sarcastic, or slang-heavy social-media comments as equally certain.
- **`S4` acts like smart, per-sentence label smoothing:** At `T > 1`, `S4` passes along *how sure* the teacher is on each example. Easy sentences stay sharp (`p_top` near 1), while vague or noisy comments get softer targets (`p_top` lower, spreading mass to the other classes). This stops the smaller `banglabert_small` model from overfitting noisy comments and should produce the clearest boost in Macro-F1.

### Why `S2 > S1` (Softening likely label errors when Teacher and Gold disagree)
- **Identical on >90% of training rows:** Whenever the teacher's top class matches the gold label, `0.5 * CE(gold, s) + 0.5 * CE(teacher_argmax, s)` is the exact same loss as `CE(gold, s)` (`S1`). Since the teacher was trained on `train`, it will agree with the gold label on the vast majority of rows.
- **Helps on the noisy disagreement rows:** `S2` and `S1` only differ when the teacher disagrees with the human label. On social-media sentiment data, those disagreements are often genuinely borderline sentences or human annotation mistakes. Splitting the target 50/50 between the gold label and the teacher's prediction reduces the damage from memorizing noisy labels. Because only a small fraction of training rows are disagreements, the improvement over `S1` should be modest.
