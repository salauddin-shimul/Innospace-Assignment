# Dark Knowledge Distillation on Bangla Sentiment Analysis (`SentNoB`)

**Question:** Do soft labels from a fine-tuned `csebuetnlp/banglabert` teacher train a better `csebuetnlp/banglabert_small` student than gold labels on `SentNoB`, and why or why not?  
**Main Finding (Negative Result):** On leak-free `SentNoB`, **soft-label distillation (`S3`) did not beat gold-only (`S1`) or hard-target (`S2`) training**. Every difference among `S1`–`S4` (`0.0001`–`0.0056` Macro-F1) falls within 3-seed variation (`±0.0013`–`0.0078`), caused by validation picking $T^*=1$, teacher overconfidence on `train`, and `SentNoB` label noise. `banglabert_small` cuts parameters **`8.05×`** and speeds up CPU inference **`5.44×–6.55×`**, trading off a real `~0.024–0.030` Macro-F1 gap below the teacher.

## 1. Data Cleaning (Part A) & Main Results (Part C)

Naive `load_dataset("khondoker/SentNoB")` merges all three capitalized CSVs into one `train` split (`15,728` rows). Loading `Train.csv` (`12,575`), `Val.csv` (`1,567`), and `Test.csv` (`1,586`) explicitly and running `csebuetnlp/normalizer` + `.strip()` exposes **22.8% Train$\rightarrow$Test leakage** (`362/1,586` test rows, >50% hidden by trailing spaces/Unicode), `54` Val$\rightarrow$Test leaks, `358` Train$\rightarrow$Val leaks, `113` conflicting-label groups (`239` rows), and `1,192` exact duplicates in `Train`. Keeping official **`Test` untouched (`1,586`)** gives clean **`Train = 10,415`** and **`Val = 1,503`**.

All checkpoints were chosen strictly on `Val`; `Test` was evaluated once after locking all settings. The `S3` temperature sweep on `Val` (`seed=42`) dropped steadily with $T$: **$T=1$: `0.650883` ($T^*$)**, $T=2$: `0.646487`, $T=4$: `0.640763`, $T=8$: `0.635629`. Every test score below matches `predictions/*.csv` and `results.json` exactly.

| Model | Training Target ($T^*=1$ for `S3`/`S4`) | Val Macro-F1 | **Test Macro-F1** (`mean ± std`) | Params | CPU Latency (B=1 / B=32) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Teacher** | Gold CE (`banglabert`, 1 seed) | `0.6793` | **`0.671040`** | `110,619,651` | `82.09 ± 16.20` / `83.01` ms |
| **`S1`** | Gold CE only | `0.6547 ± 0.0073` | **`0.644006 ± 0.001297`** | `13,738,755` | `15.09 ± 2.77` / `12.67` ms |
| **`S2`** | `0.5` Gold CE + `0.5` Teacher hard class | `0.6578 ± 0.0059` | **`0.647151 ± 0.003945`** | `13,738,755` | `15.09 ± 2.77` / `12.67` ms |
| **`S4`** | `0.5` Gold CE + `0.5` $T^2$ KL (top prob only) | `0.6506 ± 0.0093` | **`0.647010 ± 0.007807`** | `13,738,755` | `15.09 ± 2.77` / `12.67` ms |
| **`S3`** | `0.5` Gold CE + `0.5` $T^2$ KL (full soft probs) | `0.6520 ± 0.0106` | **`0.641516 ± 0.006355`** | `13,738,755` | `15.09 ± 2.77` / `12.67` ms |

*(Per-seed Test Macro-F1 `[42, 43, 44]`: `S1=[0.6430, 0.6455, 0.6436]`, `S2=[0.6486, 0.6502, 0.6427]`, `S4=[0.6504, 0.6525, 0.6381]`, `S3=[0.6417, 0.6478, 0.6351]`.)*

## 2. Quantitative Explanation (Part D)

**D.1 KL Gradient, Why $T^2$ Is Needed, and `S3` at $T=8$ Without $T^2$.** Let $p_k = \text{softmax}(t/T)_k$ (teacher) and $q_k = \text{softmax}(s/T)_k$ (student). Since $p$ is fixed w.r.t. student logits $s$, differentiating $\mathcal{L}_{\text{KL}} = \sum_{k=1}^K p_k (\log p_k - \log q_k)$ w.r.t. one logit $s_i$ gives:
$$\frac{\partial \mathcal{L}_{\text{KL}}}{\partial s_i} = -\sum_{k=1}^K p_k \frac{\partial}{\partial s_i}\!\left(\frac{s_k}{T} - \log\sum_{j=1}^K e^{s_j/T}\right) = -\frac{p_i}{T} + \left(\sum_{k=1}^K p_k\right)\frac{q_i}{T} = \frac{1}{T}(q_i - p_i).$$
Two $1/T$ factors appear: one from $s_i/T$, and a second from $q_i - p_i$ (at high $T$, $e^{z/T} \approx 1 + z/T$, so $q_i - p_i \approx \frac{1}{KT}[(s_i-\bar{s})-(t_i-\bar{t})] = O(1/T)$). Thus the unscaled KL gradient shrinks as $O(1/T^2)$. Multiplying by $T^2$ cancels this drop so the KL gradient stays balanced with the $O(1)$ gold CE gradient across temperatures. **At $T=8$ without $T^2$**, the KL gradient shrinks by $1/8^2 = 1/64$ (`1.56%`) while gold CE keeps weight `0.5`, so `S3` practically ignores the teacher and **collapses into gold-only `S1`** (under scale-invariant AdamW, `0.5 * CE(gold, s)` trains almost identically to `S1`).

**D.2 Step-by-Step Breakdown (`S1` $\rightarrow$ `S2` $\rightarrow$ `S4` $\rightarrow$ `S3`).** Pre-registered prediction (`PREDICTIONS.md`): `S3 > S4 > S2 > S1`. Observed test means: **`S2 (0.6472) ≈ S4 (0.6470) > S1 (0.6440) > S3 (0.6415)`**:
- **`S1` $\rightarrow$ `S2` (`+0.003145`):** Adds Teacher's hard class 50/50 with gold. Teacher matches gold on **`92.97%`** (`9,683/10,415`) of `train`, where `S2` equals `S1` identically; on the **`732` (`7.03%`) disagreements**, 50/50 mixing softens noisy gold labels. This was the only step with a small positive bump (still within `S2`'s `±0.003945` std).
- **`S2` $\rightarrow$ `S4` (`-0.000141`):** Replaces hard `argmax(t)` with top probability `p_top` and equal `(1 - p_top)/2` on the other two classes. Since $T^*=1$, Teacher's `train` `p_top` averages `0.9067`—barely softer than hard labels—giving zero net test gain while doubling seed std (`0.0039` $\rightarrow$ `0.0078`).
- **`S4` $\rightarrow$ `S3` (`-0.005494`):** Restores the exact split between the two non-top classes (the only extra clue left for $K=3$). It **hurt** test Macro-F1 (`S3` ends `-0.002490` below `S1`): at $T^*=1$, the tiny leftover mass (`~0.093`) carries training-set memorization noise rather than useful sentiment geometry.

**D.3 Teacher Overconfidence (`Train` vs. `Val`) & Concrete Fix.** Even early-stopped at epoch 3, the teacher memorizes `train`: **Train Macro-F1 = `0.9206`** (Acc `0.9297`) vs. **Val Macro-F1 = `0.6793`** (Acc `0.7259`, `+0.2413` gap). Average top-class probability is higher on `train` than `val` at every $T$: **`0.9067` vs. `0.8600` (`+0.0466`)** at $T=1$ ($T^*$), `0.7350` vs. `0.6941` (`+0.0409`) at $T=2$, `0.5502` vs. `0.5275` (`+0.0228`) at $T=4$, and `0.4401` vs. `0.4291` (`+0.0110`) at $T=8$. Because the teacher labels the same `10,415` rows it trained on, ambiguous sentences lose helpful uncertainty at $T=1$, while at $T>1$ the $T^2$ weight magnifies memorized logit quirks—explaining why val F1 fell steadily from `0.6509` to `0.6356`. **Concrete fix:** **K-fold out-of-fold teacher logits** (e.g., 5 folds)—produce each training row's soft label from a teacher fold that *never saw that row* (plus optional held-out temperature calibration) so soft labels reflect true out-of-sample uncertainty.

**D.4 Student Gaps vs. Seed Variation & What We Cannot Conclude.** Every student gap (`+0.0031`, `-0.0001`, `-0.0055`, `-0.0025`; max spread `0.0056`) is **smaller than or comparable to** the 3-seed stds (`0.0013`–`0.0078`), `seed=44` dips across `S2`/`S3`/`S4`, and `S4` beats `S1` on seeds 42–43 before dropping on seed 44. Only the Teacher–Student gap (`+0.0239` to `+0.0295`, `3×–22×` student std) is clearly real. **What we cannot conclude from 3 seeds:** With only $n=3$ ($df=2$, 95% CIs `~±0.015–0.025`), we **cannot** claim `S2`/`S4` beats `S1`, that `S3` is truly worse than `S1`/`S4`, or rule out a small true effect (`~0.005` F1). We can only conclude there is **no reliable evidence** that in-sample soft-label distillation beats hard/gold labels on cleaned `SentNoB`.

## 3. Error Analysis: 10 Test Disagreements (`Teacher` vs. `S3`, Seed 42) (Part E)

Teacher and `S3` (`seed=42`) disagree on **`318 / 1,586` (`20.05%`)** test rows (`157` Teacher=gold, `94` `S3`=gold, `67` both wrong). Probabilities are `[Neu, Pos, Neg]`:

| # | `id` | Bangla Comment (*English Meaning*) | Gold | Teacher | `S3` | Who Is Right & Why |
| :-: | :-: | :--- | :---: | :---: | :---: | :--- |
| 1 | `21` | অমায়িক ব্যবহার এই রেস্টুরেন্টের স্টাফদের (*Gracious staff behavior*) | Pos | **Pos** `[.01,.98,.00]` | Neg `[.30,.25,.45]` | **Teacher right:** Knows formal praise word *অমায়িক*; `S3` misses rare vocab. |
| 2 | `43` | কৃতঙ্গতা স্বপ্ন ও পুলিশ জাহিদ ভাইয়ের প্রতি (*Gratitude to Swapno & Zahid*) | Pos | **Pos** `[.01,.98,.00]` | Neu `[.63,.26,.11]` | **Teacher right:** Handles typo *কৃতঙ্গতা* (*কৃতজ্ঞতা*); `S3` defaults to Neu. |
| 3 | `51` | আপনার পাশে যে একজন আসহায় মানুষ দাড়ানো আছে তাকে যদি একটা দিতেন তাহলে ভিডিও টা আরো ভাল লাগতো (*Giving one to the helpless person beside you would've made it better*) | Neg | **Neg** `[.06,.06,.89]` | Pos `[.04,.95,.01]` | **Teacher right:** Catches polite criticism; `S3` gets fooled by *ভাল লাগতো*. |
| 4 | `235` | এরা দুইজনই পেইড রিভিউয়ার এবং এরা খাবারের রিভিউ ঠিক করে একেবারে বলতেই পারে না (*Paid reviewers who can't review food at all*) | Neg | **Neg** `[.10,.15,.75]` | Neu `[.64,.19,.17]` | **Teacher right:** Understands Banglish critique + negation; `S3` guesses Neu. |
| 5 | `52` | আর আমার কথা হল আমি যদি টাকা নিয়ে যাই তাহলে কিভাবে ভাংগাবো নাকি পারবো না । প্লিজ জানাবেন (*How do I exchange cash? Please let me know*) | Neu | Pos `[.45,.53,.01]` | **Neu** `[.58,.37,.05]` | **`S3` right:** Plain question; Teacher over-predicts Pos on polite *প্লিজ জানাবেন*. |
| 6 | `226` | হিল্লোল ভাই খাচ্ছেন তারপর ও মোটা হচ্ছেন না । আর আমি তো আপনার খাওয়া দেখেই তিন কেজি বেড়ে গেলাম (*You eat without gaining weight; I gained 3kg watching*) | Pos | Neg `[.07,.24,.68]` | **Pos** `[.04,.93,.03]` | **`S3` right:** Friendly joke; Teacher gets confused by *মোটা হচ্ছেন না*. |
| 7 | `2` | সৌরভ গাঙ্গুলী ছাড়া দাদাগিরি কখনো জমে উঠত না (*Without Sourav, Dadagiri wouldn't be lively*) | Neu | **Pos** `[.26,.67,.07]` | Neu `[.69,.24,.07]` | **Gold wrong (Teacher right):** Clear praise wrongly labeled Neutral. |
| 8 | `40` | ভাই , এক জনের কত টাকা করে বাজেট লগতে পারে (*Bro, what budget per person?*) | Pos | Pos `[.20,.79,.01]` | **Neu** `[.63,.31,.05]` | **Gold wrong (`S3` right):** Plain budget question; Teacher copies *ভাই* bias. |
| 9 | `223` | এরা লটারির টাকা ভাগবাটোয়ারা করে হজম করে ফেলেছে । এরা প্রতারক । এদের ধরে জনসমক্ষে পিটানো হোক (*Fraudsters swallowed lottery money; beat them*) | Neu | Pos `[.30,.42,.29]` | **Neg** `[.09,.10,.80]` | **Gold wrong (`S3` right):** Clear anger (*প্রতারক*) wrongly labeled Neutral. |
| 10 | `30` | নাইস ভিডীও , ইলিশের দামটা কত (*Nice video, how much is the hilsa?*) | Neu | Pos `[.07,.91,.02]` | Neu `[.71,.16,.13]` | **Ambiguous/mixed:** Compliment (*নাইস ভিডীও*) + price question; both fair. |

**Takeaway:** Teacher's `+0.030` edge comes from handling formal/misspelled Bangla and indirect criticism better (`21, 43, 51, 235`), while `4/10` cases (`2, 40, 223, 30`) show `SentNoB`'s noisy `Neutral` boundary—explaining why `Neutral` F1 stalls near `~0.44` (`0.437` Teacher; `0.406–0.465` students) and caps distillation gains.
