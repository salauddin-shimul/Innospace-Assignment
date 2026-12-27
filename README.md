# Knowledge Distillation on Bangla Sentiment Analysis (`SentNoB`)

An empirical study testing whether soft labels ("dark knowledge") from a fine-tuned `csebuetnlp/banglabert` teacher improve a `csebuetnlp/banglabert_small` student over hard gold supervision on the 3-class Bangla sentiment dataset `khondoker/SentNoB` (`0 = Neutral`, `1 = Positive`, `2 = Negative`).

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `dark_knowledge_sentnob.ipynb` | Self-contained, runnable notebook covering dataset inspection & leak-free in-memory cleaning (Part A), teacher fine-tuning, temperature sweep, 3-seed `S1`–`S4` distillation runs, CPU latency benchmarking (Part C), and 10-sentence error analysis (Part E). |
| `PREDICTIONS.md` | Pre-registered ranking (`S3 > S4 > S2 > S1`) and theoretical reasoning committed prior to writing or running any student training code (Part B). |
| `REPORT.md` | Concise 2-page quantitative analysis covering KL gradient derivation, stepwise decomposition, teacher overconfidence & proposed fix, seed variance limits (Part D), and 10-sentence error analysis (Part E). |
| `results.json` | Full structured record of cleaning counts, teacher calibration, validation sweep, 3-seed test Macro-F1 scores, parameter counts, and CPU latency metrics. |
| `predictions/` | Locked official test-set class probabilities (`row_id,prob_0,prob_1,prob_2`, `1,586` rows each) for all 13 final runs (`teacher.csv` + `s1`–`s4` across seeds `42, 43, 44`). |
| `AI_USAGE.md` | Transparent disclosure of how AI tools were used throughout the project. |

> **Data Policy:** No raw or cleaned copies of `SentNoB` are stored in this repository. All dataset loading (`khondoker/SentNoB`), Bangla text normalization (`csebuetnlp/normalizer`), and leak removal happen strictly in memory inside `dark_knowledge_sentnob.ipynb`.

---

## Key Findings Summary

After fixing naive Hugging Face split collapse (`15,728` merged rows) and removing `22.8%` Train$\rightarrow$Test leakage (`362/1,586` test rows), `54` Val$\rightarrow$Test leaks, `358` Train$\rightarrow$Val leaks, `239` conflicting-label rows, and `1,192` exact duplicates from `Train` (leaving the official `Test` split of `1,586` rows completely untouched), we obtained clean splits of `Train = 10,415`, `Val = 1,503`, and `Test = 1,586`.

Validation temperature sweep on `S3` (`seed=42`) selected **$T^* = 1$** (`T=1: 0.6509 > T=2: 0.6465 > T=4: 0.6408 > T=8: 0.6356`). Every test Macro-F1 below is verified directly from `predictions/*.csv`:

| Model | Test Macro-F1 (`mean ± std`, 3 seeds) | Parameters | CPU Latency (B=1 / B=32) |
| :--- | :---: | :---: | :---: |
| **Teacher** (`banglabert`) | `0.671040` (1 seed) | `110,619,651` | `82.09 ± 16.20` / `83.01` ms |
| **`S1`** (Gold CE only) | `0.644006 ± 0.001297` | `13,738,755` | `15.09 ± 2.77` / `12.67` ms |
| **`S2`** (Gold + Teacher hard class) | `0.647151 ± 0.003945` | `13,738,755` | `15.09 ± 2.77` / `12.67` ms |
| **`S4`** (Gold + Teacher top prob only, $T^*=1$) | `0.647010 ± 0.007807` | `13,738,755` | `15.09 ± 2.77` / `12.67` ms |
| **`S3`** (Full distillation, $T^*=1$) | `0.641516 ± 0.006355` | `13,738,755` | `15.09 ± 2.77` / `12.67` ms |

**Takeaway:** Standard in-sample soft-label distillation (`S3`) did not outperform gold-only (`S1`) or hard-target (`S2`) supervision on cleaned `SentNoB`, and all pairwise gaps among `S1`–`S4` fall within 3-seed variance. See `REPORT.md` for full analysis.

---

## Reproducing the Experiments

1. Open `dark_knowledge_sentnob.ipynb` in **Google Colab** (or **Kaggle**) with a **T4 GPU** runtime.
2. Run all cells top-to-bottom. Required packages (`datasets`, `transformers`, `scikit-learn`, `csebuetnlp/normalizer`, etc.) are installed automatically in the setup cells.
3. End-to-end runtime on a free Colab T4 GPU is approximately **20–25 minutes** (1 teacher run + 4 temperature-sweep runs + 11 remaining student runs + locked test evaluation + CPU latency benchmark).
