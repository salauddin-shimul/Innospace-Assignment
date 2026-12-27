# AI Usage Disclosure

## 1. Overview & Ownership

I directed the full research workflow, experimental design, and every submission decision for this project. I used an AI coding assistant as a productivity aid for scaffolding boilerplate code, troubleshooting environment quirks, and editing documentation—never as an unsupervised autopilot. Every piece of code, metric, analysis, and Git commit was manually reviewed, executed on Google Colab, verified against saved files, and committed step-by-step by me.

## 2. Tools Used

- **Google Antigravity (Gemini, high reasoning)** inside VS Code for interactive code scaffolding, debugging support, and text editing.
- No paid external APIs were used anywhere in the data pipeline, training, or evaluation code.

## 3. Stage-by-Stage Breakdown

### Part A — Dataset Inspection & Leak-Free Cleaning
- **My direction & verification:** Defined and enforced the strict data-hygiene constraints (leaving official `Test.csv` 100% untouched, keeping all cleaning strictly in-memory, and blocking dataset files in `.gitignore`), executed the 3-stage normalization audit on Colab, and verified every row count and zero-leakage assertion (`15,728` naive collapse $\rightarrow$ clean `Train = 10,415`, `Val = 1,503`, `Test = 1,586`).
- **AI support:** Helped scaffold the forensic audit script and the `emoji >= 2.0` compatibility shim required to run `csebuetnlp/normalizer` cleanly on modern Colab runtimes.

### Part B — Pre-Registered Predictions (`PREDICTIONS.md`)
- **My direction & verification:** Strictly enforced the pre-registration timeline by reviewing, committing, and pushing `PREDICTIONS.md` (`81444c3`, `1fd17c8`) before any student training code existed in the repository. Directed rewriting the document into plain, clear prose that accurately reflects my reasoning.
- **AI support:** Assisted with grammar, structuring and editing the markdown write-up.

### Part C — Distillation Experiments & CPU Benchmarking
- **My direction & verification:** Oversaw the entire experimental protocol (validation-only temperature sweep, 3-seed student runs, single locked evaluation on `Test`, explicit CPU latency benchmarking), ran all training on Colab T4 GPU, monitored live execution, caught runtime/environment issues (Colab CPU vs. T4 GPU kernel selection, `DataLoader` worker hang, adding `tqdm` progress bars), exported all 13 `predictions/*.csv` files and `results.json`, and verified exact Macro-F1 matches directly from disk.
- **AI support:** Helped write PyTorch training-loop boilerplate, unit tests verifying `F.kl_div` argument order and `S4` target construction, and the Colab zip export helper.

### Parts D & E — Quantitative Report (`REPORT.md`) & Error Analysis
- **My direction & verification:** Committed to reporting an honest negative result rather than tuning on the test set, verified every reported score against `results.json` and `predictions/*.csv`, checked the Bangla translations and sentiment verdicts for the 10 test disagreement examples in Part E, and directed simplifying and tightening `REPORT.md` so it stays clear, concise, and within the 2-page limit.
- **AI support:** Assisted with formatting LaTeX derivations and markdown tables, drafting prose under my direction, and writing automated consistency checks between `results.json`, `predictions/*.csv`, and `REPORT.md`.

## 4. Accountability

I have personally reviewed, executed, and verified all code, mathematical derivations (KL gradient and $T^2$ scaling), experimental logs, saved prediction files, and Bangla error analyses in this repository, and I take full responsibility for every result and claim presented.
