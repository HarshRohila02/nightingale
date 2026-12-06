# CLAUDE.md — Nightingale

**Nightingale — Clinical Intelligence & Reasoning System.** A university major project: a
clinician-facing decision-support prototype that ranks the causes of **acute chest pain**, using an ML
ranker fused with a cardiac knowledge graph, independent red-flag rules, evidence retrieval (RAG) and a
guardrailed local LLM. Four people, 8–10 weeks. **Decision support only — never a diagnosis.**

## Where we are — read this first

`PROGRESS.md` is the single source of truth for the current phase and sub-phase, in-flight work,
pending user decisions and history. It is imported below so it loads in every session. **Do not infer
progress from the folder contents, and follow its update protocol (§4) on every task** — including
the write-ahead In-flight marker, so an interrupted session can always be recovered.

@PROGRESS.md

> If the contents of `PROGRESS.md` do not appear above, read it with the Read tool before doing
> anything else.

## Working agreements (set by the user)

- **Ask before any lengthy process** — large downloads, model pulls, long training runs, heavy installs.
- **Keep the owner's laptop light. Where each job runs is the owner's call** (`docs/11` §1, D-7):
  - Run locally without asking: tests, lint, formatting, and short scripts expected to finish in
    **under ~5 minutes**.
  - **Ask first, and ask where**, before **every model training or tuning run on project data**
    (however short or small the sample; a unit test fitting a toy model on synthetic rows is a
    test) and before **any job expected to take over ~5 minutes, CPU jobs included**. The options are the
    university GPU, Colab, Kaggle, Lightning AI / Studio Lab, or the laptop. Suggest the cloud, and
    give the expected runtime.
  - **The laptop GPU is for short tests only, and each test needs the owner's yes in chat (D-9).**
    Before any GPU use on the laptop (a CUDA check, a short model load, any Ollama model), say
    what the test does and how long it takes, then ask. Run it only after a yes. A yes covers that
    one test, never later ones. Keep tests to minutes; anything longer is a cloud job. Afterwards,
    unload the model or release the GPU, and report the result. The owner can also run tests by
    hand (`docs/11` §2–§3).
  - Install packages **per task, as needed** (D-4), and ask before each download. Code stays on the
    CPU unless `compute.device` in `configs/config.yaml` says otherwise.
- **Commit and push at every sub-phase boundary**, with `PROGRESS.md` updated in the same commit.
- **Do not delete or move files** without explicit approval.
- **Commit messages and pull-request descriptions carry no attribution line** (no co-author
  trailer, no "generated with" line), and the project's new records name people, not tools (the
  owner, 2026-11-07).
- If something contradicts what was previously reported to the user, say so plainly.

## Hard rules

- Never commit anything under `data/`.
- Never use DDXPlus `DIFFERENTIAL_DIAGNOSIS` as a model input — it is the label. In the parquet it
  is `label_differential`; select features with `INPUT_COLUMNS` from `src/ddxplus.py`.
- Never touch the test split before Phase 4 (`docs/05` §2).
  From the freeze (tag `v0.9-freeze`) it opens only through `src/eval/freeze.py`'s gate: build it with
  `build_ddxplus_chestpain.py --split test --open-test-split`, score it with
  `evaluate_ablations.py --split test` (which records the single opening in
  `data/interim/test_split_opened.json`). Never edit `configs/` or `src/` (outside `src/eval/`) after the tag.
  **It has been opened once, on 2026-11-09 (the owner's Kaggle run; results in `docs/08` EXP-012 `[TEST]`).
  Do not score it again: a second opening needs `--reopen-because` and is disclosed.**
- Never remove or weaken the disclaimer; never add treatment or drug recommendations.
  **One exception, the owner's, 2026-12-05:** the dashboard page (`app/streamlit_app.py`) no longer
  draws it. Every `DiagnosisResult`, the API, the console demo and the report's figures still carry it,
  and nothing else may drop it.
- `src/contracts.py` changes need all four team members — flag them rather than just making them.
- `docs/05-evaluation-protocol.md` is **frozen** — change it only through its amendment log.
  **Amendment 3 (v1.3, 2026-09-25)** scores every system at 100%, 50% and 25% evidence with the
  masks of §3.7 (digest `e99a7a8fbf792675`, recorded in EXP-019 before scoring): never draw
  evaluation masks any other way, and report every figure with its evidence level and model
  label (§8 rule 8). B1 is B1-XGB **and** B1-LR; a claim against B1 must hold against both.
  **Amendment 3a (v1.4, 2026-10-02, the errata)**: the reduced-evidence claims (H1-R, H2-R, the
  reduced Target) must also hold against the `+aug` B1 variants; MRR is compared by a paired
  bootstrap (`paired_bootstrap_difference`); `+aug` logistic regressions take seeds 42–46; no ML
  model is tuned beyond early stopping (T-6); a model with the "asked" channel needs both mask
  digests to reproduce.
  **Amendment 3b (v1.5, 2026-11-07, E-2 answered)**: H1-R, H2-R, H6 and the reduced-evidence Target
  and Stretch are judged at **25% evidence only**; their 50% comparisons are run and reported
  beside them, labelled descriptive and not counted. H3 and H4 are point estimates with their
  intervals (no test); the 100% Stretch includes the Target's ECE and unsupported-claim criteria;
  a pass needs the claimed system to be the better one. The runner's default is
  `--reduced-claims 25-only`.
- Golden clinical cases (`tests/fixtures/golden_cases.yaml`) must stay green. If one fails, fix the
  component, not the expectation.

## Gotchas already learned the hard way

- **DDXPlus English is machine-translated from French** and unreliable: `déchirante` (*tearing*, the
  aortic-dissection descriptor) becomes "heartbreaking". Use evidence **codes**, not English labels.
- DDXPlus evidences are **questions**; BODHI-S symptoms are **noun phrases**. Naive string matching
  between them reports a false 0%.
- BODHI-S `triples.jsonl` and `nl_facts.jsonl` are **line-aligned** (13,204 rows) — zip by index to
  decode its UUIDs. BODHI-S identifies conditions by SNOMED, DDXPlus by ICD-10.
- The KG backbone is DDXPlus `release_conditions.json`, not BODHI-S (R-01). That creates
  **circularity risk R-12**, which must be disclosed wherever results claim value for the KG.
  Every KG edge carries a `source` (`ddxplus` / `bodhi_s` / `hand_authored`); keep it that way.
- **KG concept ids come in two vocabularies, linked by the crosswalk** (`src/medical_kg/crosswalk.py`,
  `docs/02` §5.2). DDXPlus questions are `DDX:E_nn`; the red-flag rules and golden cases use
  hand-authored `SYM:*` / `RF:*` ids. Pass a hand-authored case through `expand_case()` before the
  real graph scores it, and get a DDXPlus patient's concepts with `concepts_from_evidences()`. Every
  new `SYM:*` / `RF:*` id needs a crosswalk entry, and a test enforces it;
  `canonical_concept_id()` decides which graph node it lives on.
- **The red-flag rules over-fired on DDXPlus** (EXP-014, R-15); 2d fixed the worst of it
  (EXP-008). Every rule follows a published pattern (ADD-RS, Wells, Braunwald), back radiation no
  longer fires the dissection rule (50% → 8% of patients), and every must-not-miss condition has a
  rule. **Measure alarm fatigue as the share of patients *without* a must-not-miss condition who
  get a flag (25%)**, never as the share of all patients: half of DDXPlus's patients have one. In
  DDXPlus "tearing" pain belongs to pneumothorax and Boerhaave too. Red-flag sensitivity is 0.823,
  under the 0.95 target, because DDXPlus often omits the defining finding; do not loosen a rule to
  chase it. **At reduced evidence the rules collapse** (0.327 at 50%, 0.135 at 25%, EXP-019): most
  rules need two or three findings together, and a 25% history keeps about 28% of them. `scripts/check_red_flags.py` re-measures. The pipeline sorts flagged candidates first, so a golden case with a flag cannot detect a ranking regression:
  test the ranking with red flags off too (`tests/test_ranker.py`). Under the old overlap score
  GC-001's MI ranked fifth by graph score; under 2a's every golden case ranks first (EXP-005).
- **The KG knows questions, not answers** (`docs/02` §5.1). DDXPlus's edges are question-level;
  the hand-authored edges, and BODHI-S's, are answer-level and weighted by likelihood bands (A-6).
  **The graph score is a naive-Bayes log-likelihood over the graph closed under the crosswalk**
  (`src/medical_kg/scoring.py`, 2a, EXP-005): answers imply their questions, and a condition that
  asks a question without the graph stating its answer gets that answer at the mean of those that
  do. Without the closure, every chest-pain patient's `SYM:chest_pain` would go to aortic
  dissection, the one condition naming it. The price: an answer only one condition states
  (tearing, for dissection) cannot discriminate. Scores are log-likelihoods, at most 0.
- **Not mentioned is not denied, in the graph too** (EXP-005). A finding the case does not mention
  counts for nothing; a denied one counts against the conditions expecting it. Stable angina's
  evidence sits inside unstable angina's, so rest pain now puts unstable first and denied rest pain
  puts stable first, but with neither they **tie**, and the tie rule puts unstable first: the graph
  alone ranks stable angina first for 0.000 of its validate patients. The ML ranker separates them.
- **On DDXPlus patients the graph alone scores 92% top-1, and that is circularity** (EXP-005,
  R-12): DDXPlus generated them from the definitions the graph is built from. Never report a KG
  number on DDXPlus data without saying so. Its Precision@3 (0.756) nearly matches B1's, with no
  training. The old overlap score scored 88% and punished the conditions BODHI-S enriches (MI 0.60,
  EXP-016); 2a fixed that (MI 1.000). The golden cases are the evidence that counts.
- **The fusion is a logarithmic opinion pool** (2c, `src/fusion/pool.py`, `docs/02` §6), not the
  first design's min-max sum, which capped a condition the ML ranker cannot score at the graph's
  weight, so it could never rank first (EXP-005). A condition outside the model (aortic dissection)
  takes the graph's posterior at every weight; the model's probabilities are floored at 0.01, so an
  overconfident model cannot veto the graph; a degraded model, or one whose scores are not finite,
  non-negative probabilities, leaves the graph's order exactly. GC-003's dissection is now first
  with red flags off. `fused_score` is a log-probability, not calibrated. The one tuned quantity,
  the graph's weight α, came from EXP-006's pre-registered sweep (run 2026-11-07 on Kaggle: α = 0.05 for the
  configured B1-DL′+aug, and the fusion adds nothing measurable over the transformer alone) and lives in `configs/config.yaml`'s
  `ranking:` block, which the scripts and the golden tests read, and which the freeze fixes: never retune it by hand.
- **BODHI-S is CC-BY-NC: never commit its text.** `src/medical_kg/bodhi_s.py` keys facts by
  BODHI-S's ids, with paraphrased notes, and the KG card prints counts only.
- The system is **closed-world** (R-13): it only knows 13 conditions, so e.g. pneumonia gets forced
  into one of them. Say so wherever results are reported.
- DDXPlus demographics are synthetic: every condition is ~50% female, and MI has a median age of 45.
  **Near-equal by-sex results are an artifact, not evidence of fairness** (EXP-002).
- Patient evidence tokens come in four forms: binary, categorical value, **numeric ordinal**
  (`E_56_@_4`, 12.6% of tokens; encode as ordered, not one-hot) and the `V_11` "NA" sentinel.
  `EvidenceEncoder` (`src/ml/features.py`, `docs/03` §2.2) encodes all four into 607 columns
  fixed by the release files, not by patients. A trained model must record its `fingerprint`
  and refuse rows encoded with another.
- **XGBoost reads a sparse matrix's absent entries as missing, but a dense array's zeros as
  values**, and the same trees then answer differently. `XGBoostBaseline` (`src/ml/baselines.py`)
  turns every input into CSR; never call its booster directly. Models are saved as JSON (XGBoost:
  `.ubj`), never pickles, and trained models live in `models/`, which is gitignored.
- **A listed DDXPlus token can mean "no".** `E_204_@_V_10` means "did not travel" and is listed for
  89.6% of patients; `E_57_@_V_123` means "radiates nowhere". To find what a patient actually has,
  use `positive_codes()` in `src/ddxplus.py`, never "the code appears in EVIDENCES" (EXP-013).
- **The ground-truth differentials are open-world** (EXP-013): 33% of their probability mass is on
  conditions we can't output. **D-8, decided 2026-09-19** (`docs/05` amendment 1): the headline
  Precision@3 and Recall@5 count only the in-scope part of D (Recall@5 can reach 0.753), and
  Recall@5 with the full D (ceiling 0.434) is always reported beside it.
- **Score every system with `src/eval/metrics.py`**, which implements `docs/05` §3.1–§3.3 and
  §6 as amended, with a 95% bootstrap interval for every ratio metric (1,000 resamples,
  seed 42). Never report a figure without its interval. Red-flag precision uses A-7's mapping
  (`APPROPRIATE` in `src/reasoning/red_flags.py`, settled 2026-09-25 by a three-judge panel's majority); report the
  strict version beside it.
- **Red-flag sensitivity counts a must-not-miss condition's own patients** that its flag reaches
  (`docs/05` amendment 2). Report the rule's rate on everyone else beside it (R-15).
- **B1 is near-perfect on DDXPlus, and that is the data, not skill or leakage** (EXP-004). XGBoost
  ranks 99.85% of validate patients' true condition first and all of them in the top 3, with
  must-not-miss recall@3 1.000, because DDXPlus draws each patient's evidence only from their
  condition's list (for 91.7% of patients no other condition fits). So on full-evidence DDXPlus the
  fusion cannot beat B1 on top-3 or must-not-miss recall (H1, H2): **R-16; D-10 decided 2026-09-25
  by amendment 3** (the reduced-evidence levels, where B1 no longer saturates).
  Precision@3 and Recall@5 still separate systems. B1's only errors put unstable angina (or MI)
  below stable angina, the graph's blind spot too.
- **B1's two models agree on full evidence and disagree completely without it** (EXP-017,
  R-18). Top-1 at 100% / 50% / 25% of the history: XGBoost 0.9985 / 0.597 / 0.267, logistic
  regression 0.9983 / 0.976 / 0.856. Given no evidence at all, XGBoost answers **atrial fibrillation
  with probability 1.000**: the encoder gives a default "no" answer no column, so a short row and an
  unfinished interview are the same thing, and AF is the condition whose DDXPlus patients answer
  fewest questions. At 25% evidence XGBoost's must-not-miss recall@3 is 0.935, below the 0.95
  target. **So the pipeline's real ranker is logistic regression, and every hand-authored case is
  short.** Never quote an XGBoost number on partial or hand-written input. **The encoder now has the "asked" channel** (`asked_channel=True`, 691
  columns, fingerprint `ddd14019c66eff10`; off, it is still `3a0d5a5e01d7f427`), stored as
  `E_nn=unasked`. At full evidence every question counts as asked, so the channel only teaches a
  model trained on masked copies (`+aug`, `src/ml/evidence_masks.py`); never derive "asked" from
  DDXPlus's listed default answers, which leak the label. **EXP-018 (2026-09-25):** B1 retrained with masked
  copies, with and without the channel (`models/nightingale_b1_asked/`), no longer answers AF to
  short input, and the masked copies do that alone; the channel's own value needs masked validate
  (amendment 3). **EXP-019 (the approved masks):** at 25% the original B1 misses the safety targets
  (must-not-miss recall@3 0.877 XGB, 0.925 LR) and every `+aug` model meets them (≥ 0.996); the
  channel adds a small significant gain. **The configured ranker became B1-LR′+aug here, and B1-DL′+aug on 2026-10-13 (below)**
  (`models/nightingale_b1_asked/b1_asked_aug`). The retrained models are calibrated against DDXPlus
  on masked validate (ECE ≤ 0.011) but **near-certain on hand-written cases where a history cannot
  decide** (GC-001: unstable angina 0.98–1.00): never show a raw score as a probability.
- **The deep ranker B1-DL is a small transformer** (`src/ml/deep.py`; D-12, EXP-021). It
  trains with PyTorch on a cloud GPU only (`scripts/train_deep.py`; `notebooks/kaggle_b1_dl.ipynb`, the
  owner's choice, or `colab_b1_dl.ipynb`; `docs/11` §4.4). The laptop, the pipeline and CI run it as a **NumPy forward pass**: no torch in
  `.venv`. Its weights are plain JSON (base64 float32 with a SHA-256 each), never a pickle.
  **It replaced B1-LR′+aug as the configured ranker on 2026-10-13, having passed D-13's safety
  floor** (`src/eval/safety_floor.py`, fixed before training; `scripts/apply_safety_floor.py`): at
  25% non-inferior to B1-LR′+aug, its MRR higher (+0.0018 [+0.0009, +0.0026]), every golden case
  passing. B1-LR′+aug is the backup (two keys in `ml:`). The torch tests skip without torch. To run them, use `.venv-gpu` with
  **`CUDA_VISIBLE_DEVICES=-1`**: Git Bash on Windows drops an empty value, which leaves the GPU
  visible. Import torch **before SciPy**, or its DLLs fail to load (WinError 1114). **NumPy's matmul on
  transposed, non-contiguous 3-D/4-D views falls back to a slow non-BLAS loop** (100× slower): keep
  products 2-D or contiguous (`_linear`, `_attention`).
- **Calibration is fitted per system, on validation** (`src/fusion/calibration.py`,
  `scripts/calibrate.py`, EXP-007): a calibrator fits one exact score, so A0's waits for D-13's
  component and EXP-006's α, and the pipeline refuses one fitted for another system
  (`calibration` in `degraded_components`). Aortic dissection, which no DDXPlus patient has,
  keeps its raw probability (a one-vs-rest fit would zero it), and calibration never reorders.
  **A calibrator fitted on full histories over-sharpens short ones** (Platt took B1-LR′+aug's ECE
  at 25% from 0.011 to 0.098), and **isotonic regression gives some true conditions ~0 at 25%**
  (up to 8.7% of patients): judge a method at every level, never at 100% alone. The logistic
  regressions are already calibrated on DDXPlus and stay raw; none of this fixes the
  hand-written cases' near-certainty.
- **A hand-authored case reaches the model through `src/ml/case_tokens.py`**, never through
  `expand_case` (which stops at the question and never gives an answer). It chooses a
  representative answer per concept from two hand-curated tables, admits `Match.NARROWER` by
  default (decision **A-8**, kept by the team 2026-10-02, without which sudden onset and exertional
  pain vanish; its 17 answers were reviewed and approved as is on 2026-10-12), and keeps
  every dropped finding with a reason. A denial is never a token: it marks its question asked
  (`CaseTokens.asked`) only when it answers a whole yes/no question, and only a model with the
  "asked" channel can see that. It has **no ground
  truth** (R-17): the tests round-trip each concept back through `concepts_from_evidences`.
  **In DDXPlus only acute pulmonary edema radiates to the jaw** (`E_57_@_V_121`, and the chin):
  its MI and angina patients radiate *under* the jaw (`V_163`), to the biceps and the shoulders.
  `SYM:radiation_jaw_arm` mapped to `V_121` until A-10 (2026-10-13) moved it to `V_163`; before,
  the transformer alone answered pulmonary edema on GC-001. Check a representative answer
  against which conditions give it in DDXPlus. **`ModelRanker.reasons(case)`** (leave-one-finding-out
  occlusion, `src/ml/reasons.py`) names the finding a model's answer rests on: run it on any
  surprising ranking before suspecting the model.
- **Evidence (3a, `src/rag/`) is about diagnosis only, and is never used to rank.** A sentence
  with treatment language is never stored, embedded or shown (`src/rag/screening.py`); a bundle
  is re-screened at load only when its recorded `SCREEN_DIGEST` differs from the current rules,
  so tightening the rules changes the digest and costs a re-screen (~25 s at 20k passages). The
  laptop runs no embedding model: the query vector is a mix of vectors precomputed on Kaggle.
  Never commit the corpus or the embeddings (`data/raw/retrieval_corpus/`).
- **"What to ask next" (3d) ranks by the graph alone** (`src/reasoning/next_questions.py`): the
  graph's likelihoods do not know the patient's sex, so `NEVER_ASKED_OF` keeps pregnancy from a
  man; every condition counts the same (the red flags and the tests table carry the danger).
- The Windows console is **cp1252** — printing ⚠ or ✓ crashes unless stdout is reconfigured
  (see `scripts/demo.py`).
- The team standard is **Python 3.11** (`.venv` and CI). The machine's default `python` is still
  **3.14**, so plain `python` silently bypasses the venv — always use `./.venv/Scripts/python.exe`.
- Tool versions live in **`requirements-dev.txt`**, the single source shared with CI. Bump black or
  ruff there, never in one place only.
- The laptop GPU is an **RTX 5060 (Blackwell, `sm_120`)**. GPU tests run from a separate
  **`.venv-gpu`** (torch ≥ 2.7 built for CUDA 12.8), set up on 2026-09-18 with torch 2.11.0+cu128
  and verified with `scripts/check_gpu.py --device cuda` (`docs/11` §2). The
  main `.venv` stays CPU-only, so everyday work cannot touch the GPU. A cloud or university GPU
  needs the CUDA build that matches its own driver.
- **Ollama puts a model on the GPU automatically**, so running any local model is laptop-GPU use
  and needs the owner's yes first (D-9, `docs/11` §3). Forcing the CPU (`num_gpu: 0`) just turns it
  into a heavy CPU job, which also needs asking. `ollama stop <model>` frees the GPU at once.
- **Neo4j runs on AuraDB Free** (D-6). Its credentials live only in `.env`: never open, print or
  commit `.env`. The graph sits under the label `CardiacKG`, and `scripts/load_neo4j.py` writes it
  when the local build changes. **Aura's home database is named after the instance id, not
  `neo4j`**: never hard-code a database name. The Neo4j store reads the graph once at start-up
  and scores it in memory, so it answers exactly as NetworkX does; when Aura is paused or
  offline, `open_graph_store()` falls back to NetworkX and reports `graph_backend`. **The instance's
  host can stop resolving altogether (seen 2026-09-24, most likely because it was paused), and
  the driver then raises a bare `ValueError`**, not `ServiceUnavailable`; `connect()` translates it. Scripts open Aura read-only (`sync=False`);
  only `scripts/load_neo4j.py` writes it. **Aura's certificate (SSL.com, since 2026-10-22) may not be trusted by this laptop's Windows store**: Python then says "self-signed certificate in certificate chain" and the driver only "Unable to retrieve routing information". Set `$env:SSL_CERT_FILE` to `certifi`'s bundle in that terminal (`docs/11` §5); never disable verification. A free instance is deleted 30 days after it pauses. The live
  tests (marker `neo4j`) run in CI against a throwaway container, and locally only with
  `NEO4J_TEST_DOTENV=1`; they use the `NightingaleTest` namespace and delete it afterwards.

## Commands (Windows venv)

```bash
./.venv/Scripts/python.exe -m pytest                        # tests, incl. golden clinical cases
./.venv/Scripts/python.exe -m black app src tests scripts       # format
./.venv/Scripts/python.exe -m ruff check app src tests scripts  # lint
./.venv/Scripts/python.exe scripts/demo.py --case GC-003    # walking skeleton, real graph + model (--graph stub without data/)
./.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py  # 2e: the dashboard, 127.0.0.1:8501, re-ranks live
./.venv/Scripts/python.exe scripts/serve_api.py               # 1e: the API, 127.0.0.1:8000/docs
./.venv/Scripts/python.exe scripts/measure_latency.py         # EXP-022: model cost and pipeline latency (~15 s)
./.venv/Scripts/python.exe scripts/evaluate_ablations.py --digest-only   # EXP-012's runner: the masks and their digests; a scoring run is long (20-40 min), so ask where first (D-7)
./.venv/Scripts/python.exe scripts/measure_retrieval.py       # 3a: retrieval cost (synthetic bundle, or --bundle data/raw/retrieval_corpus)
./.venv/Scripts/python.exe scripts/error_analysis.py          # 3e, EXP-023: errors and calibration by condition (~4 min; --figures-only redraws docs/figures/)
./.venv/Scripts/python.exe scripts/build_ddxplus_chestpain.py   # 1a: validate.csv -> parquet
./.venv/Scripts/python.exe scripts/build_cardiac_kg.py          # 1b: build the KG, print its card
./.venv/Scripts/python.exe scripts/check_crosswalk.py           # 1b: crosswalk, red flags, golden cases on real data
./.venv/Scripts/python.exe scripts/load_neo4j.py                # 1b: write the KG to AuraDB if it changed; check it
# scripts/train_baselines.py trains B0/B1: a training run, so only where the owner says (D-7);
# B0/B1 run on Colab via notebooks/colab_b0_b1.ipynb (docs/11 §4.1)
```

## Where things are

`docs/README.md` document index · `docs/02` architecture and contracts · `docs/03` §2.1 the
chest-pain parquet, §2.2 the model features (`src/ml/features.py`) · `src/eval/metrics.py` the
`docs/05` metrics · `docs/05` evaluation protocol (frozen) · `docs/07` risk register · `docs/08`
experiment log · `docs/09` learning guide · `docs/10` R-01 spike report · `src/ddxplus.py` DDXPlus
decoding · `src/medical_kg/` the KG from its three sources (DDXPlus, `hand_authored.py`,
`bodhi_s.py`, merged by `cardiac_kg.py`), its NetworkX and Neo4j stores and the crosswalk (cards: `docs/02`
§5.1–§5.2) · `docs/11`
compute runbook: where jobs run, the owner's GPU steps, cloud jobs, AuraDB
