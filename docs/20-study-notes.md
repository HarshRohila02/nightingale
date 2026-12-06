# Nightingale: study notes

**Clinical Intelligence & Reasoning System — a decision-support prototype for acute chest pain**

Notes for the team to study from, and to explain the project to judges. One flow, start to finish: the problem, the dashboard step by step, how each part works inside, how it was evaluated, what it found, and the questions you will be asked.

*Written 2026-12-05 from the repository's own records (`docs/18` the full report, `docs/15` the demo guide, `docs/08` the experiment log, `docs/05` the frozen evaluation protocol, `PROGRESS.md`) and from the running dashboard, whose screenshots are in this document. Every number comes from those records. Figures marked `[TEST]` are from the test split, which was opened once; all others are from the validation split. All patients are synthetic.*

> **⚠️ Say this first, always.** Nightingale is **decision support, not a diagnosis**. It is a research prototype built on **synthetic** patients. It knows **14 causes** of acute chest pain and nothing else. It has had **no clinical validation** and must not be used for real patient care.

---

## Every topic used in this project (the one-page map)

Each row is an area of engineering or science that the project used. The last column says which section of these notes explains it.

| Area | Topics and techniques used | Where |
|---|---|---|
| **Software architecture** | Layered pipeline; interfaces with swappable implementations ("ports and adapters"); stubs first, real parts later (the *walking skeleton*); typed data contracts (Pydantic); configuration in YAML; **graceful degradation** (fail-safe design: a broken part is named, never fatal); REST API; reactive web UI; caching | §3.3, §3.17 |
| **Software engineering practice** | Git and GitHub (branches, pull requests, tags, worktrees); **continuous integration** (GitHub Actions); unit, integration and **golden (regression) tests** with pytest; linting and formatting (ruff, black); pinned, reproducible environments; logging; latency measurement (p50, p95, p99); documentation and decision log as part of the code base; a status file with a write-ahead protocol | §3.18 |
| **Data engineering** | Synthetic data (DDXPlus, Synthea); coded evidence tokens; ETL to Parquet; train / validation / test splits; class balance and exploratory analysis; sparse matrices; encodings (binary, one-hot, ordinal, missing); data licences (CC-BY, CC-BY-NC, Apache-2.0); provenance; secrets kept out of git | §3.2, §3.6 |
| **Machine learning** | Supervised multi-class classification; baselines; multinomial **logistic regression**; **gradient-boosted trees (XGBoost)**; neural networks; the **transformer** and self-attention (FT-Transformer); embeddings; early stopping; random seeds and variance; **data augmentation by masking**; **missing data** ("not asked" ≠ "denied"); ensembling and **fusion**; calibration; safety-gated model adoption (non-inferiority) | §3.6, §3.7, §3.9, §3.11 |
| **Explainable AI** | Leave-one-finding-out **occlusion**; supporting / contradicting / missing evidence; reasoning paths in a graph; derived (not generated) explanations; guardrails that check every sentence | §3.12, §3.15 |
| **Knowledge representation** | **Knowledge graph** (nodes, edges, provenance); graph databases (**Neo4j**) and NetworkX; mapping between vocabularies (**crosswalk**, SKOS match types); medical code systems (SNOMED, ICD-10); circularity between a knowledge base and the data it generated | §3.4, §3.5 |
| **Probability and statistics** | **Bayes' theorem**, **naive Bayes**, log-likelihood; **entropy and information gain**; geometric mean (the **logarithmic opinion pool**); **calibration** (ECE, Brier score, reliability diagrams, Platt, isotonic, temperature scaling); **bootstrap confidence intervals**; McNemar's test; paired bootstrap; non-inferiority testing | §3.5, §3.9, §3.11, §3.13, §4 |
| **Information retrieval and NLP** | Corpus building through the NCBI E-utilities API; passage chunking; **BM25**; **dense sentence embeddings**; **reciprocal rank fusion**; text screening; **retrieval-augmented generation (RAG)** and **LLM hallucination** (tried, measured, not shipped); lexical claim checking | §3.14, §3.15 |
| **Clinical decision support and medicine** | **Differential diagnosis**; **must-not-miss** conditions; **red flags** and clinical decision rules (**ADD-RS**, **Wells**, **Braunwald**); ECG, troponin, D-dimer; alert fatigue; decision support versus diagnosis | §3.1, §3.10, §3.13 |
| **Research method** | Research questions and hypotheses; **pre-registration** and a frozen protocol with an amendment log; ablation study; baselines; the **test split opened once** behind a gate; reproducibility (seeds, mask digests, hashes); risk register; experiment log; reporting negative results | §4 |
| **Safety, ethics and compliance** | Disclaimer and scope limits; no treatment advice, enforced in code; closed-world limit; licence compliance and credits; synthetic demographics are not evidence of fairness; privacy (local only, no real patient data) | §3.10, §3.18, §6.5 |
| **Cloud and compute** | Kaggle GPU notebooks (T4) for training; CPU inference in plain NumPy on the laptop; Neo4j AuraDB Free; a throwaway Neo4j container in CI; resumable long jobs | §3.7, §3.18 |

**The tools,** with versions where recorded: Python 3.11.9 · NumPy · pandas · PyArrow · scikit-learn 1.9.1 · XGBoost 2.1.4 · PyTorch (training only, on Kaggle) · NetworkX 3.6 · Neo4j AuraDB (Neo4j 5.27) with the Python driver 5.28 · FastAPI 0.143 and uvicorn 0.54 · Streamlit 1.65 · Pydantic v2 · pytest · ruff and black · Git, GitHub and GitHub Actions · Kaggle notebooks · Synthea 4.0.0 (Java, run on Kaggle) · Ollama with Llama 3.1 8B (the language-model trial only).

---

## How these notes are organised

| Part | What you will find | Read it when |
|---|---|---|
| **§1 The project in five minutes** | The problem, the idea, the product, the headline results, and a 60-second spoken version | First, and again before any presentation |
| **§2 The dashboard, step by step** | "First you do this, then this appears", with real screenshots; what every box, column and symbol means, in words you can say to judges | Before a demo |
| **§3 How it works inside** | Every component in the order a request flows through it; for each: what it is, how it works, the engineering topic behind it, what to say, and its limits | To learn the system |
| **§4 Evaluation and results** | The metrics explained with small examples; the protocol; the results, failures included | Before questions about "how good is it" |
| **§5 Questions judges may ask** | About 50 questions with answers that are true and safe to say | The night before |
| **§6 Reference** | A one-page cheat sheet of numbers, a glossary, who explains what, the limits to state, the repository map, how to run it | Any time |

**Colour-coded boxes used throughout:**

> **🎤 Say this:** wording you can use aloud with judges.

> **🧠 Topic:** the engineering or science idea behind a part of the project, explained from scratch.

> **❓ Judges may ask:** a likely question, with a safe answer.

> **⚠️ Careful:** a claim that is easy to overstate, or a limit to state with the number.

---

# 1. The project in five minutes

## 1.1 The one-sentence version

Nightingale takes what a clinician knows about a patient with chest pain (age, sex, the findings that are present, the ones that are absent) and returns the **14 possible causes ranked**, with the **dangerous ones kept in view**, the **reasons** for each candidate, and **cited literature** beside it. It ranks and explains; it never diagnoses and never recommends a treatment.

## 1.2 The problem

Acute chest pain is one of the commonest and highest-stakes reasons to see a doctor. The clinician has to separate causes that kill if missed from harmless ones, often from the history and examination alone, before any test result is back.

- **Dangerous causes ("must-not-miss"):** heart attack (NSTEMI / STEMI), unstable angina, pulmonary embolism (a clot in the lung), pneumothorax (a collapsed lung), aortic dissection (a tear in the main artery), oesophageal rupture (Boerhaave syndrome), myocarditis, acute pulmonary oedema.
- **Harmless causes:** acid reflux (GERD), a panic attack, stable angina and others.
- **The errors are not equal.** A false alarm costs a test. A missed heart attack can cost a life. So the project is judged **first on keeping the dangerous conditions in view**, and only then on how often its first answer is right.

**Why existing computer aids fall short:**

1. **A plain machine-learning classifier** gives a label or a probability but no reasoning a clinician can inspect, so it can be neither trusted nor safely overridden.
2. **A large language model** writes fluent text, but can state false facts and cannot reliably cite where they came from.

Neither shows the two things a clinician actually reasons with: **what evidence supports each candidate**, and **what information is still missing** to tell the candidates apart.

## 1.3 The idea: four sources of judgement, combined

| Source | What it is | What it is good for |
|---|---|---|
| **A learned ranker** | A small neural network (a *transformer*), trained on a large set of synthetic patients | Weighing many findings together, learned from data |
| **A cardiac knowledge graph** | A network of 14 conditions and the findings linked to them, built from three sources | Explaining *why*, and covering a condition the model has never seen (aortic dissection) |
| **Red-flag rules** | Independent rules written after published clinical patterns | Keeping dangerous conditions first, whatever the model says |
| **Evidence retrieval** | Short passages from 2,067 open-access medical articles, found by search | Showing sources next to each candidate. Never used to rank |

The ranker and the graph are **fused** into one ranking (a *logarithmic opinion pool*, §3.9). The red-flag rules then put any flagged condition first. A **safety layer** runs last on every result.

## 1.4 What the user gets

A clinician enters age, sex and each finding as **present**, **denied** or **not asked**. Live, as each finding is ticked, they get:

1. a **ranked list of the 14 conditions**, red-flagged ones first;
2. **red-flag alerts** saying which published pattern fired;
3. for each of the top candidates: the findings that **support** it (✓), **contradict** it (✗), or are **expected but not recorded** (?); the **model's own reasons**; the **graph's reasoning paths**; and **cited evidence passages** with their licences;
4. in the console demo and the API: **what to ask next** (the questions and the tests to consider) and a **template explanation**.

It responds in about **10 to 25 milliseconds**, so the ranking follows the history as it is being taken.

## 1.5 What we found (the honest headline)

All figures are on **synthetic** patients, from the test split `[TEST]` unless marked.

1. **Training on masked copies of histories is what makes the system safe on short histories.** When only **25%** of a patient's answers are available, a plain logistic regression and a plain XGBoost reach must-not-miss recall@3 of **0.9198** and **0.8710**. Both are below the **0.95** target. Every model trained on masked copies reaches **0.998 or more**, for example the full system at **0.9986 [0.9980, 0.9991]**.
2. **On complete histories nothing can be separated.** DDXPlus draws each patient's answers only from their own condition's list, so every machine-learning model puts the true condition in the top 3 for **all 34,657 patients**. This is how the data was made, not skill.
3. **The fusion of the graph and the model adds nothing measurable** over the transformer alone. The graph's value is to explain, and to cover aortic dissection, which no training patient has.
4. **The red-flag rules are below their own target:** sensitivity **0.8285** at full evidence against a target of 0.95, and **0.1369** at 25%. They are a safety net, not the main safety mechanism.
5. **Six of the eight pre-registered hypotheses were not supported.** We report that as a result. The two that hold are H5 (calibration) and H4, and H4's support is hollow.
6. **The language-model explanation failed its own pre-registered checkpoint** (74% of its claims were unsupported against a bar of under 20%), so it is **built, measured and not shipped**.

> **🎤 Say this:** "Our most useful finding is a negative one about how we evaluate. On complete histories every model is perfect, because of how the dataset was generated. So we tested at 25% and 50% of the history, and there the safety comes from how the model was trained, not from the knowledge graph. We report the failed hypotheses as results."

## 1.6 What we do not claim

- **No clinical efficacy.** It was built and evaluated on synthetic and open data only.
- **Nothing about real patients.** Synthetic data overstates performance.
- **The graph is not shown to help accuracy** on DDXPlus, and its score there is circular (§3.4).
- **Not all 14 conditions are learned:** aortic dissection is hand-authored into the graph and rules. The system is **closed-world**: a patient with pneumonia is forced into one of the 14.
- **It is not new** to combine a knowledge graph with machine learning. The contribution is a careful, honest, pre-registered evaluation for one high-stakes presentation, plus specific findings (§4.8).

## 1.7 Your spoken versions

**Sixty seconds.**

> "Chest pain can be a heart attack or a panic attack, and a missed heart attack is far worse than a false alarm. Nightingale ranks the fourteen causes of acute chest pain for a clinician. It combines a small neural network trained on synthetic patients with a knowledge graph of the conditions and independent red-flag rules from published clinical patterns, and it shows the supporting and missing findings and cited literature for each candidate. It never diagnoses, and it is built on synthetic data. We tested it at full, half and a quarter of each history, with the protocol written before we trained anything and the test set opened once. We found that training on masked copies of histories is what keeps the dangerous conditions in view, that the knowledge graph adds explanation rather than accuracy, and that our language-model explanation failed its own check, so it is not in the product."

**Three minutes.** Use the sixty seconds, then add, in this order: the dashboard demo on GC-003 (aortic dissection ranked first though the model never saw it), then GC-001 (live re-ranking, the red flag, the reasons), then the two limits you state before anyone asks (the evidence's relevance was never judged, and the data are synthetic).

---

# 2. The dashboard, step by step

This part follows what a person does at the dashboard and what appears in response. Every screenshot is the real dashboard, captured on 2026-12-05. The screens use the four **golden cases**, hand-written clinical vignettes that the automated tests enforce.

## 2.0 Before you start

```powershell
./.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

Then open <http://127.0.0.1:8501>. It serves **on this machine only**.

| Check | Why |
|---|---|
| `data/` and `models/` are present on the laptop (they are not in git) | Without the transformer file the page ranks with the graph alone and the result reports `ml` as degraded |
| Neo4j AuraDB is resumed (press **Play** in the Neo4j console; a free instance pauses after 72 hours) | If you forget, nothing breaks: the identical local NetworkX copy answers. The result reports `graph_backend` as degraded |
| The corpus bundle is in `data/raw/retrieval_corpus/` | Without it the evidence blocks say no literature is shown |
| Plug the laptop in and start the page once to warm it | The first load builds the pipeline (graph and model) and caches it |

> **🧠 Topic: how a Streamlit page works.** Streamlit **re-runs the whole script from top to bottom** every time you change a widget. Values you want to keep live in `st.session_state`; the expensive things (the graph, the model) are built once and kept with `st.cache_resource`. That is why the ranking updates on every tick without any "Submit" button: each tick re-runs the script, which re-ranks. It is a *reactive* interface, like a spreadsheet that recalculates.

## 2.1 Step 1: open the page

![Figure 2.1. The dashboard's main area on first load: the title, a note that no findings have been entered, and the Differential table. (The sidebar form is on the left; it is shown in Figure 2.2.)](study-notes/img/dash_01_plain_main.png)

What you see, left to right, top to bottom:

| Element | What it is |
|---|---|
| **Sidebar: "The patient"** | The form. Everything the clinician enters goes here (§2.2) |
| **"Nightingale" and the subtitle** | "Clinical decision support for acute chest pain: 14 possible causes, ranked." |
| **Blue note: "No findings yet: the ranking below uses age and sex only."** | The page tells you that, with no findings, the order below carries almost no information: the model has only age and sex to go on. Do not read meaning into it |
| **"Differential" table** | The 14 conditions in ranked order (§2.3) |

> **🎤 Say this:** "With no findings entered the page says so, and the order of the table means nothing yet. That is deliberate: we would rather say 'no evidence' than show a confident-looking list."

## 2.2 Step 2: the sidebar, and the idea of "present, denied, not asked"

![Figure 2.2. The sidebar form with golden case GC-001 loaded (shown in two columns): the example chooser, age 58, sex M, six findings present (the box scrolls, so the last one or two are out of view) and two risk factors present. The two "denied" boxes are empty.](study-notes/img/dash_02_gc001_form.png)

| Control | What it does |
|---|---|
| **Start from an example** | Loads one of four golden cases (GC-001 to GC-004) into the form, so you can demo without typing |
| **Age** | A number from 0 to 120 |
| **Sex** | M or F |
| **Findings present** | Symptoms and signs the patient **has** (for example *Chest pain*, *Pressure-type pain*, *Radiation to jaw/arm*, *Diaphoresis* meaning sweating) |
| **Findings denied** | Symptoms and signs the patient has been **asked about and does not have** |
| **Risk factors present / denied** | The same two choices for risk factors (for example *Diabetes mellitus*, *Smoking*, *Hypertension*) |

The helper text under *Sex* says: "Anything not chosen counts as **not asked**, which is no evidence either way." This is the most important idea in the form, and it is a real engineering point.

> **🧠 Topic: three-valued findings and missing data.** Every finding has **three** states, not two: **present**, **denied** and **not asked** (unknown). "The patient denies leg swelling" and "nobody asked about leg swelling" are different facts. Treating "not asked" as "no" is a classic data bug: it makes a short history look like a patient who denied everything. We hit exactly this bug in a model (§3.6) and fixed it. In the code, a `Finding` carries an assertion of `present`, `absent` or `unknown`.

> **🎤 Say this:** "A denial is evidence, and a finding nobody asked about is not. The form keeps those apart, and so does the model."

**The list of findings** comes from the project's **crosswalk**, 67 concepts that the clinician-facing form, the red-flag rules and the graph all share (§3.4).

## 2.3 Step 3: the red flag and the Differential table

In Figure 2.2 the golden case GC-001 is loaded (a 58-year-old man with chest pain, pressure-type pain, radiation to the jaw or arm, sweating, exertional onset and breathlessness, who has diabetes and smokes). Two things appear in the main area at once (Figure 2.3).

![Figure 2.3. The main area for GC-001: the red-flag banner and the Differential table. The table scrolls: it holds all 14 conditions, and the last four rows are below the visible ten.](study-notes/img/dash_02_gc001_main.png)

**1. The red-flag banner.** *"Red flag: Possible NSTEMI / STEMI: Ischaemic pattern: chest pain with two or more of exertional onset, radiation to jaw/arm, pressure character, or diaphoresis. Obtain ECG and troponin."* A red flag is a **rule**, written after a published clinical pattern, that fires independently of the model (§3.10). It always comes first, and it names the pattern that fired.

**2. The Differential table.**

| Column | Meaning |
|---|---|
| **#** | The **final rank** shown to the clinician |
| **Condition** | One of the 14 conditions |
| **Red flag** (⚠) | A red-flag rule fired for this condition |
| **Must not miss** (●) | This condition is dangerous if missed (8 of the 14 carry the dot) |
| **Model's rank** | The rank the **machine-learning ranker alone** gives it. A dash (—) means the model cannot score this condition (aortic dissection, §2.7) |
| **Graph's rank** | The rank the **knowledge graph alone** gives it |
| **✓** | How many of the findings the graph **expects** for this condition are **present** in the case |
| **✗** | How many are **denied** (they count against the condition) |
| **?** | How many are **expected but not recorded** (not asked) |

**How the final order is made:** red-flagged conditions first, then by the **fused score** of the model and the graph (§3.9). So the **#** column is not simply the model's order.

Read Figure 2.3 as a judge would:

- **Possible NSTEMI / STEMI is #1 although the model ranks it only 4th.** The model's own first answer is *Unstable angina*, listed #2. The red flag is why NSTEMI is first. The graph ranks it 1st. This is the fusion of three sources showing its seams.
- **Unstable angina, acute pulmonary oedema and spontaneous pneumothorax carry the "must not miss" dot** and sit in the top five, so the dangerous conditions stay in view.
- **✓ 12, ✗ 0, ? 24 for NSTEMI:** twelve expected findings present, none denied, 24 not yet recorded.

> **❓ Judges may ask: "Why is the heart attack first when your model says it is fourth?"** Because the red-flag rule fired and flagged conditions always come first. That ordering is deliberate: the rules are independent of the model so that a model error cannot hide a dangerous condition. The cost is real, and we measured it: the red flags lower top-1 accuracy (§4.6), because a flag can name the wrong condition.

## 2.4 Step 4: open a condition

Under the table, the **top three** conditions have an expandable section (the first is open by default). Figures 2.4 and 2.5 are the open section for GC-001's first condition, in two halves.

![Figure 2.4. The top candidate for GC-001, first half: the red-flag reason, the supporting findings (left), the findings expected but not recorded (right), and the empty Against list.](study-notes/img/dash_02_gc001_detail_a.png)

![Figure 2.5. The same section, second half: the model's reasons for and against, and the graph's reasoning paths. The Evidence block follows (Figure 2.6).](study-notes/img/dash_02_gc001_detail_b.png)

| Block | What it means | Where it comes from |
|---|---|---|
| **Red flag** | The rule that fired, in one sentence | The red-flag rules (§3.10) |
| **Model: …** (grey line, when present) | A note about the model's coverage. For aortic dissection: *"Model: not in the training data: the graph and the rules only."* | The ranker's labels |
| **✓ Supporting** | The graph's expected findings that are **present** in this case. Each line shows a graph question and, after an arrow, **which of your findings answered it**: *"Have you had significantly increased sweating? ← Diaphoresis"* | The knowledge graph, through the crosswalk |
| **✗ Against** | Expected findings that were **denied**. Here "none recorded", because nothing was denied | The graph |
| **? Expected, not recorded** | Findings the graph links to this condition that the clinician has **neither confirmed nor denied**. The first eight are shown | The graph |
| **The model's reasons** | *"for: Radiation to jaw/arm, Breathlessness; against: Exertional onset, Pressure-type pain, Diaphoresis."* The model's strongest reasons for and against, found by removing each finding in turn | The occlusion method (§3.12) |
| **The graph's reasoning** | Paths such as *Chest pain → HAS_SYMPTOM → Possible NSTEMI / STEMI* | The graph's edges |
| **Evidence** | Passages from published articles, with citation and licence (§2.5) | Retrieval (§3.14) |

**What the "?" questions mean.** They are not questions we are asking the patient, and they are not findings the patient has. They are the **findings the knowledge graph links to this condition** that nobody has recorded yet, such as *"How intense is the pain?"* or *"Did you lose consciousness?"*. Their wording is DDXPlus's own, machine-translated from French, which is why some end in a colon (*"Characterize your pain:"*). Many are generic pain questions that apply to almost every chest-pain condition, so they say little about which condition is right. The **?** count in the table is how many such findings are missing for each condition. They are listed in the graph's order, not by importance.

> **⚠️ Careful: the model "against" exertional pain for a heart attack.** In Figure 2.5 the model lists *Exertional onset*, *Pressure-type pain* and *Diaphoresis* as reasons **against** NSTEMI. That looks wrong clinically. It is what the model learned from DDXPlus, where exertional and pressure-type pain belong to the **angina** conditions. The reasons show what the model learned, not medical advice. The graph and the red-flag rule still put NSTEMI first, which is why we fuse several sources instead of trusting one. Showing that disagreement is the point of showing the reasons.

## 2.5 Step 5: the evidence

![Figure 2.6. The Evidence block: each passage with its PubMed Central ID, article title, authors, journal, year and Creative Commons licence.](study-notes/img/dash_02_gc001_evidence.png)

Each excerpt is a short passage from an open-access article in **PubMed Central**. Under it you see the article's ID (a link), its title, authors, journal and year, and **its own licence** (for example *CC BY 4.0*, or *CC BY-NC-ND 4.0* for non-commercial). The block ends with a caption.

- **Diagnosis only.** Any sentence with treatment language is screened out when the corpus is built, screened again at load, and screened a third time before display. Evidence never recommends a treatment.
- **It never ranks.** The passages are attached **after** the ranking, so they cannot change it (this is tested).
- **The caption says the relevance was never judged.** Two team members were to judge the passages blind and had no time (experiment EXP-011), so we have no measure of how relevant the passages are. The page tells the reader to treat them as **leads, not proof**.
- **Evidence is retrieved for the first three candidates only.**

> **🎤 Say this, before anyone asks:** "The passages come with their citation and licence. We never measured how relevant they are, and the page says so. They are there so a clinician can follow a lead, and they never affect the ranking."

## 2.6 Step 6: change the history and watch it re-rank

The ranking recomputes after **every change** to the form, in about **10 to 25 ms** on the laptop CPU (the whole pipeline's 95th-percentile time is 13.6 to 16.9 ms on the golden cases, §4.9). This is the project's decision **D-14**: "real time" means the output updates as the history is taken.

Try these on GC-001 (they come from the demo guide, checked against the running system on 2026-11-10):

1. **Remove "Exertional onset", then add it back.** The list re-ranks at once.
2. **Move "Diaphoresis" from *Findings present* to *Findings denied*.** A denial is evidence; leaving a finding out is "not asked". The ranking changes differently for each.
3. **Clear all findings, then add chest pain, then pressure-type pain, then radiation to the jaw or arm, one at a time.** The differential narrows as the history grows. This is what the system is for, an incomplete history, and why it was trained on masked histories (§3.6).

> **🧠 Topic: latency percentiles.** The *median* (p50) is the typical time; **p95** is the time that 95% of requests beat. p95 and p99 show the slow tail, which is what a user notices. We report p95 because an average hides slow cases.

## 2.7 Step 7: the other golden cases

**GC-003, aortic dissection: the architecture's whole argument.**

![Figure 2.7. GC-003: a 64-year-old man with tearing chest pain radiating to the back, sudden onset, an inter-arm blood-pressure difference and hypertension. Aortic dissection is ranked first, and its Model's rank is a dash.](study-notes/img/dash_03_gc003_main.png)

![Figure 2.8. GC-003, the aortic-dissection section: the grey line says the model has never seen this condition; the supporting findings and the findings still to look for follow.](study-notes/img/dash_03_gc003_detail_a.png)

Aortic dissection is **first**, with a red flag, although the model has **never seen** a dissection patient: DDXPlus has none. Look at the table: its **Model's rank is "—"**, and the model's own first answer is *spontaneous pneumothorax*, while the **graph's rank is 1**. The note reads: *"Model: not in the training data: the graph and the rules only."*

The point: **a model alone cannot rank what it was never trained on; knowledge and rules can.** This is why the graph and the rules exist. The "? Expected, not recorded" list also shows what to look for next in a suspected dissection: *pulse deficit*, *new aortic regurgitation murmur*, *focal neurological deficit*, *hypotension or shock*.

**GC-002, pulmonary embolism: two red flags.**

![Figure 2.9. GC-002: a 42-year-old woman with pleuritic chest pain, sudden onset, breathlessness and leg swelling. Two red flags fire, for pulmonary embolism and for spontaneous pneumothorax.](study-notes/img/dash_04_gc002_main.png)

Pulmonary embolism is first and flagged (model rank 1, graph rank 1). A **second** flag fires for spontaneous pneumothorax (sudden-onset pleuritic pain with breathlessness), which is correct behaviour: both are dangerous and share the pattern, so both are shown.

**GC-004, benign reflux: denials, and no flag.**

![Figure 2.10. GC-004: the form for a 35-year-old woman with burning, post-prandial pain that is worse lying flat, who denies exertional onset, radiation to the jaw or arm, and sweating.](study-notes/img/dash_05_gc004_form.png)

![Figure 2.11. GC-004's result: no red flag fires, GERD is first by both the model and the graph, and the ✗ column is filled for the conditions that expect the denied findings.](study-notes/img/dash_05_gc004_main.png)

This is the only golden case with **denied findings**, so it is the one that fills the **✗** column: pericarditis and myocarditis have 1 denied finding each, acute pulmonary oedema 2, while GERD has 0. Denials count against the conditions that **expect** those findings. No red flag fires, and GERD is first by both the model and the graph.

> **🧠 Topic: golden tests.** The four cases encode what a clinician would expect: GC-003 must rank dissection first, GC-004 must rank reflux first with no flag, and so on. They are automated tests run on every change, **with the red flags on and off** (because flagged conditions are sorted first, a case with a flag could not otherwise detect a ranking regression). The team rule: **if a golden case fails, fix the component, never the expectation.**

## 2.8 Reading the table like an expert: what disagreement means

| You see | It tells you |
|---|---|
| **Model's rank and Graph's rank agree** (GC-002, pulmonary embolism: 1 and 1) | Two independent sources support the same answer |
| **They disagree** (GC-001, NSTEMI: model 4, graph 1) | The sources see different things. The model learned a pattern in the data; the graph states what is known. The flag and the fusion decide the final order, and the reasons let you inspect the disagreement |
| **Model's rank is "—"** (aortic dissection) | The model cannot score it; the graph and the rules carry it |
| **A high ? count** | Much of what the graph expects for this condition has not been asked. The ranking for it rests on less evidence |
| **A non-zero ✗** | Something the clinician denied is something this condition expects |

## 2.9 What is not on the page (and where it lives)

The dashboard page was **deliberately cut back on 2026-12-05** at the owner's direction. These parts of the system still exist and still run; the page just does not draw them. Know this, because judges who have read the report may ask.

| Not drawn on the page | Where it still lives |
|---|---|
| **The disclaimer banner** ("Clinical decision support, not a diagnosis…") | In **every `DiagnosisResult`**, every **API** response, the **console demo** and the report's **figures**. The safety layer attaches it to every result and cannot be removed. The `CLAUDE.md` rule records the owner's decision that the dashboard page does not draw it |
| **The explanation** (a template sentence naming the top candidate's supporting and missing findings and the model's strongest reasons) | In the result, the API (`POST /diagnose`) and the console demo (`scripts/demo.py`) |
| **What to ask next** (the questions the graph would learn most from, and the tests to consider with their guidelines) | `POST /next-questions`, the console demo, and the code in `app/view.py` |
| **The patient-history panel** (a synthetic Synthea patient card, display only) | The builder script and the card code are kept, with their tests |
| **The credits and licences box** | The text is kept in `app/view.py`; the project's licences are in the report and `docs/03` |
| **The "Running without…" notice and the ranker line** | The result's `degraded_components` list, the API and the console demo |
| **The note under the table** (ranks not probabilities; aortic dissection ranked by graph and rules) | Explained here and in §3.11 |

> **⚠️ Careful: the disclaimer.** If a judge asks where the disclaimer is, give the true answer: it is attached to every result the system produces (the API and the console demo show it) and the dashboard page does not currently draw it, by a decision recorded on 2026-12-05. Do not say the dashboard shows it. In any real deployment the disclaimer would have to be on the screen.

> **⚠️ Careful: attribution.** The credits box was how the dashboard credited DDXPlus (CC-BY-4.0) and Eka Care's BODHI-S (CC-BY-NC-4.0). With it gone from the page, say the sources and licences aloud, and put them in the report's acknowledgements and references.

## 2.10 A five-minute demo script for the page as it is now

1. **GC-003, aortic dissection (1 minute).** Select it. Point at *Model's rank: —* and *Graph's rank: 1*, the red flag, and the grey line *"not in the training data"*. Open the graph's reasoning. Say: "A model alone cannot rank what it was never trained on."
2. **GC-001, acute coronary syndrome (2 minutes).** Point at the red-flag banner and at the disagreement in the table (NSTEMI: model 4, graph 1). Open the first section: the supporting and missing findings, the model's reasons, the graph's reasoning, then the evidence. **Say the evidence limit aloud.** Then remove *Exertional onset* and add it back; move *Diaphoresis* to *denied*.
3. **Build a history from nothing (1 minute).** Clear all findings; add them one at a time.
4. **GC-002 and GC-004 (30 seconds).** Two flags for the embolism case; no flag and a filled ✗ column for the reflux case.
5. **The console demo (30 seconds), if asked about explanations or questions:** `./.venv/Scripts/python.exe scripts/demo.py --case GC-001` prints the explanation, the evidence, the questions to ask next (for GC-001: **rest pain** and a **crescendo pattern**, the findings that separate unstable angina from a heart attack) and the tests to consider (a **12-lead ECG** and **serial high-sensitivity troponin**, ESC 2023).

If the browser fails, the console demo shows the same result.

---

# 3. How it works inside, in the order a request flows

## 3.0 The request path at a glance

![Figure 3.1. The request path of the system, as built. Solid boxes are built and shipped; dotted lines are built but off, not deployed, or display only.](report/bmu/img/architecture.png)

Read it top to bottom. A **patient case** enters at the top. It is turned into the two forms each judge needs: **model tokens** for the machine-learning ranker, and **graph concepts** (through the crosswalk) for the knowledge graph. The ranker and the graph are **fused**. The **red-flag rules** read the case directly and independently. The result is a list of **candidates** with supporting, contradicting and missing findings. Around it are added the **model's reasons**, the **evidence**, **what to ask next** and the **explanation**; **guardrails** check the explanation; the **safety check** runs last; and the final `DiagnosisResult` goes to the **API** and the **dashboard**. The dotted boxes (a calibrator, a language-model explainer, the patient history) are built but not part of the shipped ranking.

**The seven steps, in code order** (`src/pipeline.py`): (1) score with the model and with the graph, independently; (2) fuse; (3) analyse each candidate's findings as supporting, contradicting or missing; (4) evaluate the red flags; (5) attach evidence and tests; (6) explain; (7) run the safety check.

---

## 3.1 The problem, the scope and the closed world

**What the system does:** it ranks a fixed list of **14 conditions** for one presentation, acute chest pain. This is a **differential diagnosis**: a ranked list of candidates, not a single answer.

| Condition | Group | Must-not-miss | In DDXPlus |
|---|---|:-:|:-:|
| Possible NSTEMI / STEMI (heart attack) | Cardiac, ischaemic | ✓ | ✓ |
| Unstable angina | Cardiac, ischaemic | ✓ | ✓ |
| Stable angina | Cardiac, ischaemic | | ✓ |
| Pericarditis | Cardiac, inflammatory | | ✓ |
| Myocarditis | Cardiac, inflammatory | ✓ | ✓ |
| Acute pulmonary oedema | Cardiac, failure | ✓ | ✓ |
| Atrial fibrillation | Cardiac, arrhythmia | | ✓ |
| PSVT (a fast heart rhythm) | Cardiac, arrhythmia | | ✓ |
| Pulmonary embolism | Non-cardiac mimic | ✓ | ✓ |
| Spontaneous pneumothorax | Non-cardiac mimic | ✓ | ✓ |
| Boerhaave syndrome (oesophageal rupture) | Non-cardiac mimic | ✓ | ✓ |
| GERD (reflux) | Non-cardiac mimic | | ✓ |
| Panic attack | Non-cardiac mimic | | ✓ |
| Aortic dissection | Vascular | ✓ | **✗** (graph and rules only) |

**Thirteen are learned from DDXPlus; aortic dissection is hand-authored** into the graph and a red-flag rule, because no DDXPlus patient has it.

**In scope:** one presentation; decision support only (a ranked list, evidence, reasoning, red flags, tests and questions to consider); synthetic and open data. **Out of scope:** autonomous diagnosis; any treatment or drug recommendation; real patient data; other presentations; clinical deployment; training a medical language model; any claim of clinical efficacy.

> **🧠 Topic: the closed-world assumption.** A closed-world system only knows the answers it was built with. A patient with **pneumonia** is still forced into one of our 14 (risk **R-13**), and every result is meant to say so. An *open-world* system would also be able to say "none of these". Naming this limit yourself is a mark of a careful team.

> **🧠 Topic: why "must-not-miss" drives the design.** In medicine the cost of errors is **asymmetric**. A system that is slightly less accurate overall but never loses a dangerous condition from view is safer than a more accurate one that sometimes does. So the headline metric is **must-not-miss recall@3**, with a target of at least 0.95 (§4.1).

## 3.2 The data

**DDXPlus** (Fansi Tchango et al., NeurIPS 2022; licence CC-BY-4.0) is a large **synthetic** dataset of patients generated by a clinical simulator. Each patient has an age, a sex, a list of **coded evidence** (answers to questions), the true pathology, and a ranked list of plausible conditions (the "differential").

| Fact | Value |
|---|---|
| Full release | 1,025,602 training and 132,448 validation patients, 49 pathologies |
| **Our subset** (patients whose true condition is one of our 13) | **255,900 training** (25.0%) and **33,963 validation** (25.6%) |
| The test split's subset | **34,657** patients (of 134,529 source rows); 16,972 have a must-not-miss condition |
| Validation patients with a must-not-miss condition | 16,943 |
| Questions our 13 conditions use | 84 of a vocabulary of 919 entries |
| Class balance | The biggest class is **2.70×** the smallest. The rarest, spontaneous pneumothorax, still has **10,162** training patients, so no class is too rare to learn |
| Findings per patient (validation) | mean 14.1, median 14, range 2 to 25 |
| Sex (validation) | 51.5% female, 48.5% male |

![Figure 3.2. Patients per condition in the validation split (33,963 patients); must-not-miss conditions in red.](report/bmu/img/eda_class_balance.png)

![Figure 3.3. Median and interquartile range of age by condition in the validation split (the ages are generated).](report/bmu/img/eda_age_by_condition.png)

**Evidence tokens come in four forms:**

| Form | Example | Meaning |
|---|---|---|
| Binary | `E_91` | A yes/no question (fever) |
| Categorical value | `E_54_@_V_161` | A question with a chosen answer |
| Numeric ordinal | `E_56_@_4` | A 0 to 10 scale such as pain intensity (12.6% of tokens). **Ordered**, not one-hot |
| The "NA" sentinel | `V_11` | Not applicable |

**Three traps in DDXPlus, all found and handled:**

1. **A listed token can mean "no".** For example "did not travel" is listed for 89.6% of patients. Every component therefore reads `positive_codes()`, the answers other than "no", never "the code appears in the evidence list".
2. **The English is machine-translated from French.** The French *déchirante* ("tearing", the descriptor of aortic dissection pain) becomes "heartbreaking". So every component works on **codes**, not on English text.
3. **The ground-truth differential is open-world.** 33% of its probability mass is on conditions outside our 13. So Precision@3 and Recall@5 count only the in-scope part (decision **D-8**), and Recall@5 on the full differential is always shown beside it.

**The synthetic demographics** are not realistic (about 50% female in every condition, and the heart-attack patients have a median age of 45). **Equal results by sex or age are an artifact, not evidence of fairness.**

**The three splits.**

| Split | Used for |
|---|---|
| **Training** | Only to train models, in the cloud |
| **Validation** | All development and tuning, and every figure not marked `[TEST]` |
| **Test** | Opened **once**, on 2026-11-09, after the code was frozen. Every `[TEST]` figure comes from it. It must not be scored again |

> **🧠 Topic: why three splits.** If you tune a model on the same data you report, you report how well you *fitted* the data, not how well you will do on new data (overfitting). The **validation** split is for choosing things; the **test** split is the one untouched exam, read once at the end. Our protocol went further: a software **gate** (§3.18) refuses to open the test split unless the code is frozen and a second opening needs a written reason.

> **🧠 Topic: synthetic data.** Synthetic patients avoid privacy and consent problems and give a free, large dataset, but they carry the **generator's** assumptions. Results on them describe how well we recover *the generator*, not how medicine works. That is why every result carries the words "synthetic" and why nothing here is a clinical claim.

> **⚠️ Careful: licences.** DDXPlus is CC-BY-4.0. BODHI-S (used to enrich four conditions) is **CC-BY-NC-4.0, non-commercial**, so the project is non-commercial and BODHI-S text is never committed. The embedding model is CC-BY-NC-2.0. Synthea is Apache-2.0. Of the 2,067 corpus articles, 844 carry a non-commercial term.

## 3.3 Contracts, the pipeline and graceful degradation

**The design principles** (`docs/02` §1):

1. **Every module is replaceable behind an interface.** Neo4j can become NetworkX, and the model a degraded stub, without anything downstream noticing.
2. **Degrade, never crash.** On a failure the system still answers and says what is missing.
3. **Safety is not downstream of the model.** The red-flag rules run independently.
4. **Explanations are derived, not generated.** They come from graph operations; a language model may only phrase them.
5. **Typed boundaries.** All data between modules uses the Pydantic models in `src/contracts.py`, which change only with all four team members' agreement.

**The data types** (`src/contracts.py`): `Finding` (a concept with an assertion: present, absent or unknown), `PatientCase`, `Candidate`, `FindingAssessment`, `Explanation` and `DiagnosisResult`.

**The interfaces:** `ConditionRanker`, `GraphStore`, `EvidenceRetriever` and `Explainer`. Each had a **stub** in week 1, so the pipeline ran end to end before any real component existed. The real components replaced the stubs one by one, and the **walking skeleton** (a real model and a real graph, end to end) was reached on 2026-09-24.

![Figure 3.4. The request and result types (the contracts) as an entity-relationship diagram.](report/bmu/img/erd_contracts.png)

**What happens when a part fails** (`degraded_components` in every result):

| Failure | What happens | Reported as |
|---|---|---|
| Model missing or mismatched | Graph-only ranking, exactly the graph's order | `ml` |
| Neo4j paused or offline | The identical NetworkX copy answers | `graph_backend` |
| No evidence bundle, or a bad one | No evidence shown | `rag` |
| Calibrator fitted for another system | Raw scores, no probability shown | `calibration` |
| Language model absent, ungrounded or failing the guardrails | The template explanation | `llm` |

> **🧠 Topic: interfaces, stubs and the walking skeleton.** Define the *shape* of each component first (its inputs and outputs), write a trivial stand-in (a stub), and make the whole system run end to end on stubs. Then replace the stubs with real parts one at a time. The system is always runnable, integration problems show up in week 1, and four people can work in parallel because each knows the contract. In software-architecture words this is **ports and adapters** (a "hexagonal" architecture): the core depends on interfaces, not on Neo4j or XGBoost.

> **🧠 Topic: fail-safe design / graceful degradation.** A medical tool must not go dark when something breaks. Ours keeps answering with what is left and **names** what is missing. A test proves that a model-less pipeline's ranking equals the graph's exactly.

> **🎤 Say this:** "Every part sits behind an interface and has a fallback. Pause the cloud graph database and the identical local copy answers; remove the model and it ranks with the graph alone. In every case the result names what is missing."

## 3.4 The cardiac knowledge graph and the crosswalk

**What a knowledge graph is.** A graph of **nodes** (things) and **edges** (relations between them). Ours has:

- **129 nodes:** 14 conditions, 66 symptoms (findings) and 49 risk factors.
- **321 edges, each with a source:** **245 from DDXPlus**, **56 from BODHI-S** (weighted by a likelihood band), and **20 hand-authored** for aortic dissection (weighted from the IRAD registry's published frequencies).

![Figure 3.5. Entity-relationship diagram of the knowledge graph and the crosswalk.](report/bmu/img/erd_kg.png)

- **Every edge keeps its source.** This provenance lets us build subsets for ablations (`only_sources()`) and disclose circularity (below). A fact two sources state counts once.
- **Two stores, one graph:** **Neo4j AuraDB Free** (the team's cloud graph database, label `CardiacKG`) and **NetworkX** (the identical local copy, used automatically when Aura is paused or offline). The graph is read once at start-up and scored in memory, so both answer exactly the same.
- **Why not BODHI-S as the backbone?** The first feasibility spike (EXP-001, risk R-01) found that only **31%** of our conditions matched BODHI-S, against a 60% gate. So the backbone is DDXPlus's own knowledge base (`release_conditions.json`), and BODHI-S only **enriches** four conditions.

**Two vocabularies, linked by the crosswalk.** DDXPlus's edges link conditions to **questions** (`DDX:E_nn`), not to answers. The red-flag rules, the golden cases and the dashboard use hand-authored concepts (`SYM:*` for symptoms, `RF:*` for risk factors). The **crosswalk** (`src/medical_kg/crosswalk.py`) maps 67 such concepts to DDXPlus answers.

> **🧠 Topic: SKOS match types.** The crosswalk labels each mapping with a SKOS relation: **exact**, **close**, **broader**, **narrower** or **related**, and allows **only the sound inferences** for each type. For example, a *broader* match does not imply its narrower concept. A test fails if any concept the code uses has no crosswalk entry.

> **🧠 Topic: circularity (risk R-12).** The graph's backbone is built from the *same knowledge base that generated the DDXPlus patients*. So the graph "predicting" those patients is like marking a student's answer against the notes the question was written from. On DDXPlus the graph alone ranks the true condition first for about **92%** of patients (top-1 0.9237 on the test split), and that number is **circular**, never a measure of skill. The honest evidence for the graph is the hand-written golden cases and aortic dissection, not DDXPlus accuracy. **Say it wherever a graph number appears.**

> **🎤 Say this:** "The graph's score on DDXPlus is circular, because the graph was built from the knowledge base that generated the data. We never report it as skill. Its value is explanation, and covering a condition the model has never seen."

## 3.5 Scoring with the graph: naive Bayes

**The task.** Given the present and denied findings, give each of the 14 conditions a score from the graph.

**The method** (`src/medical_kg/scoring.py`, experiment EXP-005): a **naive-Bayes log-likelihood** over the graph, closed under the crosswalk, giving a posterior over the 14 conditions.

> **🧠 Topic: Bayes' theorem and naive Bayes.** Bayes' theorem updates a belief with evidence: *P(condition | findings) ∝ P(condition) × P(findings | condition)*. **Naive Bayes** assumes the findings are independent given the condition, so the right-hand side is a **product** of one likelihood per finding. We take **logarithms**, so the product becomes a **sum** (numbers stay stable, and each finding's contribution is separately visible). Scores are log-likelihoods, at most 0; higher is better. Illustration with made-up numbers: if rest pain is 5 times as likely in unstable angina as in stable angina, then seeing rest pain adds log 5 more to unstable angina's score.

**Rules that make it behave:**

- **Not mentioned is not denied.** A finding the case does not mention counts for nothing; a **denied** one counts **against** the conditions that expect it. This is the three-valued logic of §2.2 again.
- **Answers imply their questions.** Without this, every chest-pain patient's "chest pain" would go to aortic dissection, the one condition whose hand-authored edges name it. A condition that asks a question gets the **mean** of the answer likelihoods the graph states for it.
- **Chosen over Personalised PageRank,** because it is more robust on the angina pair and breaks down **exactly** into each finding's contribution, which feeds the explanation and "✓ supporting".

**Two blind spots, by design:**

1. **Stable and unstable angina tie** when nothing is denied (stable angina's evidence sits inside unstable angina's), and the tie goes to unstable angina, the more dangerous. The graph alone ranks stable angina first for 0.000 of its patients.
2. **An answer only one condition states** (tearing pain, for dissection) **cannot discriminate** between conditions. The red-flag rule covers dissection.

**Why this matters on the dashboard:** the "Graph's rank" column is this score. The ✓, ✗ and ? counts come from the same graph.

## 3.6 Encoding the history, and the "asked" channel

**The encoder** (`src/ml/features.py`) turns age, sex and the evidence tokens into **607 columns**, fixed by the release files and not by the patients:

- binary findings: 0 or 1;
- categorical answers: **one-hot** under their question, with the default answer ("no") getting **no column**;
- ordinals: a **value plus an "answered" flag**;
- the NA sentinel: kept explicit.

Only 179 of the 607 columns are ever non-zero in the validation data, so the training job uses a **sparse matrix**. The encoder has a **fingerprint** (a hash of its columns), and a trained model records the fingerprint and **refuses rows encoded any other way**.

> **🧠 Topic: one-hot, ordinal and sparse encodings.** A computer cannot read "red/blue/green". **One-hot** gives each category its own 0/1 column. An **ordinal** (a 0 to 10 pain scale) keeps its order as a number. Most columns are zero for most patients, so a **sparse matrix** stores only the non-zeros (a *compressed sparse row*, CSR). A subtle XGBoost fact we hit: it reads a sparse matrix's absent entries as **missing** but a dense array's zeros as **values**, and the same trees then answer differently. So every input is converted to CSR.

**The defect we found (EXP-017, risk R-18).** In this encoding a "no" answer gets **no column**, so a **short history looks exactly like a patient who denied everything**. Given **no evidence at all**, XGBoost answered **atrial fibrillation with probability 1.000**: AF is the condition whose DDXPlus patients answer the fewest questions, so "few answers" pointed at it. At 25% of the history, XGBoost's must-not-miss recall@3 fell below target.

**The repair (EXP-018, EXP-019):**

1. An explicit **"asked" channel**: extra columns that mark which questions were asked, **691 columns** in all (fingerprint `ddd14019c66eff10`). Now "not asked" is distinct from "denied".
2. **Masked training copies.** Each training patient also appears with part of their history removed, so the model learns to answer from partial histories.

Models trained on masked copies carry the label suffix **`+aug`** (augmented), and **′ (prime)** when they also use the asked channel. At full evidence every question counts as asked, so the channel only helps a model trained on masked copies. We never derive "asked" from DDXPlus's listed default answers, because those depend on the condition and would **leak the label**.

> **🧠 Topic: missing data, MNAR and augmentation.** Data can be missing at random, or missing **because of** something. Here an unanswered question is informative (a clinician does not ask about everything), which is called *missing not at random* (**MNAR**). The cure is to tell the model **which** values are missing (the asked channel) and to **train on incomplete examples** (augmentation by masking). This is the project's central technical finding (§4.5).

> **🎤 Say this:** "A model trained only on complete histories confuses 'not asked' with 'no'. Given no evidence it answered atrial fibrillation with certainty. We fixed it by marking which questions were asked and by training on masked copies of histories. That one change is what restores safety at a quarter of the history."

## 3.7 The machine-learning rankers

**The family of models, with their labels:**

| Label | Model | Role |
|---|---|---|
| **B0** | Prevalence prior (just how common each condition is) | The floor |
| **B1-LR** | Multinomial **logistic regression** | A serious, simple competitor |
| **B1-XGB** | **XGBoost** (gradient-boosted decision trees), sparse input | A serious, strong competitor |
| **B1-DL′+aug** | A small **transformer** (an FT-Transformer) | **The configured ranker** since 2026-10-13 |
| **B2** | The knowledge graph alone | Is the graph useful by itself? (circular on DDXPlus) |

The `+aug` and ′ variants of each were retrained on masked copies. A claim against "B1" has to hold against **both** LR and XGB.

> **🧠 Topic: the models in plain words.**
> **Logistic regression** gives each input a weight, adds them up and turns the total into probabilities (a *softmax* for several classes). It is simple, fast and well calibrated.
> **XGBoost** builds many small decision trees one after another, each correcting the previous ones' mistakes. It is very strong on tables.
> **A neural network** stacks layers of weighted sums and non-linear functions, learned by gradient descent.
> **A transformer** is a neural network whose key part, **self-attention**, lets every input token look at every other token and decide how much to weigh it.

**The transformer** (`src/ml/deep.py`; decision D-12; experiment EXP-021):

- **Input:** one token per DDXPlus question (**84** tokens), each the **sum of its answers' embeddings** plus an **asked / not-asked embedding**; plus an **age** token, a **sex** token and a **[CLS]** token that collects the summary for the final prediction.
- **Shape:** width **96**, **2 blocks**, **4 attention heads**, a **ReGLU** feed-forward layer. The settings are the published FT-Transformer defaults (Gorishniy et al. 2021), **fixed before training**: nothing is tuned beyond early stopping (rule **T-6**).
- **Size:** **225,645 parameters**, about 9.6 million multiply-adds per patient (the same for every patient).
- **Training:** both arms, five seeds (42 to 46), on a **Kaggle T4 GPU**; 2 hours 10 minutes for all ten networks.
- **Storage:** weights saved as **JSON** (base64 float32, each with a SHA-256 hash), never as a pickle (which could run code when loaded).
- **On the laptop:** a pure **NumPy forward pass** on the CPU. There is no PyTorch on the laptop; nothing to install. About **1.4 ms** per patient.

> **🧠 Topic: attention, embeddings, early stopping, seeds.** An **embedding** turns a discrete thing (a question's answer) into a vector of numbers the network can learn. **Attention** computes, for each token, a weighted mix of all the other tokens, so the model can learn that two findings *together* mean something neither means alone. **Early stopping** halts training when a held-out slice stops improving, a defence against overfitting. A **seed** fixes the random initial weights; we train with five seeds (42 to 46) and report all of them, so a result is not an accident of one lucky seed.

> **🧠 Topic: why NumPy for inference.** Training needs a GPU and PyTorch; *using* the trained network needs only matrix multiplication. Re-implementing the forward pass in NumPy means the laptop, the tests and CI need no deep-learning library. A parity test checks it matches PyTorch to under 5 × 10⁻⁷. A performance lesson: NumPy's matrix product on non-contiguous 3-D views falls into a slow non-BLAS loop (100× slower), so the code keeps products 2-D or contiguous.

**The safety floor (decision D-13), fixed before training.** The transformer is allowed to replace logistic regression only if, **on validation**, all three hold:

1. it meets the safety targets (must-not-miss recall@3 ≥ 0.95 and a dangerous false-negative rate ≤ 0.02) at 100% **and** 25% of the history;
2. it is **non-inferior** to the logistic regression trained like it at 25% on must-not-miss recall@3 and on MRR (a paired 95% lower bound above **−0.005**);
3. it passes every golden case.

It passed at all five seeds, so logistic regression became the **backup** and the comparison. At 25%, against the logistic regression trained the same way, the transformer's MRR is higher by **+0.0018 [+0.0009, +0.0026]** and its must-not-miss recall is non-inferior (**+0.0006 [−0.0001, +0.0013]**). Against XGBoost trained the same way it is **level, not better**.

> **🧠 Topic: non-inferiority.** Ordinary tests ask "is A *better* than B?". A **non-inferiority** test asks "is A *no worse* than B by more than a small margin?". It is the right question when the new method has other advantages and you only need to rule out a safety loss. The margin (0.005) and the rule were **written down before any result**, which is what *pre-registration* means (§3.18).

> **❓ Judges may ask: "Why a transformer, and did deep learning win?"** The supervisor asked which deep model suits the approach and what it costs; the owner chose a small FT-Transformer and required it to be at least as safe as logistic regression first. It earns its place **over logistic regression**, and is **level with XGBoost trained the same way**. We report that. Its cost is 225,645 parameters and about 1.4 ms per patient.

## 3.8 From a typed case to model input

**The problem.** A clinician enters *concepts* (`SYM:radiation_jaw_arm`). The model needs DDXPlus *tokens* (`E_57_@_V_163`). Nothing in the data inverts this mapping.

**The solution** (`src/ml/case_tokens.py`). Two hand-curated tables choose **one representative answer per concept**, each with the original French. They were reviewed and approved as is (decision **A-8**, 2026-10-12). A concept whose crosswalk match is *narrower* than the DDXPlus answer is admitted by default (A-8); without that, "sudden onset" and "exertional pain" would vanish. Every dropped finding keeps a recorded reason. A **denial** is never a token; it only marks its question as *asked* (and only where it answers a whole yes/no question), which only a model with the asked channel can see.

**The limit (risk R-17).** This inversion has **no ground truth**. Tests only check that every concept round-trips back to itself. Consequence: a short hand-written case can make the model near-certain (for GC-001, unstable angina at 0.98 to 1.00), so **no raw score is ever shown as a probability**.

**The A-10 story, a good one for judges.** When we first ran the transformer alone on GC-001 it answered **acute pulmonary oedema**. We built the model's-reasons tool (§3.12) and it showed why: *"radiates to the jaw or arm"* had been mapped to the answer **"jaw"** (`V_121`). In DDXPlus **only acute-pulmonary-oedema patients give that answer**; the heart-attack and angina patients radiate **under the jaw** (`V_163`), to the biceps and shoulders. A clinically sensible translation was wrong **for the data**. The owner decided (A-10, 2026-10-13) to move it to `V_163`, and no golden expectation was changed.

> **🎤 Say this:** "Our explanation tool found a bug in our own input mapping. The jaw answer in the dataset belongs only to pulmonary oedema, so a clinically sensible translation made the model answer oedema for a heart attack. Seeing the model's reasons is how we caught it."

## 3.9 Fusion: the logarithmic opinion pool

**The task.** Combine the model's probabilities with the graph's posterior into one ranking.

**The method** (`src/fusion/pool.py`, `docs/02` §6; decision stage 2c): a **logarithmic opinion pool**, a weighted **geometric mean** of the two distributions, renormalised: *fused ∝ model^(1−α) × graph^α*. One weight, **α**, sets the balance. Our first design (a min-max sum) could never rank aortic dissection first, because the model cannot score it, so it was replaced.

> **🧠 Topic: opinion pooling.** When two experts give probability distributions, you can average them (a *linear* pool) or take a weighted **geometric mean** (a *logarithmic* pool, Genest & Zidek 1986). The logarithmic pool is the one that behaves like adding evidence in log-odds, which fits the naive-Bayes graph score. It has a useful property here: an expert who gives a condition near-zero probability can drag it down. We prevent a model from *vetoing* the graph with the next rule.

**Rules that make it safe:**

- **The model's probabilities are floored at 0.01**, so an overconfident model cannot veto the graph.
- **A condition the model cannot score takes the graph's posterior** at every weight. Aortic dissection is the case: this is how GC-003 ranks it first even with the red flags off.
- **A degraded or invalid model leaves the graph's order exactly.**
- **α was chosen by a pre-registered sweep** (EXP-006; the owner's Kaggle run of 2026-11-07, on validation): **α = 0.05** for the configured B1-DL′+aug (so the config reads `ml_weight` 0.95 and `kg_weight` 0.05) and 0.30 for the unprimed arm B1-DL+aug. For both, no α met the sweep's constraint, so the rule took the highest mean must-not-miss recall@3.

**What it found (and this is the sentence to remember):** the objective is **flat**. **The fusion adds nothing measurable over the transformer alone.** For B1-DL+aug the mean MRR is 0.9852 from α 0.05 to 0.45 and falls only past 0.85. At 25% the fused system is right alone for 1 patient and the model alone for 7 (exact p = 0.070). Aortic dissection reaches the top 3 for 0.0%, 0.1% and 1.9% of patients at 100%, 50% and 25% evidence, and pushes no must-not-miss patient out of it.

> **⚠️ Careful: do not oversell the fusion.** DDXPlus draws each patient's evidence from their own condition's list, so the model already saturates and there is little for the graph to add. The graph's contribution is **the one condition the model cannot score, and the explanation**, not accuracy. Say so plainly.

---

## 3.10 Red flags and the safety layer

**Red-flag rules** (`src/reasoning/red_flags.py`, sub-phase 2d, experiment EXP-008) are the project's independent safety net. There is **one rule per must-not-miss condition** (eight), and each follows a **published clinical pattern**, not a single suggestive finding.

| Condition | The pattern the rule follows | The sentence on the dashboard |
|---|---|---|
| Aortic dissection | The **ADD-RS** categories (Aortic Dissection Detection Risk Score; Hiratzka 2010, Rogers 2011) | "Pain with a highly specific sign of aortic dissection (tearing character, pulse deficit or inter-arm blood-pressure difference): aortic dissection must be excluded. This condition is absent from the training data and is detected by rule only." |
| Pulmonary embolism | A symptom **and** a **Wells** risk (leg swelling or calf pain, recent immobilisation or surgery, previous DVT) | "Pleuritic chest pain or breathlessness with a thrombosis risk factor … Consider PE." |
| Unstable angina | The **Braunwald** classification: rest pain or a crescendo pattern | |
| Possible NSTEMI / STEMI | Chest pain with two or more of exertional onset, radiation to the jaw or arm, pressure character, or sweating | "Ischaemic pattern … Obtain ECG and troponin." |
| Spontaneous pneumothorax | Sudden-onset pleuritic pain with breathlessness | "… exclude pneumothorax." |
| Boerhaave, myocarditis, acute pulmonary oedema | Their own rules | |

"Sudden onset" means DDXPlus `E_59` ≥ 8 (decision A-5). **Flagged candidates are listed first.** Which flags are clinically *appropriate* for which condition was settled by a three-judge majority over all 104 flag/condition pairs (decision A-7).

> **🧠 Topic: clinical decision rules.** Medicine encodes experience as scoring rules (the ADD-RS, the Wells score, the Braunwald classes). They are transparent, auditable and independent of any learned model, which is why they make a good safety net beside a model that could be wrong in ways nobody has seen.

**How the rules over-fired, and the fix (EXP-014, then EXP-008).** The first rules flagged **59%** of DDXPlus patients, and the dissection rule flagged **50%**, because back radiation alone fired it. After rewriting every rule to its published pattern, the dissection rule's false alarms fell from **50% to 8%** of patients.

> **🧠 Topic: alert fatigue.** A flag that fires too often is ignored. The right way to measure over-firing is the share of patients **without** a must-not-miss condition who get a flag (**25%**, validation), *not* the share of all patients, because half of DDXPlus's patients have one. We also report the flags' **precision**: **0.848** [0.845, 0.852] by A-7's clinical mapping and **0.512** [0.508, 0.516] strictly (a flag counts only if it names the true condition), validation.

**The honest numbers `[TEST]`:**

| Measure | Value | Target |
|---|---|---|
| Red-flag **sensitivity** (of must-not-miss patients, the share with a flag for their own condition) at 100% | **0.8285** [0.8229, 0.8344] | 0.95 |
| at 50% | 0.3318 [0.3245, 0.3386] | |
| at 25% | **0.1369** [0.1317, 0.1420] | |

**Not met, and we do not loosen a rule to chase it.** DDXPlus often omits the defining finding, and most rules need two or three findings together, so at 25% of the history the rules collapse (a quarter-history keeps about 28% of the answers beyond the initial one). **So the ranker has to keep the dangerous conditions in view too**, which is exactly what training on masked copies does (§3.6).

> **⚠️ Careful: what the red flags cost.** The flags put their condition first **even when the flag names the wrong one**. That is why the full system's top-1 is lower than the transformer's alone (0.8346 against 0.9987 at full evidence; 0.9371 against 0.9481 at 25%). It is a deliberate trade: safety first, a little rank accuracy second.

**The safety layer** (`src/reasoning/safety.py`) runs **last, on every result**, and enforces:

- the **disclaimer** is always present (it is restored if tampered with);
- **red flags come first**;
- **no treatment, drug or dose** in any sentence, test or evidence passage; a removed sentence is recorded in the explanation;
- **every failed component is named**.

> **🎤 Say this:** "The rules are independent of the model on purpose, so a model mistake cannot hide a dangerous condition. They are below their own sensitivity target, and we say so: they collapse on short histories. That is why the ranker itself is trained to keep dangerous conditions in view."

## 3.11 Calibration, and why the dashboard shows ranks

> **🧠 Topic: calibration.** A model is **calibrated** if, among all cases where it says "80% sure", it is right about 80% of the time. A model can rank well and still be badly calibrated (overconfident). **ECE** (expected calibration error) is the average gap between stated confidence and actual accuracy over 10 confidence bins; the **Brier score** is the mean squared error of the probabilities. A **reliability diagram** plots confidence (across) against actual accuracy (up): the diagonal is perfect. **Platt scaling**, **isotonic regression** and **temperature scaling** are three ways to adjust probabilities after training.

![Figure 3.6. Reliability diagram of the configured ranker B1-DL′+aug, raw scores, at 100%, 50% and 25% evidence (validation; the component alone). The diagonal is perfect calibration.](report/bmu/img/exp023_reliability_b1_dl_prime_aug.png)

**What we found (EXP-007 and EXP-023):**

- The transformer's raw top-label ECE is already tiny: **0.0003** [0.0001, 0.0008] at 100% and **0.0047** [0.0034, 0.0068] at 25% (validation). The logistic regressions are also well calibrated. So the models **stay raw**.
- **A calibrator fitted on full histories over-sharpens short ones.** Platt scaling raised B1-LR′+aug's ECE at 25% to 0.0981. **Isotonic regression** gives some true conditions almost zero probability at 25%. So a method must be judged at **every** evidence level, never at 100% alone.
- For the **fused** score, stage 2 (laptop CPU, 150 seconds) chose **temperature scaling**, lowering the ECE at 100% / 50% / 25% from 0.0327 / 0.0603 / 0.0773 to 0.0008 / 0.0051 / 0.0176.
- **It was not deployed.** On the hand-written cases, any calibrator leaves a short history **near-certain** (risk R-17; for GC-002 the first condition goes from 0.936 to 0.998). So the owner decided on 2026-11-09: **`calibration.file` stays null, ranks only, no probability is shown.** That is why the dashboard table has rank columns and no percentage.

**The raw fused ECE on the test split (hypothesis H5, supported):** 0.0099 [0.0094, 0.0103] for A0 and 0.0398 [0.0394, 0.0402] for A0′ at 100%, against a bar of 0.10.

> **⚠️ Careful: one unresolved discrepancy.** The raw fused score's validation ECE differs between two runs (0.040 / 0.064 / 0.078 on Kaggle and 0.0327 / 0.0603 / 0.0773 on the laptop). We did not investigate why. No verdict depends on it, but be ready to say it is recorded and unresolved.

## 3.12 The model's reasons: occlusion

**What the dashboard shows:** *"The model's reasons: for: Radiation to jaw/arm, Breathlessness; against: Exertional onset, Pressure-type pain, Diaphoresis."*

**How it is made** (`src/ml/reasons.py`): **leave-one-finding-out occlusion**. Remove each recorded finding in turn, rescore the case (all removals in **one batch**), and see how the condition's log-odds move. The findings whose removal lowers a condition most are its strongest reasons *for*; those whose removal raises it are reasons *against*. Only **names** are shown, never a raw score, and the dashboard says: *"Each recorded finding removed alone, strongest first; direction and order only. Findings that matter only together can each look weak."* It costs **0.4 to 6.5 ms** per case.

> **🧠 Topic: occlusion and explainability.** To explain a black box, **perturb its input and watch the output**. Removing one input at a time is *occlusion*. It is simple and faithful to what the model actually did. Its weakness is built into the dashboard's note: if two findings only matter **together**, removing either one alone changes little. A more elaborate method, SHAP, was planned and not built.

**Why it was worth building:** it found the A-10 bug (§3.8).

## 3.13 What to ask next

*(In the console demo and the API; the dashboard page no longer draws it, §2.9.)*

Two parts (`src/reasoning/next_questions.py`, `investigations.py`; sub-phase 3d):

1. **Questions to ask.** The findings the case has neither recorded nor denied, ranked by **expected information gain**: how much the answer would reduce the graph's uncertainty over the 14 conditions. Each comes with the conditions a "yes" or a "no" would favour. It is computed through the crosswalk exactly as the case would be scored, takes about **1.3 ms**, and never suggests pregnancy for a man. The model is not consulted, and every condition counts the same.

> **🧠 Topic: entropy and information gain.** **Entropy** measures uncertainty: a flat distribution over 14 conditions has high entropy; one nearly certain condition has low entropy. The **expected information gain** of a question is the expected drop in entropy once you hear the answer. Asking the question with the largest gain is how a good diagnostician (or a game of twenty questions) narrows things fastest. For GC-001 the top questions are **rest pain** and a **crescendo pattern**, the findings that separate unstable angina from a heart attack.

2. **Tests to consider.** A hand-written, **cited** table of diagnostic investigations for each condition, after ESC, ACC/AHA, BTS and other guidelines, shown for the top three candidates and every red-flagged one. **Investigations only, every line says "consider", and there is never a treatment.** For GC-001: a **12-lead ECG** and **serial high-sensitivity troponin** (ESC 2023). For GC-002: a probability score, then **D-dimer** or **CT pulmonary angiography** (ESC 2019). Two references written from memory were later checked on the publishers' pages (BTS 2023 pleural disease; WSES 2019 oesophageal emergencies) and found exact.

> **❓ Judges may ask: "Are the tests advice?"** No. They are diagnostic investigations, each from a published guideline, phrased "consider". The system never gives a treatment or a drug, and the safety layer removes any line that reads as one.

## 3.14 Evidence retrieval (search, not generation)

**What it is** (`src/rag/`; sub-phase 3a; experiment EXP-011): for each of the top three candidates, the system finds short passages from published articles and shows them with their citation and licence. It **never** ranks, and it **never** generates text.

**The corpus** (built on Kaggle on 2026-11-07): **2,067 articles and 26,190 passages** from **PubMed Central Open Access**, from 20 searches (446 articles skipped). Only articles with a **Creative Commons licence** in their XML were kept: 15 licence strings, the largest **CC BY 4.0** (979 articles). **844 articles carry a non-commercial term**, and each excerpt shows its own licence. Fetched at three requests a second or fewer, with no API key. Passages are embedded with the model `S-PubMedBert-MS-MARCO` (768 dimensions) at a pinned snapshot, and the bundle is checked by SHA-256.

**How a passage is found** (on the laptop, with **no model running**):

1. **BM25**, a keyword ranking.
2. A **dense** search over vectors precomputed on Kaggle (the query vector is a mix of precomputed vectors).
3. The two rankings are merged by **reciprocal rank fusion** with k = 60.

> **🧠 Topic: BM25, dense retrieval and reciprocal rank fusion.** **BM25** scores a passage by how many of the query's words it contains, counting rare words more (inverse document frequency) and correcting for passage length. It is fast and exact on keywords but blind to meaning. **Dense retrieval** turns text into a vector (an *embedding*) so that passages with similar meaning sit close together, and searches by closeness. It finds paraphrases but can miss exact terms. **Reciprocal rank fusion** combines two rankings without comparing their scores: each passage gets the sum, over the rankings, of **1 ÷ (60 + its rank)**, so something ranked high in both wins.

**Cost** (EXP-011): start-up 1.8 s; one candidate's retrieval takes p50 0.78 ms and p95 1.22 ms.

**Diagnosis only.** Any sentence with treatment language is never stored, embedded or shown; an article whose title names a treatment is dropped; text is screened at build, at load and before display, and the safety layer is the last screen.

> **⚠️ Careful: two stated limits (risk R-20).**
> **1. The relevance was never judged.** Two team members were to judge a pool of 159 rows and had no time, so Precision@3 and nDCG@3 do not exist. The hybrid search is the default **by default, not by a result**, and the dashboard says the passages' relevance is unjudged.
> **2. The laptop's query vector is a poor stand-in** for embedding the whole query. Its cosine with the full-sentence embedding has a mean of 0.963, but its dense top-10 overlaps the full sentence's by a median of **0.400**, under the pre-registered threshold of 0.5. So the first excerpt for a condition is not always on point.

## 3.15 The explanation, the guardrails and the language-model trial

**What ships: a template explainer.** It names the top candidate's supporting and missing findings, the model's strongest reasons, and five unrecorded findings with a count of the rest. It is **derived** from the result (design principle 4), not generated.

**Guardrails v1** (`src/reasoning/guardrails.py`, sub-phase 3c) run after the explainer and before the safety check. Each sentence must **trace to a source the result holds** (a candidate, a red flag, a model reason, a test or a cited passage), or it is listed in `unsupported_claims`. Citations may point only to the retrieved passages. The check is **lexical**, so a wrong relation between words the result holds would pass (disclosed).

**The language-model explainer was built, tried and does not ship** (sub-phase 3b, experiments EXP-009 and EXP-010). `src/llm/` holds an Ollama client and an explainer that may only **phrase** the derived reasoning, with a fallback to the template on any unsupported sentence, any treatment language or a timeout.

> **🧠 Topic: LLMs, hallucination and RAG.** A **large language model** predicts plausible text. It can **hallucinate**: state fluent falsehoods. **Retrieval-augmented generation (RAG)** feeds retrieved passages into the model's prompt to ground its answer. A **guardrail** is a check applied to the model's output. We did not assume RAG would help; we measured.

**The trial** (the owner's Kaggle run of 2026-11-07, validation, 47 minutes): `llama3.1:8b` at temperature 0, on 50 patients and the four golden cases, in four arms; no call failed. The checkpoint rule **was written and pre-registered before the run**:

| Arm | Claims | Unsupported | Rate [95% interval] |
|---|---|---|---|
| B3: the model alone | 247 | 247 | 1.000 [1.000, 1.000] |
| B3r: told to use only the facts it is given | 248 | 248 | 1.000 [1.000, 1.000] |
| B4: retrieval and the model | 244 | 243 | 0.996 [0.984, 1.000] |
| **A0+LLM**, the grounded explainer's raw answer | 220 | 163 | **0.741 [0.663, 0.803]** |

**Decision D-5's checkpoint failed** (the bar was a rate under 0.20), so the template stays, `llm.enabled` is false, and B3 and B4 are reported as not carried into the evaluation. The guardrails did their job: all 50 grounded answers failed guardrails v1, so the template's text was delivered and **none of the model's prose reached a user**. A language model asked to **rank** the 14 conditions ranked worse than the pipeline at every level, and adding retrieved passages made it worse.

> **⚠️ Careful: what the rate means.** The check asks each sentence to trace to what the arm was given, so a *correct paraphrase* fails: the rates measure **staying within the inputs, not correctness**. One model, one run, 50 patients, wide intervals.

> **🎤 Say this:** "We built a language-model explainer, set a pass mark before we ran it, and it failed: three quarters of its claims did not trace to the case. So it is not in the product. We kept the failed run in the record. The explanation you see is a template derived from the result, and every sentence is checked."

## 3.16 The patient knowledge graph (Synthea): built, display only

**The data:** **Synthea** v4.0.0 (an open synthetic-patient generator, Java, Apache-2.0), seed 42, generated on Kaggle: **1,359 patients, 1,013 alive on 2026-01-01**.

**The graph** (`src/patient_kg/`, `scripts/build_patient_kg.py`): built per patient from Synthea's records with a **SNOMED → `RF:*`** table (a SNOMED code is an international medical code), so a patient's history becomes findings with `source = "synthea"`. Six risk-factor concepts are mapped; 349 active condition codes are not. The laptop rebuild takes 12 seconds and reproduces every patient's findings.

**The decision (the owner, 2026-10-20): it is display only.** A synthetic patient's history is shown beside the case and **never feeds the ranking, the case's findings or its risk factors** (a DDXPlus patient has no history, so there is nothing to feed). It was tested three ways: in the source, by driving the page, and by mutation (a leak makes tests fail). So ablation A6 ("no patient graph") equals A0 **by construction**.

**Status on the dashboard:** the panel was built (a card of active conditions, risk factors, a "medication history (not advice)", and counts) and was removed from the page on 2026-12-05; the builder, the card code and their tests remain.

> **🧠 Topic: why display-only is a design choice, not a gap.** Feeding in a patient's history would mix two different synthetic worlds (a Synthea patient is not a DDXPlus patient) and would make the evaluation impossible to interpret. The team chose to show it as context and prove, with tests, that it cannot change the ranking.

## 3.17 The interfaces

**The dashboard** (Streamlit, `app/streamlit_app.py`; its logic in `app/view.py`, which CI tests without Streamlit): served on `127.0.0.1:8501` only; loads the four golden cases as examples; re-ranks on every change; shows **ranks, not raw scores**. The whole page is described in §2.

**The API** (FastAPI, `src/api/app.py`; served on `127.0.0.1:8000`, with automatic interactive documentation at `/docs`): an `X-Elapsed-Ms` header on every result, and the endpoints `POST /diagnose` (the full result as JSON), `POST /next-questions` (the questions worth asking next), `GET /conditions`, `GET /concepts` and `GET /health`. Every result carries the disclaimer.

**The command-line demo** (`scripts/demo.py`): runs a case on the real graph and model and prints the ranking, the explanation, the evidence, the questions and the tests. It is the fallback if the browser fails.

> **🧠 Topic: REST, validation and typed APIs.** A **REST** API exposes operations as URLs and JSON. FastAPI builds on **Pydantic**, so the request and response types are the same typed contracts the pipeline uses, and invalid input (for example an unknown sex value) is rejected automatically. Because the dashboard and the API call the **same** pipeline, they cannot disagree.

**Security and privacy posture:** both servers listen on `127.0.0.1` only (a prototype never exposed beyond the machine); nothing leaves the laptop; no real patient data; free text is **ignored by design** and tested; credentials live in a local `.env` file that is never committed.

## 3.18 Engineering practice behind the project

**Testing.** More than **1,400 automated tests** (1,494 passed and 15 skipped at the final check on 2026-11-11; a few page tests were rewritten on 2026-12-05). Layers:

- **Unit tests** for each function, often with hand-computed answers (for example the metrics).
- **Integration tests** that run the whole pipeline, with stubs and with the real components.
- **Golden clinical cases** (`tests/fixtures/golden_cases.yaml`): GC-001 to GC-004, run with red flags on **and** off. The rule: if one fails, **fix the component, never the expectation.**
- **Contract and invariant tests**, for example: no notebook may fetch the test split except the one that scores it; the patient history must not reach the ranking; free text must change nothing.
- Tests that need `data/` or `models/` **skip in CI** (which has neither) and run on the laptop.

**Continuous integration.** GitHub Actions runs on every push, on Python 3.11, with a **throwaway Neo4j container** for the live graph tests. `black` and `ruff` versions are pinned in one file (`requirements-dev.txt`) shared by CI and the laptop, so they cannot drift.

**Version control.** Work reaches `master` through branches and pull requests; parallel work runs in separate git **worktrees**. Tags mark milestones: **`v0.1-prototype`** (2026-10-14), **`v0.2-prototype`** (2026-11-08), **`v0.9-freeze`** (2026-11-09). `v1.0` is planned and not yet tagged.

**Reproducibility.** Random seeds are fixed (42 to 46). The evaluation masks have **digests** recorded before scoring (`e99a7a8fbf792675` and `af3a357f6454838a` for validation; `0136f67f1ca6542f` and `795acf2689f1415e` for the test split), and every scoring script **refuses to run unless they reproduce**. Model weights carry SHA-256 hashes; the encoder has a fingerprint; datasets are pinned to a revision. Seed 42's retrained XGBoost reproduced the original **byte for byte**, and the validation rehearsal reproduced **1,944 of 1,944** earlier figures exactly.

**Pre-registration and the freeze gate.**

- The evaluation protocol (`docs/05`) was **frozen on 2026-09-17, before any model was trained**, and changes only through dated, disclosed **amendments** (1, 2, 3, 3a, 3b).
- Experiments that *choose* something are written into `docs/08` **before** they run.
- At the freeze (`v0.9-freeze`, 2026-11-09), `configs/`, `src/` outside `src/eval/`, and `tests/fixtures/` were fixed. The **test-split gate** (`src/eval/freeze.py`) requires the tag as an ancestor, no changes in those paths, a clean tree, and the two mask digests reproduced; it records the opening and **refuses a second opening** without a stated reason.

> **🧠 Topic: pre-registration and the test set opened once.** The commonest way to fool yourself is to look at the test results, then adjust. **Pre-registration** commits you to the rules (hypotheses, metrics, pass marks) *before* seeing results, and a **single** opening of the test set means nothing can be tuned to it. Our verdicts on the test split matched the validation rehearsal row for row, which is the point of the discipline.

**Records.** `docs/08` is the **experiment log** (EXP-001 to EXP-023, every figure with its interval); `docs/07` the **risk register**; `PROGRESS.md` the **single source of truth** with a decision log and a **write-ahead protocol** (a task writes what it is about to do *before* doing it, so an interrupted session can be recovered).

**Compute and process rules.** The laptop's CPU does inference and short jobs; training and long jobs go to **Kaggle** (GPU notebooks that keep running with the browser closed); the laptop GPU is for short tests only, each with the owner's yes (D-9); installs are asked per task (D-4).

**Secrets and data hygiene.** Nothing under `data/` or `models/` is ever committed; BODHI-S text is never committed (its licence); models are JSON, not pickles; credentials stay in `.env`.

**Use of AI assistance.** Claude Code was used throughout under the owner's direction, with at most two or three agents at a time and every agent's work reviewed on the real data before merging. **How this is acknowledged in the report is the team's decision**; be ready to say plainly that AI assistance was used.

---

# 4. Evaluation and results

## 4.1 The metrics, explained with a small example

Imagine 10 patients, and for each the **rank** the system gave their true condition: `1, 2, 1, 3, 1, 1, 2, 4, 1, 1`.

| Metric | What it measures | On the example |
|---|---|---|
| **Top-1** | The share of patients whose true condition is ranked **first** | 6 of 10 have rank 1, so **0.60** |
| **Top-3** | The share whose true condition is in the **top 3** (the primary ranking metric) | 9 of 10 have rank ≤ 3, so **0.90** |
| **MRR** (mean reciprocal rank) | The average of 1 ÷ rank. It rewards being near the top, not just inside it | (1 + ½ + 1 + ⅓ + 1 + 1 + ½ + ¼ + 1 + 1) ÷ 10 = **0.758** |
| **Must-not-miss recall@3** (the **headline** metric) | Of the patients whose true condition is a **must-not-miss** one, the share with it in the top 3 | If 4 such patients have ranks 1, 3, 2, 4, then 3 of 4 = **0.75** |
| **Dangerous false-negative rate** | The share of must-not-miss patients whose true condition falls **outside the top 5** | Targets: recall@3 **≥ 0.95**; this rate **≤ 0.02** |
| **Red-flag sensitivity** | Of must-not-miss patients, the share that got a flag **for their own condition** | Target ≥ 0.95 |
| **Red-flag precision** | Of the flags fired, the share that are clinically appropriate | Reported, not targeted |
| **Precision@3, Recall@5** | Agreement with DDXPlus's own ranked differential, **in-scope part only** (decision D-8) | Capped by the open-world differentials |
| **ECE, Brier** | How well the stated confidence matches reality (§3.11) | ECE target < 0.10 |
| **Latency p50 / p95 / p99** | How long a request takes (§2.6) | Target < 5 s without an LLM |

> **🧠 Topic: why several metrics.** No single number captures a safety system. Top-1 says how often the first answer is right; **must-not-miss recall@3** says whether the dangerous conditions stay in view; **calibration** says whether the confidence can be believed; **latency** says whether it is usable. A system can win one and lose another, which is exactly what we found for the red-flag layer (§4.6).

## 4.2 The protocol, the hypotheses and the comparisons

The protocol (`docs/05`, now version 1.5) was **frozen on 2026-09-17, before any model was trained**. It lists the research questions and the hypotheses, the metrics and the pass marks.

| Question | Hypothesis | Verdict on the test split `[TEST]` |
|---|---|---|
| RQ1: does fusing graph and ML beat either alone? | **H1**, and **H1-R** at 25% evidence | **Not supported**, 0 of 5 seeds |
| RQ2: does the system improve safety over ML alone? | **H2**, and **H2-R** at 25% | **Not supported**, 0 of 5 seeds |
| RQ3: does evidence grounding reduce unsupported claims? | **H3** | **Not supported** (validation, 50 patients; rate 0.741 against under 0.20) |
| RQ4: which components contribute? | **H4**: removing the graph hurts must-not-miss recall more than top-1 | **Supported by the rule, and hollow**, 5 of 5 seeds |
| RQ5: are the confidence scores calibrated? | **H5**: ECE < 0.10 | **Supported**, 5 of 5 seeds |
| RQ6: does the deep ranker hold up better on incomplete histories? | **H6**: beats each classical model trained like it, at 25% | **Not supported**, 0 of 5 seeds |

**Baselines:** B0 (prevalence), B1-LR and B1-XGB (a claim must hold against **both**), B1-DL (the transformer), B2 (the graph alone), and B3 and B4 (a language model alone, and retrieval plus a language model; run on validation and **not carried** into the evaluation).

**Ablations** (what each component contributes): **A0** the full system; **A1** no graph; **A1b** no graph but red flags kept; **A2** no ML; **A3** no retrieval; **A4** no red flags; **A5** no calibration; **A6** no patient graph; **A7** classical ML in place of the transformer. A3, A5 and A6 equal A0 **by construction** (retrieval never ranks; no calibrator ships; a DDXPlus patient has no history). A0 uses B1-DL+aug; **A0′** uses B1-DL′+aug; both are always reported and judged separately.

**Success levels:** **Minimum** (a working prototype ranking with red flags, with documentation and baselines) **met**; **Target** (plus cited evidence, calibrated confidence, the complete ablation study) **not met at 100%**, **met at 25% by A0′ only** and on a handful of patients; **Stretch** **not met**.

## 4.3 Three evidence levels

On full histories every model is perfect (§4.5), so nothing can be compared. The protocol therefore scores every system at **100%, 50% and 25%** of each patient's history.

- Age, sex and the presenting complaint are always kept. **Whole questions are dropped at random**, by a permutation seeded from the patient's id. The levels are **nested**: a 25% history lies inside its 50% one.
- **The masks were drawn once and their digests committed before any scoring** (§3.18). Every scoring script refuses to run unless they reproduce.
- The reduced-evidence claims (H1-R, H2-R, H6 and the reduced Target and Stretch) are judged at **25% only**; their 50% comparisons are reported beside them and not counted (amendment 3b, decided 2026-11-07).
- **The limit:** random masks measure **robustness to missing answers**. They are **not** a simulation of history-taking, where a clinician chooses what to ask.

## 4.4 The statistics

> **🧠 Topic: the bootstrap confidence interval.** Every figure carries a 95% interval, such as **0.9986 [0.9980, 0.9991]**. To make it, we **resample the patients with replacement** 1,000 times, recompute the metric each time, and take the 2.5th and 97.5th percentiles. A narrow interval means the number would hardly move with a different sample of patients. A figure with no interval is not reported.

> **🧠 Topic: McNemar's test and the paired bootstrap.** To compare two systems scored on the **same** patients, look only at the patients where exactly one of them is right. If one system wins those far more often than chance would allow, the difference is real (**McNemar's test**, exact). For a continuous measure like MRR we resample the patients and recompute the **difference** between the two systems (a **paired bootstrap**). Pairing removes patient-to-patient noise.

- **Five seeds (42 to 46)** for every stochastic model; every seed's figures are reported, and the seed-42 model is the one used.
- **A hypothesis passes only if every one of its comparisons passes.** A Target compares point estimates; a Stretch needs every test to pass; a pass needs the claimed system to be the better one (a tie fails).
- On the test split, a statistically significant win needs the comparator to miss at least six cases, which is why near-perfect comparators make wins impossible.

## 4.5 The central result: complete histories saturate, short ones separate

**On complete histories (100%) every machine-learning model is perfect.** `[TEST]` B1-XGB, B1-LR and both transformers put the true condition in the top 3 for **all 34,657 patients**, and the true must-not-miss condition for all 16,972 must-not-miss patients. No test can beat a comparator that misses nobody. The graph alone (B2) misses 27, and is circular. The reason: **DDXPlus draws each patient's evidence only from their own condition's list** (risk **R-16**). For 91.7% of patients no other condition fits their positive answers. This is how the data was generated, **not skill and not leakage**.

**At 25% of the history the systems separate.** Test split, seed 42, 34,657 patients, intervals in brackets:

| System | Top-1 | Top-3 | MRR | Must-not-miss recall@3 |
|---|---|---|---|---|
| B0 (prevalence only) | 0.1062 [0.1030, 0.1094] | 0.3061 [0.3013, 0.3109] | 0.2906 [0.2878, 0.2934] | 0.2168 [0.2105, 0.2231] |
| B1-XGB (plain) | 0.2482 [0.2439, 0.2524] | 0.9035 [0.9003, 0.9068] | 0.5789 [0.5763, 0.5816] | **0.8710 [0.8659, 0.8764]** |
| B1-LR (plain) | 0.7652 [0.7604, 0.7697] | 0.9436 [0.9412, 0.9461] | 0.8575 [0.8546, 0.8602] | **0.9198 [0.9156, 0.9238]** |
| B1-DL+aug (transformer, masked training) | 0.9328 [0.9298, 0.9353] | 0.9980 [0.9975, 0.9984] | 0.9639 [0.9623, 0.9652] | 0.9982 [0.9975, 0.9988] |
| B1-DL′+aug (+ asked channel; **configured**) | 0.9481 [0.9456, 0.9503] | 0.9988 [0.9985, 0.9991] | 0.9723 [0.9711, 0.9735] | 0.9986 [0.9980, 0.9991] |
| B2 (graph alone; circular) | 0.7676 [0.7632, 0.7717] | 0.9389 [0.9365, 0.9415] | 0.8540 [0.8512, 0.8567] | 0.9405 [0.9371, 0.9442] |
| **A0′** (the full system: transformer + graph + red flags) | 0.9371 [0.9343, 0.9396] | 0.9988 [0.9985, 0.9992] | 0.9667 [0.9653, 0.9680] | **0.9986 [0.9980, 0.9991]** |

**The headline, in one sentence:** the two **plain** models (trained only on complete histories) **miss the 0.95 safety target** at 25% (0.8710 and 0.9198), and **every model trained on masked copies meets it** (0.998 or more). **The safety comes from how the model was trained, not from the fusion.**

![Figure 4.1. Top-3 recall per condition at 100%, 50% and 25% evidence for each component alone (validation). Must-not-miss conditions are starred; B2 is the graph alone and is circular.](report/bmu/img/exp023_recall_top3_by_level.png)

> **🎤 Say this:** "The plain models trained on complete histories fall below our 0.95 safety bar when only a quarter of the history is available. Every model trained on masked copies stays above 0.998. So what protects the patient is the training, not the graph."

## 4.6 The verdicts, and what stands behind each

Verdicts at the reading in force (amendment 3b). They match the validation rehearsal **row for row**.

| Claim | A0 (B1-DL+aug) | A0′ (B1-DL′+aug) | Seeds, of 5 |
|---|---|---|---|
| H1, H2 (100%) | not supported | not supported | 0 |
| H1-R, H2-R (25%) | not supported | not supported | 0 |
| H6 | not supported | not supported | 0 |
| H4 | supported, **but hollow** | supported, **but hollow** | 5 |
| H5 | supported | supported | 5 |
| Minimum | met | met | 5 |
| Target, 100% / Stretch, 100% | not met | not met | 0 |
| Target, reduced evidence (25%) | **not met** | **met** | 0 / 5 |
| Stretch, reduced evidence | not met | not met | 0 |

**What stands behind them:**

- **H1, H2 at 100%: the comparators are perfect (R-16).** The one H1 check that passes is top-3 against B2, the graph alone (1.0000 against 0.9992), and B2 is circular.
- **The red flags lower top-1.** A0's MRR at 100% is **lower** than the model's: 0.9157 against B1-XGB's 0.9994, a difference of **−0.0837 [−0.0859, −0.0819]**. The red-flag layer is the cause: it ranks flagged conditions first even when the flag names the wrong one (strict flag precision 0.5089 [0.5047, 0.5128] at 100%). Removing the graph **and** the flags (A1) raises top-1 by **0.1642** [0.1606, 0.1685] (A0 0.8346 to A1 0.9987).
- **H1-R, H2-R at 25%.** Both arms beat the **plain** B1 models and B2 on every check. They do **not** beat the models **trained on masked copies**: for A0 against B1-XGB+aug, top-3 −0.0001 (p = 0.883) and MRR −0.0052 [−0.0062, −0.0044].
- **H6.** The transformer beats the logistic regression trained like it (against B1-LR+aug: top-3 +0.0008, p = 0.0024; MRR +0.0022 [+0.0015, +0.0028]) and is **level** with the XGBoost trained like it (MRR +0.0002 [−0.0005, +0.0009]). H6 needs **every** comparator, so it fails.
- **H4 is supported by the rule, and the rule is measuring something other than the graph.** Removing the graph and the flags leaves must-not-miss recall@3 exactly where it was (a change of **0.0000**) while top-1 *rises*. Against A1b (which keeps the flags and drops only the graph) both degradations are 0.0000: **the graph itself contributes nothing measurable.** Do not quote H4 as evidence that the graph helps.
- **H5.** Raw top-label ECE at 100%: 0.0099 [0.0094, 0.0103] for A0 and 0.0398 [0.0394, 0.0402] for A0′, against a bar of 0.10. No calibrator ships.
- **The reduced Target is met by A0′ only, on a handful of patients:** A0′ misses **40** of 34,657 in the top 3 at 25% (24 of 16,972 must-not-miss patients), the transformer alone 41, B1-XGB′+aug 56 and B1-LR′+aug 80. A0 misses 73 against B1-XGB+aug's 71. **The fused system equals its own component to within a patient. This is not a robust win.**
- **The five seeds.** Every verdict that reads supported or met holds at 5 of 5 seeds, and every one that reads not supported or not met holds at 0 of 5, so none is an accident of seed 42.

> **⚠️ Careful: say the failures as results.** Six of eight hypotheses are not supported. A pre-registered failure that you report plainly is stronger than a success you chose after looking.

## 4.7 Safety, the red-flag layer, and the breakdowns

The safety targets `[TEST]` at 25% of the history:

| System | Must-not-miss recall@3 (target ≥ 0.95) | Dangerous false-negative rate (target ≤ 0.02) |
|---|---|---|
| B1-XGB (plain) | 0.8710 [0.8659, 0.8764] **missed** | 0.0629 [0.0592, 0.0665] **missed** |
| B1-LR (plain) | 0.9198 [0.9156, 0.9238] **missed** | 0.0272 [0.0249, 0.0297] **missed** |
| A0 | 0.9981 [0.9974, 0.9987] met | 0.0003 [0.0001, 0.0006] met |
| A0′ | 0.9986 [0.9980, 0.9991] met | 0.0002 [0.0000, 0.0004] met |

**Patients missed in the top 3 at 25%** (of 34,657; the must-not-miss patients missed, of 16,972, in brackets): A0′ 40 (24), the transformer alone 41 (24), B1-XGB′+aug 56 (33), B1-LR′+aug 80 (45), plain B1-XGB **3,346 (2,190)**, plain B1-LR **1,954 (1,361)**, B2 2,119 (1,009). At 100% every system but B2 misses none.

**The red-flag layer** (§3.10): sensitivity **0.8285** at 100%, **0.3318** at 50%, **0.1369** at 25%, against a target of 0.95.

**By condition** (A0′ at 25%, `[TEST]`): top-3 is at least **0.993** for every one of the 13 conditions; the lowest is spontaneous pneumothorax, 0.9933 [0.9888, 0.9970]. Top-1 is lowest for **unstable angina, 0.6896 [0.6726, 0.7059]**, because it is confused with stable angina (§4.10).

**By sex** (A0′ at 25%, top-1, `[TEST]`): 0.9375 [0.9338, 0.9410] for women and 0.9368 [0.9330, 0.9408] for men. **Near-equal results by sex or age are an artifact of DDXPlus's synthetic demographics, not evidence of fairness.**

**By age** (validation only, descriptive; a test-split age breakdown would need a second opening of the split, so none was made): A0′'s must-not-miss recall@3 at 25% is **at least 0.9971 in all five age bands** (0-17, 18-39, 40-59, 60-79, 80+). The 80+ band is small (1,379 patients) so its interval is the widest. Plain B1-XGB is below 0.95 in all five bands.

## 4.8 What the project contributes, shows, and does not show

**Contributions** (we do **not** claim that combining a knowledge graph with ML is new):

1. a **red-flag-aware differential ranker** for one high-stakes presentation, evaluated on must-not-miss recall;
2. a **knowledge graph that covers a diagnosis absent from the training data** (aortic dissection);
3. a **pre-registered evaluation at three evidence levels**;
4. a **measured finding about incomplete histories and its repair** (the "asked" channel and masked training);
5. a **deep model adopted only through a safety floor** fixed before training;
6. an **ablation study of every component**, negative results included, run once on the test split.

**What the study found:** the safety result belongs to **training on masked copies**, not to the fusion; the graph's contribution is **not measurable** on DDXPlus (R-12, R-16); the red flags below their own target; the language-model explainer fails its checkpoint.

**What the results do not show:**

- anything about **real patients** (the data are synthetic and the world is closed: 14 conditions);
- whether the fusion helps **where the model does not saturate**;
- whether the retrieved passages are **relevant** (never judged);
- the **quality of the explanations** (no rated figure; the template explainer's own unsupported-claim rate was not measured; no clinician reviewed an explanation);
- a **calibrated probability on a hand-written case** (none is shown);
- an **age breakdown on the test split**.

## 4.9 Cost and latency

| Measure | Value (laptop CPU) |
|---|---|
| The transformer, batch 1, one thread | p50 1.29 ms, **p95 1.38 ms**, p99 1.52 ms; weights file 1.23 MB |
| The **whole pipeline**, golden cases, transformer plus evidence retrieval | **p95 13.6 to 16.9 ms**, of which 2.5 to 3.3 ms is retrieval |
| One candidate's evidence retrieval | p50 0.78 ms, p95 1.22 ms |
| What to ask next | about 1.3 ms |
| The model's reasons | 0.4 to 6.5 ms |
| The transformer | **225,645 parameters**, about 9.6 million multiply-adds per patient |

This is **soft real time**: fast enough that the dashboard re-ranks live (decision D-14). It is measured on one laptop. No language model runs, so the 5-second target is met by a wide margin.

## 4.10 Where the components go wrong

Error analysis (EXP-023, validation):

- **The three machine-learning components make the same errors at nearly the same rates.** The main one is **unstable angina ranked below stable angina**: 0.222 [0.206, 0.238] of its patients at 25% for the transformer. Only a troponin separates them, which is why "what to ask next" asks for one.
- **Must-not-miss misses at 25%:** 33 of 16,943 for the transformer, **most at rank 4** (just outside the top 3). None at 100% or 50%.
- 22 figures for the report are in `docs/figures/`, each carrying the disclaimer.

![Figure 4.2. Top-1 confusions of the configured ranker B1-DL′+aug at 25% evidence (validation). Each row is one true condition; the diagonal is the share ranked first.](report/bmu/img/exp023_confusion_b1_dl_prime_aug_25.png)

---

# 5. Questions judges may ask, with answers that are true

Answers are short on purpose. Where a number matters, the number is in the answer; where a limit matters, the limit is. If you do not know, say so and point to the record (`docs/08` for results, `docs/07` for risks).

## A. The big picture

**1. What problem does it solve, and for whom?**
A clinician seeing a patient with acute chest pain must separate causes that kill if missed from harmless ones, often before any test result. Nightingale ranks 14 causes live as the history is taken, keeps the dangerous ones in view, shows why each candidate is there, and shows cited literature beside it. It is decision support for a clinician, never a diagnosis.

**2. Is it accurate?**
On synthetic data it is very accurate, and synthetic data overstates it. At 25% of the history the full system has must-not-miss recall@3 of 0.9986 [0.9980, 0.9991] on the test split. The test split was opened once and nothing was tuned on it. There is no clinical validation and no real patient has been seen.

**3. Can it be used on patients?**
No. It is a research prototype on synthetic data with no clinical validation, no regulatory review and no approval. It is decision support, and a qualified clinician makes every decision.

**4. What is new here?**
We do not claim that combining a knowledge graph with machine learning is new. The contributions are: a red-flag-aware ranker evaluated on must-not-miss recall; a graph that covers a condition absent from the training data; a pre-registered evaluation at three evidence levels; a measured finding about incomplete histories and its repair; a deep model adopted only through a safety floor fixed before training; and an ablation study of every component with the negative results reported.

**5. What did you build, and what did you reuse?**
*Reused:* the DDXPlus dataset, BODHI-S's facts for four conditions, Synthea, PubMed Central articles, and libraries (NumPy, scikit-learn, XGBoost, PyTorch for training, Neo4j, FastAPI, Streamlit). *Built by us:* the crosswalk and the graph builder; the hand-authored aortic-dissection edges; the red-flag rules and the safety layer; the case-to-token mapping; the "asked" channel and masked training; the transformer's code, its NumPy inference and its safety floor; the fusion; the calibration code; the model's reasons; the question ranking and the cited tests table; the retrieval pipeline, screening and guardrails; the evaluation harness, the ablation runner and the test-split gate; the dashboard and the API.

**6. Why chest pain only?**
It is common, high-stakes and has well-defined must-not-miss conditions with published rules. One presentation made a deep, honest evaluation possible in 8 to 10 weeks.

## B. Data

**7. Why synthetic data, and what is the risk?**
Real patient data brings privacy, consent and access problems, and the project uses open and synthetic data only. The risk is that results describe the generator, not medicine. So every result is labelled synthetic and no clinical claim is made.

**8. Why does every model reach about 99.9% on full histories?**
Because of how DDXPlus was generated: each patient's evidence is drawn only from their own condition's list, so for 91.7% of validation patients no other condition fits their answers (risk R-16). It is the dataset's construction, not skill and not leakage. That is why we also score at 50% and 25% of the history.

**9. How was DDXPlus made?**
A clinical simulator generated about 1.3 million patients with age, sex, coded evidence, a true pathology and a ranked differential, across 49 pathologies. We keep the patients whose true condition is one of our 13 (255,900 for training and 33,963 for validation).

**10. DDXPlus's English is machine-translated. How do you cope?**
We use the evidence **codes**, never the English text. The French *déchirante* ("tearing") became "heartbreaking" in English, so any text matching would be wrong. The hand-curated mapping tables keep the original French beside each answer.

**11. Why 14 conditions, and what happens with pneumonia?**
The system is closed-world (risk R-13): it knows only these 14, so a patient with pneumonia is forced into one of them, and every result is meant to say so. An out-of-scope or abstention signal is listed as future work.

**12. Is it fair across sex and age?**
We cannot say. DDXPlus's demographics are synthetic (about 50% female in every condition), so near-equal results by sex or age are an artifact, not evidence of fairness. The safety result does hold in every age band on validation (at least 0.9971), but that describes the generator.

## C. Machine learning

**13. Why a transformer, and did deep learning win?**
The supervisor asked which deep model suits the approach and what it costs, and the owner chose a small FT-Transformer and required it to be at least as safe as logistic regression first. It beats the logistic regression trained the same way (MRR +0.0018 at 25%) and is **level with XGBoost trained the same way**. So deep learning earned its place over logistic regression, not over XGBoost, and we report that. It has 225,645 parameters and takes about 1.4 ms a patient.

**14. What is attention, in one breath?**
Each input token computes a weighted mix of all the other tokens, so the model can learn that two findings together mean something neither means alone. Ours has one token per question (84), plus age, sex and a summary token.

**15. What is the "asked" channel, and why does it matter?**
Extra input columns that say which questions were asked. Without them a short history looks like a patient who denied everything, and XGBoost answered atrial fibrillation with probability 1.000 given no evidence at all. With the channel and masked training, that is gone and safety is restored on short histories.

**16. What is masked training?**
Each training patient also appears with part of their history removed, so the model learns to answer from partial histories. Models trained this way carry `+aug`, and ′ when they also use the asked channel.

**17. How do you know it is not overfitting?**
Everything was tuned on validation only; the test split was opened once, behind a gate, after a freeze; nothing was tuned beyond early stopping (rule T-6); five seeds are reported; and the test verdicts matched the validation rehearsal row for row.

**18. Why not just use XGBoost?**
We did: it is a comparator, and trained on masked copies it is as safe as the transformer. The plain XGBoost, trained on complete histories, misses the safety target at 25% (0.8710). The finding is about training for incomplete histories, not about one model family.

**19. Why does the laptop run the transformer in NumPy?**
Using a trained network needs only matrix multiplication. A NumPy forward pass means the laptop, the tests and CI need no PyTorch. It matches PyTorch to under 5 × 10⁻⁷.

**20. What is calibration, and why no probabilities on screen?**
A model is calibrated if, among cases where it says 80%, it is right about 80% of the time. Ours are well calibrated on DDXPlus (ECE 0.0099 and 0.0398 at full evidence, bar 0.10). But on short hand-written cases any calibration leaves the model near-certain (risk R-17), so the owner decided to show ranks only.

## D. Knowledge graph, fusion and red flags

**21. What does the knowledge graph add? Does it help?**
Not measurably on DDXPlus: the fused system equals the transformer alone. Its value is for what the model has never seen (aortic dissection has no training patients) and for explanation: it supplies the supporting, contradicting and missing findings and the reasoning paths.

**22. What is circularity?**
The graph's backbone comes from the knowledge base that generated the DDXPlus patients, so its score on those patients (about 92% top-1) is like marking a student against the notes the exam was written from. We never report it as skill (risk R-12).

**23. Why a logarithmic opinion pool, and what is α?**
It is a weighted geometric mean of the model's probabilities and the graph's posterior, which behaves like adding evidence in log-odds. α is the graph's weight; EXP-006's pre-registered sweep chose 0.05 for the configured model. The model's probabilities are floored at 0.01 so it cannot veto the graph.

**24. Why is the heart attack first when your model ranks it fourth?**
The red-flag rule fired, and flagged conditions always come first, so a model error cannot hide a dangerous condition. The cost is real and measured: the flags lower top-1, because a flag can name the wrong condition.

**25. How were the red-flag rules chosen, and why are they below target?**
Each follows a published pattern (ADD-RS for dissection, Wells for pulmonary embolism, Braunwald for unstable angina). Sensitivity is 0.8285 at full evidence against a 0.95 target because DDXPlus often omits the defining finding, and it falls to 0.1369 at 25% because most rules need two or three findings together. We did not loosen a rule to chase the target.

**26. How do you limit alert fatigue?**
We measure over-firing on patients *without* a must-not-miss condition (25% flagged on validation) and rewrote the rules to published patterns, which cut the dissection rule's false alarms from 50% to 8% of patients.

**27. How can it rank aortic dissection if the model never saw it?**
The model cannot score it (its rank shows a dash). The condition takes the graph's posterior at every weight, and a red-flag rule after the ADD-RS fires on tearing pain, a pulse deficit or an inter-arm blood-pressure difference. Golden case GC-003 ranks it first even with the red flags off.

**28. Why does the model count exertional pain against a heart attack?**
Because DDXPlus does: in its synthetic patients exertional pain belongs to the anginas. The model's reasons show what it learned from the data, not medical advice. The graph and the red-flag rule still put the heart attack first.

## E. Explanations, evidence and language models

**29. How do you explain a ranking?**
Three ways: the graph's supporting, contradicting and missing findings with its reasoning paths; the model's reasons, found by removing each finding in turn (occlusion); and, in the API and demo, a template explanation derived from the result and checked sentence by sentence.

**30. What are the "?" questions, and where do they come from?**
They are findings the knowledge graph links to a condition that nobody has recorded yet, worded as DDXPlus's own questions (machine-translated, so some look odd). They do not say the patient has them. They are shown in the graph's order, not by importance. The separate "what to ask next" ranking uses expected information gain.

**31. Are the suggested tests advice?**
No. They are diagnostic investigations only, each from a published guideline and phrased "consider". The system never gives a treatment or a drug, and the safety layer removes any line that reads as one.

**32. Can the evidence recommend a treatment?**
No. Sentences with treatment language are screened out when the corpus is built, again at load and again before display, and an article whose title names a treatment is dropped.

**33. Are the evidence passages relevant?**
We do not know. Two team members were to judge them blind and had no time, so retrieval quality was never measured, and the page says so. The laptop's query vector also overlaps a full-sentence embedding's top 10 by only 0.40 at the median.

**34. Why is there no language-model explanation?**
We built it and set a pass mark before running it. On 50 patients 74% of its claims were not supported by the case, against a bar of under 20%, so the template stays. The check is lexical, so a correct paraphrase fails; we disclose that.

**35. What would you do with more time?**
A clinician's review of the golden cases and new cases; an independent test set of clinical vignettes (which would escape circularity but give wide intervals); an out-of-scope signal for the closed world; blind relevance judging of the passages; interactive history-taking that asks the top question and re-ranks; and de-identified real data under proper approvals.

## F. Evaluation

**36. Did you look at the test set more than once?**
No. It was opened once, on 2026-11-09, by a run that refused to start unless the code was frozen and two recorded digests reproduced. The opening is recorded in `docs/08` (EXP-012), and a second opening needs a written reason.

**37. What is a bootstrap confidence interval?**
We resample the patients with replacement 1,000 times, recompute the metric each time, and take the 2.5th and 97.5th percentiles. It shows how much the number would move with a different sample. Every figure in the project carries one.

**38. Six of eight hypotheses failed. Is that a failed project?**
It is a reported result. The protocol was written before training, so the failures are honest findings: on complete histories every model ties at a ceiling, and the fusion adds nothing measurable over the transformer. What holds is the safety result at short histories, and the explanation that it comes from masked training.

**39. What is must-not-miss recall@3, and why is it the headline?**
Of the patients whose true condition is a must-not-miss one (heart attack, embolism and so on), the share with it in the top 3. Errors are asymmetric in medicine, so the main measure is whether the dangerous conditions stay in view, with a target of at least 0.95.

**40. How fast is it?**
The transformer takes about 1.4 ms a patient and the whole pipeline 13.6 to 16.9 ms at the 95th percentile, retrieval included, on the laptop CPU. No language model runs.

## G. Engineering, process and ethics

**41. How did you test it?**
More than 1,400 automated tests: unit tests, integration tests, four golden clinical cases run with red flags on and off, and invariant tests (for example that the patient history cannot reach the ranking). CI runs them on every push. A failing golden case means fixing the component, never the expectation.

**42. How do you know the results are reproducible?**
Seeds are fixed (42 to 46); the evaluation masks have digests recorded before scoring and every scoring script refuses to run unless they reproduce; weights carry SHA-256 hashes; and the validation rehearsal reproduced 1,944 of 1,944 earlier figures exactly.

**43. How did you divide the work?**
Four segments (§6.3): the knowledge graph and graph reasoning; data and the ML rankers; clinical safety, fusion, evidence and explanation; and the platform, evaluation and integration.

**44. Did you use AI tools?**
Yes. Claude Code was used throughout under the owner's direction, with every agent's work reviewed on the real data before it was merged. How this is acknowledged in the report is the team's decision. Say it plainly.

**45. Can it be used commercially?**
No. BODHI-S (CC-BY-NC-4.0) and the embedding model (CC-BY-NC-2.0) are non-commercial, and 844 of the 2,067 corpus articles carry a non-commercial term. The project is for non-commercial academic use.

**46. What if a component fails?**
The ranking continues with what is left and the result names what is missing (`degraded_components`): no model gives the graph's order exactly; a paused Neo4j gives the identical local copy; no evidence bundle gives no evidence.

**47. Where is the disclaimer on the dashboard?**
Be exact. Every result the system produces carries it (the API and the console demo show it, and the safety layer enforces it), and the dashboard page does not currently draw it, by a decision recorded on 2026-12-05. In any real deployment it would have to be on the screen.

**48. What are the limitations?**
Synthetic patients; a closed world of 14 conditions; a circular graph on DDXPlus; random masks that are not real history-taking; hand-written cases that make the model near-certain so ranks are shown, not probabilities; no clinical validation; latency measured on one laptop; the evidence's relevance never judged; the template explainer's own unsupported-claim rate never measured.

**49. If this were real, what comes next?**
A clinician-led review and new golden cases, de-identified real data under approvals to test whether the findings carry over, a proper user study, regulatory assessment, and the on-screen disclaimer.

---

# 6. Reference

## 6.1 The numbers on one page

All figures are on **synthetic** patients. `[TEST]` = the test split, opened once. Seed 42 unless stated. Intervals are 95% bootstrap.

| What | Value |
|---|---|
| **Conditions** | 14 (8 must-not-miss); 13 learned from DDXPlus; aortic dissection hand-authored |
| **Data** (our subset) | 255,900 training · 33,963 validation · **34,657 test** (16,972 must-not-miss) |
| **Knowledge graph** | 129 nodes (14 conditions, 66 symptoms, 49 risk factors) · 321 edges (245 DDXPlus, 56 BODHI-S, 20 hand-authored) |
| **Crosswalk** | 67 concepts mapped to DDXPlus answers |
| **Encoder** | 607 columns; 691 with the "asked" channel |
| **Transformer** | 225,645 parameters · width 96 · 2 blocks · 4 heads · 84 question tokens + age, sex, [CLS] |
| **Fusion weight** | α = 0.05 (graph 5%, model 95%) for the configured model |
| **Evidence corpus** | 2,067 articles · 26,190 passages · 844 articles with a non-commercial licence |
| **Complete histories (100%)** | Every ML model: top-3 for all 34,657 patients `[TEST]` (the graph alone misses 27) |
| **Must-not-miss recall@3 at 25%** | Plain B1-XGB **0.8710** · plain B1-LR **0.9198** (both below 0.95) · masked-trained models **≥ 0.998** · **A0′ 0.9986 [0.9980, 0.9991]** `[TEST]` |
| **Dangerous false-negative rate at 25%** | B1-XGB 0.0629 · B1-LR 0.0272 (above 0.02) · A0 0.0003 · A0′ 0.0002 |
| **Patients missed in top 3 at 25%** | A0′ **40** of 34,657 · transformer alone 41 · B1-XGB′+aug 56 · B1-LR′+aug 80 |
| **Top-1 at 25%** | transformer alone 0.9481 · full system A0′ 0.9371 (flags lower top-1) |
| **Red-flag sensitivity** | 0.8285 at 100% · 0.3318 at 50% · 0.1369 at 25% (target 0.95) |
| **Calibration (raw ECE at 100%)** | A0 0.0099 · A0′ 0.0398 (bar < 0.10); no probability shown |
| **Language-model trial** | 0.741 [0.663, 0.803] unsupported claims (bar < 0.20); not shipped |
| **Latency** | transformer p95 1.38 ms · whole pipeline p95 13.6 to 16.9 ms |
| **Hypotheses** | 6 of 8 not supported (H1, H2, H1-R, H2-R, H3, H6); H4 (hollow) and H5 hold; Minimum met; reduced Target met by A0′ only |
| **Tests** | more than 1,400; CI green; 4 golden cases |

## 6.2 Glossary

| Term | Meaning |
|---|---|
| **A0, A0′** | The full system with the transformer B1-DL+aug (A0) or B1-DL′+aug (A0′, configured) as its model |
| **Ablation** | Remove one component and measure what is lost, to learn what each contributes (A1 to A7) |
| **ADD-RS** | Aortic Dissection Detection Risk Score: a published scoring of risk conditions, pain features and exam features |
| **Alert fatigue** | Clinicians ignore flags that fire too often |
| **α (alpha)** | The knowledge graph's weight in the fusion (0.05) |
| **"Asked" channel** | Input columns marking which questions were asked, so "not asked" ≠ "denied" |
| **Attention** | A mechanism letting each input token weigh every other token |
| **`+aug` / ′** | Trained on masked copies of histories / also using the asked channel |
| **B0, B1, B2** | Baselines: prevalence; the learned models (LR and XGB); the graph alone |
| **Bayes' theorem** | Updating a probability with evidence: P(H given E) ∝ P(H) × P(E given H) |
| **BM25** | A keyword ranking function using term frequency, rarity and passage length |
| **Bootstrap** | Resampling the data with replacement to estimate how much a number would vary |
| **Braunwald** | A classification of unstable angina (rest pain, crescendo pattern) |
| **Calibration** | Whether stated confidence matches how often the model is right |
| **CI (continuous integration)** | Automated tests run on every push (GitHub Actions) |
| **Closed world** | The system only knows its 14 conditions (risk R-13) |
| **Contract** | A typed data definition (Pydantic) at the boundary between modules |
| **Crosswalk** | The map between the project's concepts and DDXPlus's coded answers |
| **Dangerous false negative** | A must-not-miss condition ranked outside the top 5 |
| **DDXPlus** | A large synthetic patient dataset with coded evidence and 49 pathologies |
| **`degraded_components`** | The list in every result of parts that failed or are off |
| **Dense retrieval** | Search by meaning using vector embeddings |
| **Differential diagnosis** | A ranked list of candidate conditions |
| **Digest** | A short hash that proves the evaluation masks are the recorded ones |
| **ECE** | Expected calibration error: the average gap between confidence and accuracy over bins |
| **Embedding** | A learned vector that represents a discrete item or a piece of text |
| **Entropy / information gain** | Uncertainty of a distribution / the expected drop in it from learning an answer |
| **EXP-nnn** | An experiment number in the log `docs/08` |
| **FastAPI** | The Python framework serving the REST API |
| **Fingerprint** | A hash identifying an encoder's columns; a model refuses a mismatch |
| **Freeze gate** | Code that refuses to open the test split unless the code is frozen; records the opening |
| **Fusion** | Combining the model's and the graph's scores into one ranking |
| **Golden case** | A hand-written vignette (GC-001 to GC-004) that must always pass |
| **Guardrails** | Checks on generated text; ours trace each sentence to the result |
| **Hallucination** | A language model stating a fluent falsehood |
| **Isotonic regression / Platt scaling / temperature scaling** | Three ways to recalibrate probabilities |
| **Kaggle** | The free cloud notebook service used for GPU training and long jobs |
| **Knowledge graph** | Nodes and typed edges, each edge with its source |
| **Logarithmic opinion pool** | A weighted geometric mean of two probability distributions |
| **Logistic regression** | A linear model turned into probabilities; simple and well calibrated |
| **Masked copies** | Training patients with part of the history removed |
| **McNemar's test** | A paired test on the patients where exactly one of two systems is right |
| **MNAR** | Missing not at random: a value is missing because of something informative |
| **MRR** | Mean reciprocal rank: the average of 1 ÷ the true condition's rank |
| **Must-not-miss** | A condition whose missed or low ranking risks death (8 of 14) |
| **Must-not-miss recall@3** | Of those patients, the share with the condition in the top 3 (the headline metric) |
| **Naive Bayes** | Bayes' theorem with the findings assumed independent given the condition |
| **Neo4j AuraDB** | A cloud graph database (free tier); NetworkX is the local fallback |
| **Non-inferiority** | Showing a method is no worse than another by more than a margin |
| **Occlusion** | Explaining a model by removing one input at a time |
| **One-hot / ordinal** | A 0/1 column per category / a number keeping an order |
| **Parquet** | A compressed columnar file format for tables |
| **Pre-registration** | Writing the rules and pass marks before seeing the results |
| **RAG** | Retrieval-augmented generation: feeding retrieved text to a language model |
| **Red flag** | A rule-based alert for a must-not-miss pattern, independent of the model |
| **RRF** | Reciprocal rank fusion: combining rankings by summing 1 ÷ (60 + rank) |
| **SKOS** | A standard vocabulary of mapping relations (exact, close, broader, narrower, related) |
| **Softmax** | Turns scores into probabilities that sum to 1 |
| **Sparse matrix (CSR)** | A table storing only its non-zero entries |
| **Streamlit** | The Python framework that draws the dashboard; re-runs the script on each change |
| **Synthea** | An open synthetic-patient generator (patient histories) |
| **Test / validation split** | The exam read once / the data used for all development |
| **Top-k** | The share of patients whose true condition is in the top k ranks |
| **Transformer** | A neural network built on self-attention |
| **Walking skeleton** | A minimal end-to-end system on stubs, grown part by part |
| **XGBoost** | Gradient-boosted decision trees; very strong on tables |

**Decision and risk IDs you will meet** (all in `PROGRESS.md` §6 and `docs/07`):

| ID | Meaning |
|---|---|
| **D-5** | The language-model explainer is kept with a checkpoint; it failed, so the template stays |
| **D-7 / D-9 / D-4** | Where jobs run (cloud for training) / laptop GPU only with a yes / installs asked per task |
| **D-8** | Precision and recall count only the in-scope part of DDXPlus's differential |
| **D-12 / D-13 / D-14** | The deep model is a small transformer / safety first (the floor) / real time means live re-ranking |
| **A-7, A-8, A-10** | Red-flag appropriateness / the 17 representative answers approved / the jaw answer corrected |
| **E-2** | The reduced-evidence claims are judged at 25% only (amendment 3b) |
| **T-6** | No model is tuned beyond early stopping |
| **R-12** | Circularity: the graph and the data share a source |
| **R-13** | Closed world |
| **R-15** | Red flags over-fire (fixed to published patterns) |
| **R-16** | ML at the ceiling on complete histories |
| **R-17** | The concept-to-token mapping has no ground truth; hand-written cases are near-certain |
| **R-18** | "Not asked" read as "no" (fixed by the asked channel) |
| **R-19** | The deep ranker may be no better (partly realised: level with XGBoost) |
| **R-20** | Evidence relevance unjudged; part is non-commercially licensed |

## 6.3 Who explains what

The work was partitioned in four segments (`docs/19-work-partition.md`, which lists for each segment its files, tests, experiments, decisions and what the owner must be able to explain). Fill in the names.

| Segment | Name | Owns | Explains (sections here) |
|---|---|---|---|
| **P1: medical knowledge graph and graph reasoning** | | The graph from three sources; the crosswalk; the Neo4j and NetworkX stores; the naive-Bayes score; case-to-model tokens; the question ranking; the patient graph | §3.4, §3.5, §3.8, §3.13, §3.16 |
| **P2: data and the ML rankers** | | DDXPlus decoding; the encoder and the "asked" channel; masked training; B0 and B1; the transformer and its safety floor; calibration; the model's reasons | §3.2, §3.6, §3.7, §3.11, §3.12 |
| **P3: clinical safety, fusion, evidence and explanation** | | The red-flag rules; the safety layer; the opinion-pool fusion; the cited tests; the golden cases; evidence retrieval; the template explainer; guardrails; the language-model trial | §3.9, §3.10, §3.13, §3.14, §3.15 |
| **P4: platform, evaluation and integration** | | Contracts and the pipeline; the metrics harness; the evaluation protocol; the API; the dashboard; latency; error analysis; CI; the ablation runner and the test-split gate; the report | §2, §3.3, §3.17, §3.18, §4 |

Everyone should be able to give the sixty-second version (§1.7) and to answer questions 1 to 6 and 36 to 40 of §5.

## 6.4 Sentences to avoid, and what to say instead

| Do not say | Say instead |
|---|---|
| "The system diagnoses…" | "It ranks candidates for a clinician; it never diagnoses" |
| "It is 99.9% accurate" | "On synthetic complete histories every model is near-perfect because of how the data was generated; the informative level is 25% of the history" |
| "The knowledge graph improves accuracy" | "The graph adds explanation and covers aortic dissection; on DDXPlus the fusion adds nothing measurable, and the graph's own score is circular" |
| "The fusion beat the baselines" | "At 25% the full system is level with the transformer alone and ahead of the plain models, which is the effect of masked training" |
| "H4 shows the graph matters" | "H4 passes by the rule, but removing the graph changes must-not-miss recall by exactly zero; it is hollow" |
| "Deep learning won" | "The transformer beats logistic regression and is level with XGBoost trained the same way" |
| "The evidence is accurate / validated" | "The passages come with citation and licence; their relevance was never judged" |
| "The model gives X% probability" | "We show ranks; no calibrated probability is shown" |
| "It works on patients / in hospitals" | "It is a research prototype on synthetic data with no clinical validation" |
| "The dashboard shows the disclaimer" | "Every result carries the disclaimer; the dashboard page does not currently draw it (decision of 2026-12-05)" |
| "Team members are clinical experts" | Nobody on the team is described as a clinical expert; A-2's clinical question is still open |

## 6.5 Limits to state with every result, and the ethics and compliance summary

**Limits:**

- the patients are **synthetic**, so results describe DDXPlus's generator, not real patients;
- the world is **closed**: 14 conditions;
- the graph is **circular** on DDXPlus;
- random masks are **not real history-taking**;
- hand-written cases get **near-certain** model scores, so ranks are shown, not probabilities;
- there is **no clinical validation**;
- latency is measured on **one laptop**;
- the retrieved evidence's relevance was **never judged**;
- the template explainer's own unsupported-claim rate was **not measured**, and no clinician reviewed an explanation;
- the age breakdown is on **validation only**; near-equal results by sex or age are an artifact of synthetic demographics.

**Safety, ethics and compliance:**

- **Decision support only**, never a diagnosis; the disclaimer is attached to every result and every figure.
- **No treatment or drug recommendation anywhere**: not in explanations, tests or evidence; the safety layer strips it and records that it did.
- **Only synthetic and open data**; no real or identifiable patient record; both servers listen on `127.0.0.1` only.
- **Licences:** DDXPlus CC-BY-4.0; BODHI-S CC-BY-NC-4.0 (so the project is non-commercial and its text is never committed); PMC passages carry their own Creative Commons licence; the embedding model CC-BY-NC-2.0; Synthea Apache-2.0; Meta's Llama 3.1 licence page was gated and has not been read.
- **Honest evaluation:** a pre-registered protocol, the test split opened once, negative results reported, every figure with its interval and evidence level, every amendment disclosed.
- **Secrets:** the Neo4j credentials stay in a local `.env`, never committed or shared.

## 6.6 The repository map

| Path | What |
|---|---|
| `src/contracts.py`, `src/pipeline.py`, `src/conditions.py` | The data types, the pipeline, the 14 conditions |
| `src/medical_kg/` | The graph: sources, crosswalk, scoring, NetworkX and Neo4j stores |
| `src/ml/` | Features, masks, baselines, the transformer, the ranker, case-to-tokens, reasons |
| `src/fusion/` | The opinion pool and calibration |
| `src/reasoning/` | Red flags, safety, guardrails, investigations, next questions |
| `src/rag/` | Retrieval: BM25, bundle, corpus, screening, retriever |
| `src/eval/` | Metrics, reports, error analysis, SVG figures, the ablation core, the verdict rules, the test-split gate |
| `src/llm/`, `src/patient_kg/` | The language-model explainer (built, not shipped); the Synthea patient graph (display only) |
| `src/api/`, `app/` | FastAPI; Streamlit (`app/streamlit_app.py` and `app/view.py`) |
| `scripts/` | Builders, trainers, scorers, the demo |
| `notebooks/` | Kaggle and Colab jobs (training, reports, corpus) |
| `tests/` | The automated tests; `tests/fixtures/golden_cases.yaml` |
| `configs/config.yaml` | The configured ranker, graph, fusion weights, retrieval |
| `docs/` | `00` charter · `01` requirements · `02` architecture · `03` data · `04` safety · `05` protocol (frozen) · `06` conventions · `07` risks · `08` experiments · `09` learning guide · `11` compute runbook · `15` demo guide · `18` full report · `19` work partition · **`20` these notes** · `report/` the formal report · `presentation/` slide prompts · `figures/` |
| `PROGRESS.md`, `CLAUDE.md` | The status file and the working rules |

## 6.7 How to run it

```powershell
./.venv/Scripts/python.exe -m pytest                                # all tests, golden cases included
./.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py    # the dashboard, 127.0.0.1:8501
./.venv/Scripts/python.exe scripts/serve_api.py                     # the API, 127.0.0.1:8000/docs
./.venv/Scripts/python.exe scripts/demo.py --case GC-003            # the command-line demo
./.venv/Scripts/python.exe scripts/measure_latency.py               # EXP-022's latency (about 15 s)
```

Always use `./.venv/Scripts/python.exe`: plain `python` on this machine is 3.14 and bypasses the project's Python 3.11 environment.

**The day before a demo:** `git pull`; run the tests (they must be green); resume AuraDB (Play in the Neo4j console); check that `data/` and `models/` are on the laptop (`models/nightingale_b1_dl/b1_dl_asked_aug/seed42/b1_dl.json` must exist); plug the laptop in and warm the dashboard once; **do not touch the test split**.

## 6.8 The timeline and where the project stands

| Date | Milestone |
|---|---|
| 2026-09-17 | Week 1 begins; documentation set, scaffold, feasibility spike; **evaluation protocol frozen before any model is trained** |
| 2026-09-19 | B0 and B1 trained on Colab; the knowledge graph on Neo4j AuraDB |
| 2026-09-24 | **Walking skeleton**: a real model and a real graph, end to end |
| 2026-09-25 | Amendment 3 (three evidence levels); the "asked" channel evaluated; red flags rebuilt on published patterns |
| 2026-10-13 | The transformer trained and **adopted through the safety floor** (D-13) |
| 2026-10-14 | **`v0.1-prototype`**: the dashboard with the transformer, the graph, the flags and the reasons |
| 2026-11-07 | Amendment 3b (E-2 answered); α = 0.05 chosen; the retrieval corpus built |
| 2026-11-08 | **`v0.2-prototype`**: evidence wired; the language-model trial scored (it failed its checkpoint) |
| 2026-11-09 | **`v0.9-freeze`**; **the test split opened once** |
| 2026-11-10 | Test results recorded; the compliance pass; the Synthea panel and demo guide |
| 2026-11-20 and 11-22 | The project report built in the university's format, then cut to 37 pages (the 108-page version kept) |
| 2026-12-05 | The dashboard page cut back at the owner's direction; these notes written |

**Still open** (for the owner and the team): the **`v1.0` tag** (held for the owner's go-ahead) and the cleanup of stale branches and worktrees; the team's fill-ins for the report (names, enrollment numbers, dates, the AI-assistance acknowledgement, the plagiarism check, one dashboard screenshot, seven `[citation needed]` markers); the deck, the demo video and the rehearsal; A-2's clinical question; reading Meta's Llama 3.1 licence page.

---

*End of the notes. If a number here disagrees with `docs/08`, `docs/08` is right: it is the single record of every figure.*
