# Nightingale: what to study

**The models, mechanisms and topics we used, and what to learn about each**

A study guide for the team. It lists every main model, mechanism and topic in the project, plus the topics around them that a judge could reach for. Each entry says **what it is in our project**, **what to study**, **how to test yourself**, and **where to read** in the notes, the repository and the papers the project verified.

*Written 2026-12-05. Companion to the study notes (`docs/20-study-notes.md`, referred to below as "the notes"; §numbers are its sections). Every claim about the project comes from the repository's records.*

> **⚠️ Say this first, always.** Nightingale is decision support, not a diagnosis. It is a research prototype on synthetic patients, it knows 14 causes of chest pain and nothing else, and it has had no clinical validation.

---

## How to use this guide

**Three tiers.**

| Tier | Who | What |
|---|---|---|
| **A. Everyone** | All four members | Ten topics that anyone on the team must be able to explain to a judge in two minutes each. Learn these first |
| **B. Your area, in depth** | The owner of that part (P1 to P4) | The models and mechanisms behind each component. Everyone should know what they are; the owner should know how they work |
| **C. Around the project** | Anyone with time | Topics a judge could reach for that sit next to our work, including things we did **not** do and why |

**How to learn each topic (the same loop every time).**

1. Read the one-line entry and the notes section.
2. Study the listed sub-topics until you can explain each in your own words, without the page.
3. Answer the self-check questions aloud, then check them against the notes.
4. Find the topic in the code once (the file is named), so you can say "here is where it happens".

**Baseline assumed** (from `docs/09`): comfortable with Python, basic machine learning (train and test split, classification, overfitting) and reading a notebook. If that is not true for you, start with the "Fundamentals" cards in Tier C.

**The two habits judges reward.** Give the **number with its limit** (never a number alone), and say **what failed** before you are asked.

---

## The map: every topic in one table

| # | Topic | Tier | Owner | Notes § |
|---|---|:-:|:-:|---|
| A1 | The problem, differential diagnosis, must-not-miss | A | all | §1, §3.1 |
| A2 | Synthetic data, DDXPlus, and the train / validation / test discipline | A | all | §3.2 |
| A3 | Present / denied / not asked, the "asked" channel, masked training | A | all | §2.2, §3.6 |
| A4 | The transformer and why we compared three models | A | all | §3.7 |
| A5 | The knowledge graph and circularity | A | all | §3.4, §3.5 |
| A6 | Fusion, and why it adds nothing measurable | A | all | §3.9 |
| A7 | Red flags and the safety layer | A | all | §3.10 |
| A8 | The metrics and confidence intervals | A | all | §4.1, §4.4 |
| A9 | Pre-registration, the freeze, the test split opened once | A | all | §3.18, §4.2 |
| A10 | Limits, the closed world, and honest claims | A | all | §6.4, §6.5 |
| B1 | Logistic regression | B | P2 | §3.7 |
| B2 | XGBoost and decision trees | B | P2 | §3.7 |
| B3 | Training a neural network (loss, AdamW, dropout, early stopping, seeds) | B | P2 | §3.7 |
| B4 | Embeddings, attention and the transformer in detail | B | P2 | §3.7 |
| B5 | Feature encoding and sparse matrices | B | P2 | §3.6 |
| B6 | Missing data and augmentation by masking | B | P2 | §3.6 |
| B7 | The safety floor and non-inferiority | B | P2, P4 | §3.7 |
| B8 | Running a trained network in NumPy | B | P2 | §3.7 |
| B9 | Graphs, property graphs and provenance | B | P1 | §3.4 |
| B10 | Graph databases: Neo4j and NetworkX | B | P1 | §3.4 |
| B11 | Vocabularies, the crosswalk, SKOS, SNOMED, ICD-10 | B | P1 | §3.4 |
| B12 | Bayes' theorem and naive Bayes scoring | B | P1 | §3.5 |
| B13 | From a clinician's concepts to model tokens | B | P1 | §3.8 |
| B14 | Opinion pooling | B | P3 | §3.9 |
| B15 | Clinical decision rules and alert fatigue | B | P3 | §3.10 |
| B16 | Calibration | B | P2, P3 | §3.11 |
| B17 | Explainability by occlusion | B | P2 | §3.12 |
| B18 | Entropy, information gain and the tests table | B | P1, P3 | §3.13 |
| B19 | Retrieval: BM25, embeddings, reciprocal rank fusion | B | P3 | §3.14 |
| B20 | Language models, hallucination, retrieval-augmented generation, guardrails | B | P3 | §3.15 |
| B21 | Evaluation statistics in depth | B | P4 | §4.4 |
| B22 | Software architecture: interfaces, contracts, degradation | B | P4 | §3.3 |
| B23 | Testing and continuous integration | B | P4 | §3.18 |
| B24 | Reproducibility: seeds, digests, hashes, fingerprints | B | P4 | §3.18 |
| B25 | Web and API: Streamlit, FastAPI, REST, caching, latency | B | P4 | §2, §3.17 |
| B26 | Version control and working method | B | P4 | §3.18 |
| C1 | Fundamentals: probability, loss, gradient descent, overfitting | C | all | |
| C2 | Class imbalance and data leakage | C | P2 | §3.2 |
| C3 | Medical statistics words: sensitivity, specificity, precision, recall | C | all | §4.1 |
| C4 | ROC, AUC and why we did not use them | C | P2, P4 | |
| C5 | Cosine similarity and vector search | C | P3 | §3.14 |
| C6 | Hashing and safe model storage | C | P2, P4 | §3.7 |
| C7 | GPUs, notebooks and where jobs run | C | P2 | §3.18 |
| C8 | Creative Commons and licence compliance | C | P3 | §3.2 |
| C9 | Synthetic patient generators: Synthea | C | P1 | §3.16 |
| C10 | Ethics, fairness and "decision support versus diagnosis" | C | all | §6.5 |
| C11 | What we did not do, and why | C | all | §4.8 |

---

# Tier A: everyone must be able to explain these

### A1. The problem, differential diagnosis and must-not-miss

**In our project.** Rank 14 causes of acute chest pain. Eight are **must-not-miss** (heart attack, unstable angina, myocarditis, pulmonary oedema, pulmonary embolism, pneumothorax, oesophageal rupture, aortic dissection). The headline metric is whether those stay in view.

**Study.**
- What a **differential diagnosis** is: a ranked list of candidates, not one answer.
- Why errors are **asymmetric**: a false alarm costs a test; a missed heart attack can cost a life.
- The **14 conditions**, their hallmark findings and which eight are must-not-miss (`docs/09` §1.2 has the table).
- The **closed-world** assumption: only 14 conditions exist for the system (risk R-13).
- The difference between **decision support** and **diagnosis**.

**Self-check.** Why is must-not-miss recall the headline and not top-1 accuracy? What happens to a patient with pneumonia? Name five must-not-miss conditions and one hallmark of each.

**Read.** Notes §1, §3.1. `docs/09` §1.2 (medical primer). `src/conditions.py`. Reference: the 2021 AHA/ACC chest-pain guideline [gulati2021].

### A2. Synthetic data, DDXPlus and the train / validation / test discipline

**In our project.** DDXPlus is a large synthetic dataset from a clinical simulator. We keep the patients whose true condition is one of our 13: 255,900 for training, 33,963 for validation, and a test split of 34,657 opened **once**.

**Study.**
- What **synthetic data** buys (no privacy problem, large) and costs (it describes its generator, not medicine).
- **Overfitting**, and why three splits exist: train to learn, validation to choose, test to measure once.
- DDXPlus's **three traps**: a listed token can mean "no"; the English is machine-translated from French (use codes); the ground-truth differential is open-world.
- **Why every model scores about 99.9% on full histories** (risk R-16): evidence is drawn only from the patient's own condition's list. Not skill, not leakage.

**Self-check.** Why can a model get 99.9% and still tell us nothing? Why not tune on the test set? What did "déchirante" teach us?

**Read.** Notes §3.2, §4.5. `docs/03`. Reference: DDXPlus [tchango2022].

### A3. Present, denied, not asked: the "asked" channel and masked training

**In our project.** The form has three states for each finding. A model that treats "not asked" as "no" answers atrial fibrillation with certainty given no evidence. We fixed it with an explicit "asked" channel and by training on histories with parts removed. This is the project's central finding.

**Study.**
- **Missing data**, and the case where missingness itself carries information (**MNAR**).
- Why an encoding with no column for "no" makes a short history look like a patient who denied everything.
- **Data augmentation**: here, masked copies of each training patient.
- The labels **`+aug`** and **′** (prime).
- The numbers: at 25% of the history the plain models reach must-not-miss recall of 0.8710 and 0.9198 (below the 0.95 target), and every masked-trained model reaches 0.998 or more `[TEST]`.

**Self-check.** Why is "not asked" different from "denied"? What does masked training teach a model? Why is the saving the training and not the graph?

**Read.** Notes §2.2, §3.6, §4.5. `src/ml/features.py`, `src/ml/evidence_masks.py`. Reference: NeuMiss, on supervised learning with missing values [lemorvan2020].

### A4. The transformer, and why we compared three models

**In our project.** A small FT-Transformer is the configured ranker, with logistic regression and XGBoost as comparators. It has 225,645 parameters and runs as a NumPy forward pass in about 1.4 ms.

**Study.**
- What each model family **is**, in one sentence (a weighted sum; many small trees; attention over tokens).
- **Attention** at concept level: each token takes a weighted mix of the others.
- Why we compare **several** models: so a claim holds against the strong ones, not a weak one.
- The honest result: the transformer **beats logistic regression** trained the same way and is **level with XGBoost**.
- The **safety floor**: it replaced logistic regression only after passing a rule fixed before training.

**Self-check.** Explain attention in two sentences. Did deep learning win? What is the safety floor?

**Read.** Notes §3.7. `src/ml/deep.py`. Reference: Gorishniy et al. on deep models for tabular data [gorishniy2021].

### A5. The knowledge graph and circularity

**In our project.** A graph of 14 conditions and their findings (129 nodes, 321 edges, every edge with its source). It explains the ranking and covers aortic dissection, which the model has never seen. Its score on DDXPlus is **circular**.

**Study.**
- **Nodes, edges and provenance** (each edge records which source stated it).
- The **crosswalk**: one vocabulary for the clinician's form and the rules, another for DDXPlus.
- **Circularity (R-12)**: the graph is built from the knowledge base that generated the patients, so its score on them is not skill.
- Why aortic dissection is the proof of value: only the graph and the rules can rank it (golden case GC-003).

**Self-check.** What is circularity, with an analogy? What does the graph add if not accuracy? Why was BODHI-S not the backbone (31% against a 60% gate)?

**Read.** Notes §3.4, §3.5, §2.7. `src/medical_kg/`. `docs/10`.

### A6. Fusion, and why it adds nothing measurable

**In our project.** The model's probabilities and the graph's score are combined by a logarithmic opinion pool with the graph weighted 0.05.

**Study.**
- The idea of **combining two experts' probabilities** by a weighted geometric mean.
- The rules that make it safe: floor the model at 0.01; a condition the model cannot score takes the graph's posterior.
- The result, and why: the objective is flat because the model already saturates on DDXPlus.

**Self-check.** What is α and who chose it? Why is the finding a negative one worth reporting?

**Read.** Notes §3.9. `src/fusion/pool.py`. Reference: Genest and Zidek on combining probability distributions [genest1986].

### A7. Red flags and the safety layer

**In our project.** One rule per must-not-miss condition, each after a published pattern; flagged conditions come first; a safety layer runs last on every result.

**Study.**
- The three published patterns: **ADD-RS** (aortic dissection), **Wells** (pulmonary embolism), **Braunwald** (unstable angina).
- **Alert fatigue**, and how to measure over-firing correctly (on patients **without** a must-not-miss condition).
- The honest numbers: sensitivity 0.8285 at full evidence, 0.1369 at 25%, against a 0.95 target. Do not loosen a rule to chase it.
- What the safety layer enforces: the disclaimer on every result, flags first, no treatment advice, every failure named.
- The cost of flags-first: lower top-1.

**Self-check.** Why are the rules independent of the model? Why do they collapse at 25%? Why does the full system have lower top-1 than the transformer alone?

**Read.** Notes §3.10. `src/reasoning/red_flags.py`, `safety.py`. References: [hiratzka2010], [rogers2011], [braunwald1989], [ancker2017].

### A8. The metrics and confidence intervals

**In our project.** Top-1, top-3, MRR, must-not-miss recall@3 (headline), the dangerous false-negative rate, red-flag sensitivity, ECE. Every figure has a 95% bootstrap interval.

**Study.**
- Compute **top-k** and **MRR** by hand on ten patients (notes §4.1 has the example).
- **Must-not-miss recall@3** and the **dangerous false-negative rate** (outside the top 5).
- What a **bootstrap interval** is and how it is made.
- Why we never report a number without its interval, its evidence level and its split.

**Self-check.** Compute MRR for ranks 1, 2, 4. What does [0.9980, 0.9991] mean? Why report several metrics?

**Read.** Notes §4.1, §4.4. `src/eval/metrics.py`.

### A9. Pre-registration, the freeze and the test split opened once

**In our project.** The protocol was frozen on 2026-09-17, before any model was trained. Code and configuration were frozen on 2026-11-09, and a software gate opened the test split once.

**Study.**
- What **pre-registration** protects against (choosing the story after seeing the results).
- The **amendment log**: the protocol changed only through dated, disclosed amendments.
- The **freeze gate**: tag as ancestor, no changed code, clean tree, mask digests reproduced, one opening recorded.
- Why the verdicts matching validation row for row is the point.

**Self-check.** How do you know the test set was not tuned on? What would a second opening need?

**Read.** Notes §3.18, §4.2, §4.3. `docs/05`, `src/eval/freeze.py`, `docs/08` (EXP-012).

### A10. Limits, the closed world and honest claims

**In our project.** Six of eight hypotheses were not supported. We state the limits with every number.

**Study.**
- The limits (notes §6.5): synthetic patients; closed world; circular graph; random masks are not history-taking; near-certain scores on hand-written cases; no clinical validation; evidence relevance never judged.
- The **sentences to avoid** (notes §6.4).
- Where the dashboard stands: the page does not currently draw the disclaimer; every result, the API and the console demo do. Be able to say so exactly.

**Self-check.** Give five limits in thirty seconds. Which claim about the graph is safe, and which is not? Where is the disclaimer?

**Read.** Notes §6.4, §6.5, §2.9.

---

# Tier B: models and mechanisms in depth

## B-ML. Data and machine learning (owner: P2)

### B1. Logistic regression

**In our project.** The simplest serious comparator (B1-LR). Well calibrated, a strong backup, and the model the transformer must not be worse than.

**Study.** A weighted sum of inputs turned into probabilities by a **softmax**; coefficients as weights; why it is fast and calibrated; its limits (no interactions unless supplied).

**Self-check.** Why did plain logistic regression survive better than plain XGBoost at 25% (0.9198 against 0.8710)?

**Read.** Notes §3.7. `src/ml/baselines.py`. scikit-learn's user guide on logistic regression.

### B2. XGBoost and decision trees

**In our project.** A strong comparator (B1-XGB): many small decision trees built in sequence, each correcting the last. Given no evidence at all, the plain version answered atrial fibrillation with probability 1.000.

**Study.** A **decision tree**; **boosting**; why trees are strong on tables; sparse input (`CSR`) versus dense (absent entries read as missing, zeros read as values).

**Self-check.** Why did XGBoost fail on short histories? What is the sparse-versus-dense trap?

**Read.** Notes §3.6, §3.7. `src/ml/baselines.py`.

### B3. Training a neural network

**In our project.** The transformer trains with a **cross-entropy** loss and the **AdamW** optimiser (learning rate 1e-4, weight decay 1e-5), **dropout**, and **early stopping** with a patience of 5, on a Kaggle GPU. Nothing is tuned beyond early stopping (rule T-6).

**Study.**
- The **loss function** (cross-entropy: how surprised the model is by the true answer).
- **Gradient descent** and what an optimiser does.
- **Regularisation**: dropout, weight decay.
- **Early stopping** on a held-out slice.
- **Random seeds**: why we train five and report all.

**Self-check.** What does early stopping protect against? Why report five seeds?

**Read.** Notes §3.7. `src/ml/deep.py` (training settings). Reference: decoupled weight decay (AdamW) [loshchilov2019].

### B4. Embeddings, attention and the transformer in detail

**In our project.** One token per question (84), each the sum of its answers' embeddings plus an asked / not-asked embedding; plus age, sex and a [CLS] token. Width 96, 2 blocks, 4 heads, a ReGLU feed-forward layer.

**Study.**
- An **embedding**: a learned vector for a discrete item.
- **Self-attention**: queries, keys and values; a weighted mix over all tokens; **multi-head** means several mixes in parallel.
- The **[CLS]** token as a summary; **LayerNorm**; a **feed-forward** layer with a gated activation (**ReGLU**).
- Why the FT-Transformer treats each column as a token.

**Self-check.** What does each attention head compute? Why a [CLS] token? How many tokens does our input have?

**Read.** Notes §3.7. `src/ml/deep.py`. References: [gorishniy2021]; gated feed-forward variants [shazeer2020]. General resource: Jay Alammar's "The Illustrated Transformer".

### B5. Feature encoding and sparse matrices

**In our project.** 607 columns from the release files (691 with the "asked" channel): binary, one-hot, ordinal with an "answered" flag, NA explicit. Only 179 columns are ever non-zero in validation, so a sparse matrix is used. The encoder has a **fingerprint** and a model refuses rows encoded any other way.

**Study.** **One-hot** encoding; **ordinal** encoding; **sparse matrices** (CSR); why an encoder's column order must be fixed; why a fingerprint prevents silent mismatches.

**Self-check.** Why is an ordinal not one-hot? What does the fingerprint prevent?

**Read.** Notes §3.6. `src/ml/features.py`, `docs/03` §2.2.

### B6. Missing data and augmentation by masking

**In our project.** The repair for risk R-18. Masks drop whole questions at random, seeded from the patient id, nested across levels (a 25% history lies inside its 50% one). The same masks are used for evaluation, with digests recorded before scoring.

**Study.** Missing completely at random, at random, **not at random**; **data augmentation**; why evaluation masks must be fixed and reproducible; the limit (random masks are not history-taking).

**Self-check.** Why must the evaluation masks be drawn once? What is a digest for?

**Read.** Notes §3.6, §4.3. `src/ml/evidence_masks.py`.

### B7. The safety floor and non-inferiority

**In our project.** Decision D-13: the transformer may replace logistic regression only if it meets the safety targets at 100% and 25%, is **non-inferior** to the logistic regression trained like it (paired lower bound above −0.005 on must-not-miss recall@3 and on MRR), and passes the golden cases. It passed at all five seeds.

**Study.** **Superiority versus non-inferiority** testing; what a **margin** is; why the margin and rule were fixed before training; paired comparison.

**Self-check.** Why non-inferiority and not "better"? What would have happened if it had failed?

**Read.** Notes §3.7. `src/eval/safety_floor.py`.

### B8. Running a trained network in NumPy

**In our project.** Training needs PyTorch and a GPU; using the result needs matrix multiplication. A NumPy forward pass runs on the laptop with nothing to install. A parity test checks it matches PyTorch.

**Study.** What a **forward pass** is; **vectorisation** and BLAS; why non-contiguous views can be 100 times slower; weights stored as **JSON** with a SHA-256 hash.

**Self-check.** Why NumPy and not PyTorch on the laptop? How do you know the two give the same answer?

**Read.** Notes §3.7, §4.9. `src/ml/deep.py`, `tests/test_deep.py`.

## B-KG. Knowledge graph and graph reasoning (owner: P1)

### B9. Graphs, property graphs and provenance

**In our project.** A multigraph of 129 nodes and 321 edges. Every edge carries a `source` (`ddxplus`, `bodhi_s`, `hand_authored`); a fact two sources state counts once; subsets can be built for ablations.

**Study.** Nodes, edges, **typed relations**, **multigraphs**, **provenance**, subgraph filtering.

**Self-check.** Why keep a source on every edge? How does that support the circularity disclosure?

**Read.** Notes §3.4. `src/medical_kg/cardiac_kg.py`. Reference on building health knowledge graphs [rotmensch2017], [chandak2023].

### B10. Graph databases: Neo4j and NetworkX

**In our project.** Neo4j AuraDB Free holds the cloud copy; NetworkX is the identical local fallback. The graph is read once at start-up and scored in memory, so both answer identically. A paused Aura instance triggers the fallback and is reported.

**Study.** What a **graph database** is for; **property graph** model; a Python graph library (NetworkX); **fallback** design; Aura's pause rule (72 hours).

**Self-check.** What happens if Neo4j is paused? How is "identical answers" guaranteed?

**Read.** Notes §3.3, §3.4. `src/medical_kg/neo4j_store.py`, `networkx_store.py`. Neo4j GraphAcademy (free courses).

### B11. Vocabularies, the crosswalk, SKOS, SNOMED and ICD-10

**In our project.** 67 hand-authored concepts (`SYM:*`, `RF:*`) are mapped to DDXPlus answers with SKOS relations: exact, close, broader, narrower, related, each allowing only the sound inferences. DDXPlus identifies conditions by ICD-10, BODHI-S by SNOMED.

**Study.** What an **ontology** or controlled vocabulary is; **SNOMED CT** and **ICD-10** at concept level; the **SKOS** mapping relations and what each lets you infer.

**Self-check.** Why does a "broader" match not imply its narrower concept? Why does a test fail when a concept lacks a crosswalk entry?

**Read.** Notes §3.4. `src/medical_kg/crosswalk.py`, `docs/02` §5.2. W3C SKOS Reference.

### B12. Bayes' theorem and naive Bayes scoring

**In our project.** The graph's score is a naive-Bayes log-likelihood over the graph: a sum of per-finding evidence, with "not mentioned" counting for nothing and a denial counting against.

**Study.** **Conditional probability**; **Bayes' theorem**; the **independence** assumption and why it is "naive"; **log-likelihood** and why sums are used; the "answers imply their questions" closure; the two blind spots (stable versus unstable angina tie; a lone answer cannot discriminate).

**Self-check.** Work a two-condition example by hand. Why logarithms? Which two things can the graph not do?

**Read.** Notes §3.5. `src/medical_kg/scoring.py`. A good general source: *Think Bayes* by Allen Downey.

### B13. From a clinician's concepts to model tokens

**In our project.** Two hand-curated tables choose one representative DDXPlus answer per concept; denials never become tokens but can mark a question as asked. The mapping has no ground truth (R-17). The A-10 story: the "jaw" answer belongs only to pulmonary oedema in DDXPlus, so it was moved to "under the jaw".

**Study.** The **interface problem** between a human vocabulary and a dataset's codes; why a clinically sensible mapping can be wrong for the data; round-trip tests.

**Self-check.** Tell the A-10 story in one minute. Why can this mapping not be tested against a truth?

**Read.** Notes §3.8. `src/ml/case_tokens.py`, `src/ml/reasons.py`.

## B-SAFE. Safety, fusion, evidence and explanation (owner: P3)

### B14. Opinion pooling

**Study.** A **linear pool** (average) versus a **logarithmic pool** (weighted geometric mean); how a near-zero opinion can dominate; why we floor the model at 0.01.

**Self-check.** Why a logarithmic pool for a naive-Bayes graph score?

**Read.** Notes §3.9. `src/fusion/pool.py`, `docs/02` §6. Reference: [genest1986], with the product-of-experts view in [hinton2002].

### B15. Clinical decision rules and alert fatigue

**Study.** How a **clinical decision rule** is built and validated; **ADD-RS** (high-risk conditions, pain features, exam features); **Wells** (a symptom plus a risk factor); **Braunwald** (rest pain, crescendo pattern); **IRAD** (the registry behind the dissection frequencies); precision versus sensitivity of a flag; alert fatigue.

**Self-check.** Why one rule per condition? What did EXP-014 find, and what fixed it (59% flagged, then 8% for dissection)?

**Read.** Notes §3.10. `src/reasoning/red_flags.py`, `docs/04`, `docs/08` (EXP-008, EXP-014). References: [hiratzka2010], [rogers2011], [hagan2000], [evangelista2016], [braunwald1989], [ancker2017]. The Wells criteria's original citation could not be verified by the project, so read a guideline summary instead.

### B16. Calibration

**In our project.** The raw scores are already well calibrated on DDXPlus. A fused-score calibrator (temperature scaling) was fitted and **not deployed**, because on short hand-written cases any calibrator leaves the model near-certain. So the dashboard shows ranks.

**Study.** **Calibration**; **ECE** and **Brier score**; a **reliability diagram**; **Platt scaling**, **isotonic regression**, **temperature scaling**; why a calibrator fitted at full evidence over-sharpens short histories; why you judge a method at every level.

**Self-check.** What does an ECE of 0.0398 mean? Why not show probabilities?

**Read.** Notes §3.11. `src/fusion/calibration.py`, `docs/08` (EXP-007). References: [guo2017], [zadrozny2002], [brier1950]; Platt 1999 (cited in `docs/18`). scikit-learn's guide on probability calibration.

### B17. Explainability by occlusion

**Study.** **Perturbation-based explanation**: remove one input, rescore, read the change; its weakness (findings that matter only together look weak individually); how it differs from **SHAP** (Shapley values: a fair share of the credit across all subsets), which we planned and did not build.

**Self-check.** What did occlusion find that testing missed (A-10)? Why does the dashboard say "direction and order only"?

**Read.** Notes §3.12. `src/ml/reasons.py`. Reference: [lundberg2017] for SHAP.

### B18. Entropy, information gain and the tests table

**Study.** **Entropy** as uncertainty; **expected information gain** of a question; why we rank unrecorded findings by it; the cited **investigations** table (ESC and ACC/AHA guidelines), "consider" wording, investigations only.

**Self-check.** For GC-001, which questions rank first and why? Why is the model not consulted?

**Read.** Notes §3.13. `src/reasoning/next_questions.py`, `investigations.py`. Note that this block is in the console demo and API, not on the dashboard page.

### B19. Retrieval: BM25, embeddings, reciprocal rank fusion

**In our project.** 2,067 PubMed Central articles, 26,190 passages. BM25 plus a dense search over precomputed vectors, merged by reciprocal rank fusion (k = 60). Diagnosis only; evidence never ranks; relevance never judged.

**Study.** **Term frequency and inverse document frequency**; **BM25** (our own NumPy implementation of Okapi BM25); a sentence **embedding** and similarity search; **reciprocal rank fusion** (sum of 1 ÷ (60 + rank)); text **screening** for treatment language; the E-utilities API.

**Self-check.** Why combine keyword and meaning search? What are the two stated limits (unjudged relevance; a poor query-vector stand-in, median overlap 0.40)?

**Read.** Notes §3.14. `src/rag/`. General resource: Manning, Raghavan and Schütze, *Introduction to Information Retrieval* (free online).

### B20. Language models, hallucination, retrieval-augmented generation, guardrails

**In our project.** A grounded Llama 3.1 8B explainer was built and run. 74.1% of its claims were unsupported (bar: under 20%), so the template stays. Guardrails stopped all 50 answers.

**Study.** What an **LLM** is and **temperature**; **hallucination**; **retrieval-augmented generation**; a **guardrail**; a **pre-registered checkpoint**; why a lexical claim check fails correct paraphrases; how to read the four-arm table (B3, B3r, B4, A0+LLM).

**Self-check.** Why did you not ship the LLM? What does the 0.741 measure, and what does it not?

**Read.** Notes §3.15. `src/llm/`, `src/reasoning/guardrails.py`, `docs/08` (EXP-009/010). References: [lewis2020], [ji2023], [pal2023].

## B-PLAT. Platform, evaluation and integration (owner: P4)

### B21. Evaluation statistics in depth

**Study.** **Bootstrap** (1,000 resamples, seed 42); **McNemar's test** on paired top-3 correctness; a **paired bootstrap** for MRR differences; **non-inferiority**; why **five seeds**; the rule that a hypothesis passes only if every comparison passes; why on the test split a significant win needs the comparator to miss at least six cases.

**Self-check.** Why is pairing more powerful? Why could H1 and H2 not be won at 100%?

**Read.** Notes §4.4. `src/eval/metrics.py`, `docs/05`.

### B22. Software architecture: interfaces, contracts, degradation

**Study.** **Interfaces** and **stubs**; the **walking skeleton**; **ports and adapters**; **typed contracts** (Pydantic); **dependency injection** through configuration; **graceful degradation** and `degraded_components`; why safety is not downstream of the model.

**Self-check.** What is the benefit of stubs in week 1? What happens if the model file is missing?

**Read.** Notes §3.3. `src/contracts.py`, `src/pipeline.py`, `docs/02`.

### B23. Testing and continuous integration

**Study.** **Unit**, **integration**, **golden (regression)** and **invariant** tests; running red flags on and off; tests that skip without data; **CI** with GitHub Actions and a throwaway Neo4j container; pinned lint and format versions in one file.

**Self-check.** Why are golden cases run with red flags off as well? What does "fix the component, never the expectation" protect?

**Read.** Notes §3.18. `tests/`, `.github/workflows/`, `requirements-dev.txt`.

### B24. Reproducibility: seeds, digests, hashes, fingerprints

**Study.** Fixed **seeds**; **digests** of the masks, checked before scoring; **SHA-256** hashes of weights; the encoder's **fingerprint**; pinned dataset revisions; why the rehearsal reproduced 1,944 of 1,944 earlier figures.

**Self-check.** What does the scoring script do if a digest does not match?

**Read.** Notes §3.18. `scripts/check_rehearsal.py`, `src/eval/freeze.py`.

### B25. Web and API: Streamlit, FastAPI, REST, caching, latency

**Study.** Streamlit's **re-run model** and `session_state`; `st.cache_resource`; **REST** and JSON; FastAPI with Pydantic validation and its automatic `/docs`; **latency percentiles** (p50, p95, p99); localhost-only serving.

**Self-check.** Why does the dashboard re-rank without a button? What does p95 mean?

**Read.** Notes §2.0, §2.6, §3.17. `app/streamlit_app.py`, `app/view.py`, `src/api/app.py`. The Streamlit and FastAPI documentation.

### B26. Version control and working method

**Study.** **Branches, pull requests, tags, worktrees**; milestone tags (`v0.1-prototype`, `v0.2-prototype`, `v0.9-freeze`); the **status file** with a **write-ahead** marker; the experiment log, risk register and decision log; **no attribution lines** and "records name people" rules.

**Self-check.** What does the write-ahead marker make possible? What does `v0.9-freeze` fix?

**Read.** Notes §3.18. `PROGRESS.md`, `docs/06`, `docs/07`, `docs/08`. The Pro Git book.

---

# Tier C: topics around the project

### C1. Fundamentals: probability, loss, gradient descent, overfitting
Review **probability** (conditional, independence), the idea of a **loss function**, **gradient descent**, and **overfitting versus underfitting**. They underlie every model here. *Self-check:* explain overfitting and how our splits guard against it. *Resource:* the 3Blue1Brown neural-network series; StatQuest videos on logistic regression and naive Bayes.

### C2. Class imbalance and data leakage
Our biggest class is 2.70 times the smallest, so no class is too rare to learn. **Leakage** is information in the input that gives away the label: we never derive "asked" from DDXPlus's default answers, because they depend on the condition. *Self-check:* give one leakage risk we avoided. *Read:* notes §3.2, §3.6.

### C3. Medical statistics words
**Sensitivity** (recall): of the sick, the share detected. **Specificity**: of the healthy, the share cleared. **Precision**: of those flagged, the share truly sick. Red-flag **sensitivity** and **precision** are ours; know both. *Self-check:* what is the difference between precision and sensitivity for a red flag? *Read:* notes §3.10, §4.1.

### C4. ROC, AUC and why we did not use them
Judges often ask about **ROC curves** and **AUC**. They suit two-class decisions with a threshold. Our task is a **ranking over 14 conditions**, so we used top-k, MRR and recall@3. We also compute F1 per condition. *Self-check:* why is top-3 recall a better fit than AUC for a differential? *Read:* notes §4.1.

### C5. Cosine similarity and vector search
Two embeddings are similar when the **angle** between them is small (**cosine similarity**). Our dense search is an exact product over precomputed vectors in NumPy (no approximate index at this size). *Self-check:* why compare the query vector to the full-sentence embedding (mean cosine 0.963)? *Read:* notes §3.14.

### C6. Hashing and safe model storage
A **hash** (SHA-256) is a fingerprint of a file; we check it for weights and for the retrieval bundle. We store models as **JSON, never pickles**, because loading a pickle can execute code. *Self-check:* why JSON? *Read:* notes §3.7.

### C7. GPUs, notebooks and where jobs run
Training runs on a **Kaggle** GPU notebook that keeps running with the browser closed; the laptop CPU does inference and short jobs; the laptop GPU is for short tests only and only with the owner's yes. *Self-check:* why train in the cloud and infer on the laptop? *Read:* notes §3.18, `docs/11`.

### C8. Creative Commons and licence compliance
**CC-BY** requires credit; **CC-BY-NC** forbids commercial use. DDXPlus is CC-BY-4.0; BODHI-S CC-BY-NC-4.0; the embedding model CC-BY-NC-2.0; Synthea Apache-2.0; 844 of 2,067 corpus articles carry a non-commercial term. So the project is non-commercial and **credit must be given somewhere** (the dashboard no longer shows the credits box). *Self-check:* can we use this commercially? Where do we credit Eka Care? *Read:* notes §3.2, §2.9.

### C9. Synthetic patient generators: Synthea
**Synthea** simulates whole synthetic patient histories (Apache-2.0). We generated 1,359 patients and built a per-patient graph, **display only**. *Self-check:* why is it never an input? *Read:* notes §3.16. Reference: [walonoski2018].

### C10. Ethics, fairness and "decision support versus diagnosis"
Synthetic demographics make near-equal results by sex or age **meaningless as evidence of fairness**. Decision support presents information for a clinician who decides; a diagnosis tool decides. We claim **no** regulatory review. *Self-check:* why can we not claim fairness? What is our line between support and diagnosis? *Read:* notes §6.5.

### C11. What we did not do, and why
Be ready to say, without apologising: **no ROC/AUC** (ranking task); **no SHAP** (occlusion built instead); **no knowledge-graph embeddings** and **no ECG extension** (stretch goals, not pursued); **no calibrated probabilities shown** (R-17); **no relevance judging** (no time); **no age breakdown on the test split** (it would need a second opening); **no real patient data**. *Read:* notes §4.8, `docs/18` §19.

---

# A study plan

**Seven days, about two hours a day.** Adjust to the time you have; the order matters more than the pace.

| Day | Topics | Output |
|---|---|---|
| 1 | A1, A2, C3, the medical primer (`docs/09` §1.2) | You can name the 14 conditions, the eight must-not-miss, and explain the data in two minutes |
| 2 | A3, B5, B6, C1, C2 | You can explain "not asked ≠ denied" and masked training with the AF example |
| 3 | A4, B1 to B4, B7, B8 | You can explain the three models and attention, and the safety floor |
| 4 | A5, A6, B9 to B14 | You can explain the graph, circularity, naive Bayes, the crosswalk and fusion |
| 5 | A7, B15 to B18, C10 | You can explain red flags, calibration, occlusion and why the page shows ranks |
| 6 | A8, A9, B19 to B21, B24 | You can explain the metrics, the bootstrap, retrieval and the freeze |
| 7 | A10, B22 to B26, C4 to C11, then a mock questioning with notes §5 | You can answer 40 of the 49 questions without the page |

**Deep dive by owner** (after the common days):

| Owner | Study next, in this order | Be ready to demo or show |
|---|---|---|
| **P1: graph and reasoning** | B9 to B13, B18, C9 | GC-003: the graph's reasoning for aortic dissection; the crosswalk file; the A-10 story |
| **P2: data and ML** | B1 to B8, B16, B17, C2 | The 25% table; the AF failure; the transformer's shape; the NumPy parity test |
| **P3: safety, fusion, evidence** | B14 to B20, C8 | A red-flag banner and its rule; the evidence block; the LLM trial table |
| **P4: platform and evaluation** | B21 to B26, C4 | The golden tests on and off; the freeze gate; the latency script; the PDF of results |

---

# Twenty things to explain in thirty seconds

Test yourself aloud. If you stumble, go back to the topic in brackets.

1. What problem does Nightingale solve? (A1)
2. What is a differential diagnosis? (A1)
3. Why is must-not-miss recall the headline? (A1, A8)
4. Why is the data synthetic, and what does that limit? (A2)
5. Why does every model score about 99.9% on full histories? (A2)
6. What is the difference between "denied" and "not asked"? (A3)
7. What bug did we find in XGBoost, and how did we fix it? (A3, B2)
8. What is masked training? (A3, B6)
9. What is attention? (A4, B4)
10. Did deep learning win? (A4, B7)
11. What is circularity? (A5)
12. What does the graph add, if not accuracy? (A5)
13. What is a logarithmic opinion pool? (A6, B14)
14. Why are the red flags independent of the model? (A7)
15. Why does the full system have lower top-1 than the transformer alone? (A7)
16. What is a bootstrap interval? (A8)
17. Why was the test split opened once? (A9)
18. Why is there no probability on screen? (B16)
19. Why is there no language-model explanation? (B20)
20. Where is the disclaimer, honestly? (A10)

---

# Reading list

**Verified by the project** (looked up in Crossref or arXiv on 2026-11-11 unless noted). Keys match those used above.

| Key | Reference | For topic |
|---|---|---|
| tchango2022 | A. Fansi Tchango et al., "DDXPlus: A new dataset for automatic medical diagnosis," NeurIPS 2022 Datasets and Benchmarks | A2 |
| gorishniy2021 | Y. Gorishniy et al., "Revisiting deep learning models for tabular data," NeurIPS 2021, arXiv:2106.11959 | A4, B4 |
| shazeer2020 | N. Shazeer, "GLU variants improve transformer," 2020, arXiv:2002.05202 | B4 |
| loshchilov2019 | I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," ICLR 2019, arXiv:1711.05101 | B3 |
| lemorvan2020 | M. Le Morvan et al., "NeuMiss networks: differentiable programming for supervised learning with missing values," NeurIPS 2020, arXiv:2007.01627 | A3, B6 |
| genest1986 | C. Genest and J. V. Zidek, "Combining probability distributions: a critique and an annotated bibliography," *Statistical Science* 1(1), 1986 | A6, B14 |
| hinton2002 | G. E. Hinton, "Training products of experts by minimizing contrastive divergence," *Neural Computation* 14(8), 2002 | B14 |
| guo2017 | C. Guo et al., "On calibration of modern neural networks," ICML 2017, arXiv:1706.04599 | B16 |
| zadrozny2002 | B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," KDD 2002 | B16 |
| brier1950 | G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review* 78(1), 1950 | B16 |
| lundberg2017 | S. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," NIPS 2017, arXiv:1705.07874 | B17 |
| hiratzka2010 | L. F. Hiratzka et al., 2010 guidelines for thoracic aortic disease, *Circulation* 121(13) | A7, B15 |
| rogers2011 | A. M. Rogers et al., "Sensitivity of the Aortic Dissection Detection Risk Score…," *Circulation* 123(20), 2011 | A7, B15 |
| hagan2000 | P. G. Hagan et al., "The International Registry of Acute Aortic Dissection (IRAD)," *JAMA* 283(7), 2000 | B15 |
| evangelista2016 | A. Evangelista et al., "Insights from the International Registry of Acute Aortic Dissection," *Glob Cardiol Sci Pract* 2016 | B15 |
| braunwald1989 | E. Braunwald, "Unstable angina: a classification," *Circulation* 80(2), 1989 | A7, B15 |
| gulati2021 | M. Gulati et al., 2021 AHA/ACC guideline for the evaluation and diagnosis of chest pain, *Circulation* 144(22) | A1 |
| ancker2017 | J. S. Ancker et al., "Effects of workload, work complexity, and repeated alerts on alert fatigue in a clinical decision support system," *BMC Med Inform Decis Mak* 17, 2017 | A7, B15 |
| lewis2020 | P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," NeurIPS 2020, arXiv:2005.11401 | B20 |
| ji2023 | Z. Ji et al., "Survey of hallucination in natural language generation," *ACM Computing Surveys* 55(12), 2023 | B20 |
| pal2023 | A. Pal et al., "Med-HALT: medical domain hallucination test for large language models," 2023, arXiv:2307.15343 | B20 |
| rotmensch2017 | M. Rotmensch et al., "Learning a health knowledge graph from electronic medical records," *Sci Rep* 7, 2017 | B9 |
| chandak2023 | P. Chandak, K. Huang, M. Zitnik, "Building a knowledge graph to enable precision medicine," *Sci Data* 10, 2023 | B9 |
| walonoski2018 | J. Walonoski et al., "Synthea: an approach, method, and software mechanism for generating synthetic patients and the synthetic electronic health care record," *JAMIA* 25(3), 2018 | C9 |

**Not verified by the project.** The Wells criteria's original citation: Crossref listed a different first author than expected, so the repository kept it as "citation needed". Read a current guideline summary instead (the pulmonary-embolism guideline is cited in `src/reasoning/investigations.py`). Platt 1999 is cited in `docs/18`.

**General learning resources (from general knowledge, not verified by the project; check before relying on them).** Jay Alammar, "The Illustrated Transformer"; the 3Blue1Brown neural-network video series; StatQuest videos on logistic regression, naive Bayes and the bootstrap; Allen Downey, *Think Bayes*; Manning, Raghavan and Schütze, *Introduction to Information Retrieval*; the scikit-learn user guide (logistic regression, probability calibration); the Streamlit and FastAPI documentation; the Neo4j GraphAcademy courses; the Pro Git book; the W3C SKOS Reference.

**The project's own records to read, in this order.** The notes (`docs/20`), then `docs/15` (the demo guide), `docs/18` (the full report), `docs/05` (the frozen protocol), `docs/08` (every experiment), `docs/07` (the risks), `docs/09` (the prerequisites guide) and `docs/19` (who owns what).

---

*If a number in this guide ever disagrees with `docs/08`, `docs/08` is right: it is the single record of every figure.*
