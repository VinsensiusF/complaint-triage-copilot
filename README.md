# Complaint Triage Copilot

**Text AI that routes, researches and drafts replies to bank customer complaints, and an LLM judge that was tested against human labels instead of being trusted.**

Built on 19,533 real complaints from the U.S. CFPB Consumer Complaint Database · IE University, MSc Computer Science & Business Technology · *Introduction to AI & Machine Learning* term project, Nov 2026

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LogReg-F7931E?logo=scikitlearn&logoColor=white)
![gensim](https://img.shields.io/badge/gensim-Word2Vec%20%7C%20LDA-4B8BBE)
![FAISS](https://img.shields.io/badge/FAISS-vector%20search-0467DF)
![Sentence--BERT](https://img.shields.io/badge/Sentence--BERT-MiniLM--L6--v2-FFD21E?logo=huggingface&logoColor=black)
![OpenAI](https://img.shields.io/badge/LLM-gpt--5.4--nano%20%2F%20mini-412991?logo=openai&logoColor=white)

---

## TL;DR

| What | Result |
|---|---|
| **Routing** to 1 of 6 product teams | **85.8% accuracy**, macro-F1 0.85 (majority baseline: 25.4%) |
| **Safe automation** (route only confident cases) | **88% of complaints auto-routed at 90.6% accuracy**; 12% go to a person |
| **Retrieval** of similar past cases (RAG) | Same exact issue found **8.7× more often than chance** (P@5 0.38 vs 0.044) |
| **Draft replies** (blind human review) | **81%** of 102 drafts sendable after light edits; **78%** of 54 fresh ones |
| **LLM judge**, first version | Passed 98% of drafts, caught **0 of 12** bad ones on fresh data (κ ≈ 0, chance level) |
| **LLM judge**, rubric-based rebuild | Caught **5 of 12** bad drafts while passing 86% of good ones (κ 0.28) |

The most important finding is the last two rows: **an LLM judge that looks fine on accuracy (76%) can be a rubber stamp.** We only found out because we labelled drafts blind and measured recall on bad drafts and Cohen's kappa.

---

## The problem

In July 2026 alone, the CFPB received **672,036 complaints**, and companies must give a first response within **15 days**. Today every complaint goes through four manual steps: **read → route → research → reply**. A wrong routing guess bounces the case between teams while the deadline runs.

**Question:** which of these steps can text AI take over *safely*, so handlers spend their time on judgment instead of sorting?

## The solution

![Copilot pipeline](assets/pipeline.png)

```mermaid
flowchart LR
    C[New complaint] --> R[1 · Route<br/>TF-IDF + LogReg]
    R -->|confidence ≥ 0.55| T[Team queue]
    R -->|confidence < 0.55| H1[Human routes]
    C --> V[2 · Retrieve<br/>Sentence-BERT + FAISS<br/>top-3 similar cases]
    V --> D[3 · Draft<br/>gpt-5.4-nano<br/>issue · urgency · reply]
    D --> J[4 · Check<br/>gpt-5.4-mini judge<br/>5 failure checks + fixed rule]
    J --> A[5 · Approve<br/>a person edits, sends or rejects]
    ALL[(All complaints)] --> L[LDA topic modeling<br/>15 themes for managers]
```

| Step | Input → output | Method |
|---|---|---|
| 1 · Route | complaint → team + confidence | TF-IDF (1–2 grams, 50k features) + logistic regression; Word2Vec + LogReg tested as alternative |
| 2 · Retrieve | complaint → 3 most similar past cases | `all-MiniLM-L6-v2` embeddings + FAISS cosine search over 18,000 training complaints |
| 3 · Draft | complaint + cases → issue tag, urgency, reply | `gpt-5.4-nano`, grounded only in the complaint and retrieved cases, ≤ 120 words, no promises |
| 4 · Check | draft → pass / flag | `gpt-5.4-mini` judge: critique first, then 5 yes/no failure checks; **the pass/fail decision is a fixed rule in code, not the model** |
| 5 · Approve | draft + flag → sent or rejected | A human. The AI never sends anything on its own. |
| Themes | all complaints → 15 themes | LDA (gensim) on bigrams, *k* chosen by coherence (c_v) |

A different, larger model judges the drafts so the drafting model never grades its own output.

---

## Data

- **Source:** [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), official narratives archive. Public, free, anonymised by the CFPB.
- **Ground truth we didn't create:** consumers choose the `product` and `issue` themselves when filing, so every model is scored against independent labels.
- **Cleaning:** kept narratives of ≥ 30 words, masked `XXXX` redactions and `{$1,200.00}` amounts, removed **648 copy-pasted duplicates (6.8%)** so no template complaint leaks from train into test.
- **Split:** **18,000 train** (March–June + July, balanced at 3,000 per team) / **1,533 test** (July only, stratified, never seen in training). The test month is the most recent one, as in real use.
- **6 teams:** Bank account · Credit card · Debt collection · Money transfer · Mortgage · Vehicle loan.

---

## Results

### 1 · Routing: TF-IDF beats Word2Vec

![Routing results](assets/routing.png)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class (always guess the largest team) | 0.254 | 0.067 |
| Word2Vec (avg. word vectors) + LogReg | 0.817 | 0.812 |
| **TF-IDF + LogReg (chosen)** | **0.858** | **0.850** |

**Why TF-IDF wins:** teams are given away by a few telling words (*escrow*, *Zelle*, *repossession*). TF-IDF weights exactly those; averaging word vectors blurs them. Remaining errors sit between *Bank account* and *Money transfer*, where a Zelle problem legitimately fits both. LDA later showed those two teams share the same themes.

**Why stop at 18,000 complaints:** the learning curve flattens near 86% from about 10,000 examples; going from 9,000 to 18,000 added only 0.3 points. The remaining errors come from overlapping categories, which more data of the same kind does not fix.

### 2 · How much can be automated safely?

![Coverage vs accuracy](assets/auto_routing.png)

Route only when the classifier is confident. At a **0.55 confidence threshold**, the lowest that still meets a 90% accuracy target, **88% of complaints route automatically at 90.6% accuracy**. Management can pick a stricter threshold (e.g. 0.90 → ~50% routed, ~97% correct).

### 3 · Themes (LDA): what customers actually complain about

15 themes found without labels (*k* picked by peak coherence, c_v = 0.471). Topics align with customers' own issue labels **35× better than shuffled topics** (NMI 0.245 vs 0.007). Example insight for managers: **46% of mortgage complaints are about escrow.**

### 4 · Retrieval (RAG): similar past cases in milliseconds

![Retrieval example](assets/retrieval.png)

| Retriever | P@5 same product | P@5 same issue |
|---|---|---|
| Random | 0.170 | 0.044 |
| Word2Vec | 0.698 | 0.364 |
| **Sentence-BERT + FAISS** | **0.745** | **0.382** |

### 5 · Draft replies: labelled blind by humans

Our team labelled every draft pass/fail with a written rubric (*right problem, no invented facts or promises, sendable with light edits*), **without seeing the judge's verdict**.

- **81%** of 102 development drafts sendable · **78%** of 54 fresh drafts (labelled by a second team member)
- Failures were about **substance, never tone**: asking the customer to prove what the company should provide, wrong facts, or misreading the problem.
- LLM issue tags match the customer's own issue 42% of the time (kNN-vote baseline: 33%), so tags stay human-confirmed.

---

## The LLM judge: tested, failed, rebuilt, re-tested

Reading every draft doesn't scale, so we added an LLM-as-judge. **Then we tested it like any other classifier:** human labels are ground truth, the judge's verdicts are predictions.

![How we evaluate the LLM judge](assets/judge_evaluation_method.png)

**1 · The first judge was a rubber stamp.** It scored groundedness, relevance and tone 1–5. On the 102 development drafts it passed 98% and caught **1 of 19** drafts we rejected (κ = 0.06). It judged how well a draft was *written*, not whether it was *correct*.

**2 · Rebuilt from human review.** The rubric-based judge writes a short critique first, then answers five yes/no checks taken from the failures our reviewers actually found:

> main request addressed? · burden of proof shifted to the customer? · wrong or invented facts? · invented promises? · a real next step by the company?

A **fixed rule in code** decides: pass only if all scores ≥ 4 and no failure flag is raised. On the same 102 drafts: 9 of 19 bad drafts caught, κ 0.39, but that number is optimistic because the checks were designed from those drafts.

**3 · One honest final test.** 54 **new** drafts, labelled blind by a second team member, scored **once**:

![Fresh test](assets/judge_fresh_test.png)

| On 54 fresh drafts | First judge | Rubric-based judge |
|---|---|---|
| Bad drafts caught (recall on fails) | 0 / 12 | **5 / 12** |
| Good drafts passed | 98% | 86% |
| Cohen's κ | −0.04 | **0.28** |
| Accuracy (agreement with humans) | 76% | 76% |

**Same accuracy, completely different judges.** Accuracy alone would have hidden that the first judge caught nothing. That's why this project reports recall on bad drafts and kappa.

**Conclusion:** a flagged draft is bad 5 times out of 11, about twice the base rate, so the judge is a **warning light that tells handlers which drafts to read first, not a gatekeeper.** A person approves every reply.

### Experiments that didn't make the cut

Reported because negative results are results:

| Experiment | What happened |
|---|---|
| **Bank-specific prompt v2** (A/B, 18 complaints, only the system prompt differs) | Fixed the "outsider voice" problem (drafts like *"what you can reasonably ask PNC"*: 10/18 → 1/18), but judge pass rate fell from 94% to 72% and relevance from 4.56 to 4.11. Mixed result, so v1 stayed as the baseline. |
| **NLI fact-check** (`cross-encoder/nli-deberta-v3-base`) as a second check | Alone: κ 0.23 vs the judge's 0.60 on the held-out part. Judge AND NLI caught 8/9 bad drafts but passed only 30/43 good ones, too strict to be useful. |
| **Risk-score threshold** on the judge | Threshold chosen on part 1 of the labels and tested on part 2: added nothing over the rule alone. |
| **More extra training months** for the router | Helped small teams (Money transfer recall 0.63 → 0.77, Vehicle loan 0.80 → 0.92) but cost Bank account recall (0.86 → 0.76); overall accuracy flat (86.5% → 85.8%). |

---

## Recommendation

1. **Route confident complaints automatically** (88% at ~91% accuracy), the rest to a person.
2. **Use the research assistant for every complaint**: similar cases and themes for managers.
3. **Keep drafts human-approved** until the judge proves itself on real handler decisions.

**Adapting it to a real bank, cheapest first:** prompt (bank name, voice) → policy RAG (second FAISS index over the bank's policies) → the bank's own resolved cases and replies (same RAG code, new data) → fine-tuning only after thousands of approved replies. Mask personal data before any LLM call, and run an open-weight model on-premise where data rules require it.

---

## Limitations

- **Small human label sets:** 102 + 54 drafts, with only 19 + 12 bad ones to test the judge, so pass rates carry a margin of error of about ±6 points and the judge's recall much more. The fix is fresh labels from real bank handlers.
- **CFPB complainants aren't a bank's whole inbox:** they chose to go to the regulator and publish their story.
- **Same-family bias:** GPT models judge GPT drafts.
- **CFPB doesn't publish company replies**, so retrieved cases give context but not reusable answers. Whether retrieval improves draft quality hasn't been measured yet.
- **Issue tags lean toward frequent issues** (53% accurate on common issues, 31% on rare ones).

---

## Repository structure

```
complaint-triage-copilot/
├── README.md
├── requirements.txt
├── .env.example                      # OPENAI_API_KEY=...
├── assets/                           # images used in this README
├── docs/
│   └── Complaint_Triage_Copilot_slides.pdf
└── notebook/
    ├── complaint_triage_copilot.ipynb   # the whole pipeline, end to end
    ├── results.json                     # every headline number, exported by the notebook
    ├── human_test_set_labeled.csv       # 102 development drafts, human pass/fail labels
    ├── fresh_test_set_labeled.csv       # 54 fresh drafts, final test labels
    ├── llm_eval_results.csv             # drafts + judge scores + failure flags (102)
    ├── fresh_eval_results.csv           # both judges' verdicts on the 54 fresh drafts
    ├── prompt_ab_results.csv            # v1 vs v2 prompt A/B test
    └── data/
        ├── cfpb_complaints_sample.csv   # cleaned July 2026 sample (7,661 complaints)
        └── data_stats.json
```

## Run it

```bash
git clone https://github.com/<your-username>/complaint-triage-copilot.git
cd complaint-triage-copilot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your OpenAI key (optional, see below)
cd notebook && jupyter notebook complaint_triage_copilot.ipynb
```

- **Sections 1–5** (cleaning, routing, LDA, retrieval) run **without an API key**.
- **Section 6** (drafting and judging) needs an `OPENAI_API_KEY`; a full run costs a few cents. Groq's free tier is supported as an alternative (`LLM_PROVIDER = "groq"`).
- The extra training months are earlier monthly exports from the CFPB archive; see Section 2b of the notebook for the file list. Without them the notebook trains on July only.
- **LLM results are cached** in progress files under `notebook/data/` (`triage_progress_openai.csv`, `judge_progress_openai_rubric3.csv`, `fresh_test/`). With them, Section 6 reuses the exact drafts the human labels refer to; without them it generates new drafts, which no longer match the labels.
- Sentence-BERT uses CUDA or Apple Silicon (MPS) automatically, otherwise CPU.

---

## Team & my role

Group 6: **Vinsensius Ferdinando**, Issago Mosikare, Latiko Mulugeta Aga.

**My part:** I chose the topic and designed and built the full pipeline (data procurement and cleaning, routing, LDA, RAG, LLM drafting, the judge and its evaluation), and made the presentation slides. My teammates co-labelled the human evaluation sets and co-presented.

## License

Code: MIT. Data: CFPB Consumer Complaint Database, a U.S. government public dataset.
