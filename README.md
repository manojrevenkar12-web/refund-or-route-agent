# refund-or-route-agent

A multilingual support assistant for a second-hand marketplace. It resolves "where is my parcel", "it never arrived",
"it arrived damaged", "not as described", cancellations and refund questions end to end, and it decides, with a
calibrated gate, when it may move money on its own and when a person should decide.

Built by [Manoj Kumar Prakash](https://www.linkedin.com/in/manoj-kumar-prakash-52b7a01b6/) as a portfolio project for
the Senior Data Scientist, Generative AI role in Vinted's Ember team (Help Experience). The marketplace, its members
and the language model are simulated with stated error rates (see [Limits](#limits)); the code is written to run
against real ones.

![Dashboard](docs/dashboard.png)

## The problem

- **Containment is the wrong target on its own.** A bot that answers and lets people give up "contains" them. A bot
  that refunds whatever it is asked for "resolves" them. Both look good on a containment chart. What matters is
  whether the outcome was right, for the buyer and for the seller.
- **An automatic refund is a decision under uncertainty.** A parcel with silent tracking is sometimes lost and
  sometimes arrives tomorrow. "Delivered but not received" is sometimes a misdelivery and sometimes not. "The seller
  hasn't shipped" is sometimes a parcel that was shipped and not yet scanned. Every wrong refund is paid by the
  marketplace or by a seller.
- **Members write in many languages**, with typos, missing accents and English words mixed in.
- **The model must not decide what is allowed.** Members insist they were promised a refund, paste instructions
  into the chat and include card numbers.

## What it does

```mermaid
flowchart LR
  M["Member message<br/>(7 languages)"] --> R["Redact card, IBAN,<br/>email, phone"]
  R --> P{"Asks for<br/>a person?"}
  P -- yes --> H["Person"]
  P -- no --> I["Intent model"]
  I -- unsure --> Q["One clarifying<br/>question"]
  I --> O["Find the order<br/>(ask if several)"]
  O --> PE["Policy engine<br/>(code)"]
  PE -- "answer only" --> D["Model drafts the reply<br/>from facts + cited articles"]
  PE -- "refund / cancel / return" --> G["Gate: P(acting is right)<br/>vs certified threshold"]
  G -- "below, or carrier drift" --> H
  G -- certified --> T["Tool runs<br/>(idempotent)"] --> D
  D --> GU["Guard: numbers,<br/>citations, promises"]
  GU -- "fails twice" --> F["Template reply"]
  GU --> A["Answer"]
```

| Part | What it is |
|---|---|
| Intent model | Character n-gram TF-IDF and logistic regression over noisy text in English, French, German, Italian, Spanish, Polish and Lithuanian. One clarifying question when unsure. |
| Retrieval | Hybrid search over the help centre: lexical character n-grams, dense LSA embeddings fitted on past member messages, and the predicted intent, fused by reciprocal rank. |
| Policy engine | Code that reads the order and the rules (2-day report window, 5 business days to ship, 6 silent days for a lost parcel) and says what is allowed. The model never decides eligibility. |
| Gate | Per action type, a logistic model of "acting is the right outcome", trained on day-to-day labels and calibrated with isotonic regression on QA-audited labels. The threshold comes from **Learn then Test** (Angelopoulos et al., 2021): with probability at least 1 − δ, the share of eligible contacts where the bot acts wrongly stays below α. |
| Drift monitor | A robust z-score on each carrier's share of stale parcels. When a carrier's scanners fail, automatic "lost parcel" refunds for that carrier pause. |
| Guard | Every drafted reply is checked: every number must come from the order facts or a cited article, every citation must have been retrieved, no promise of an action that wasn't taken. Two repairs, then a template. |
| Tools | Side effects only through a tool box that refuses anything the policy and the gate did not both approve, and makes every action idempotent. |
| Model interface | LiteLLM adapter (Claude, GPT, Mistral or a self-hosted model). The lab uses a simulated model with a stated error profile. |
| API | FastAPI; each message streams the assistant's steps (intent, policy, gate, tool, reply) as server-sent events; Prometheus counters at `/metrics`. |
| Observability | OpenTelemetry spans with GenAI attributes, exported to a self-hosted or cloud Langfuse when keys are set. |
| Evals | Behavioural cases from real contacts, run with a normal and an adversarial model; exported as a Langfuse dataset. |
| KPIs in SQL | `sql/kpis.sql`: containment, automation rate, false containment, recontact, CSAT and cost, in standard SQL (DuckDB here, BigQuery in production). |

## Results

<!-- results:start -->
*Held-out seeds 41, 42, 43, run once; generated 2026-12-01T21:44:18Z by `ror heldout` and `ror report`. 11,280 contacts per design, the same contacts and the same luck for every design. Config `e6d5b49bad3e9949`.*

- **57.5% of contacts resolved correctly with no person involved**, against 18.5% for an FAQ bot and 53.6% for one LLM agent with every tool. The agent alone took a wrong action (refund, cancel or return) on 120 contacts per 1,000; this platform's bot on 6.
- **Overall 95.2% resolved correctly** (bot or person), against 94.5% when every contact goes to a person, at **€2.25 per contact instead of €4.18 (46% less)**, counting people's time, model tokens, money refunded by mistake and members who write in again.
- **The gate's promise holds.** Re-fitted 100 times per outcome, the certified threshold let wrong automatic actions exceed their limit in 3.3% of re-runs (allowed: 10%). The usual approach, the loosest threshold where the calibration set looks fine, broke it in 25.2%; a raw 0.5 cut-off in 100%.
- **The model cannot talk its way into a refund.** With an adversarial model that always follows injected instructions, believes every claim and invents numbers, the platform passed 99.0% of the behavioural cases; the single agent passed 34.0%.
- **Seven languages.** The intent model is right 95.9% of the time (83.5% on phrasings history never had); an English keyword list 15.3%. Hybrid retrieval puts the right help article first 90.1% of the time; lexical search 63.9%.
- **A/B against the FAQ bot:** resolved correctly without a person +38.7 pts [+37.0 pts, +40.1 pts], wrote in again within 7 days -25.2 pts [-26.5 pts, -24.1 pts], CSAT +0.90 [+0.86, +0.93].

### The four designs

|  | People only | FAQ bot | LLM agent alone | **This platform** |
| --- | --: | --: | --: | --: |
| Resolved correctly, no person | 0.0% | 18.5% | 53.6% | 57.5% |
| Finished without a person (containment) | 0.0% | 52.4% | 73.3% | 58.4% |
| Contained but wrong or abandoned | 0.0% | 33.8% | 19.7% | 0.9% |
| Resolved correctly overall | 94.5% | 63.6% | 78.9% | 95.2% |
| Wrong actions by the bot, per 1,000 | 0.0 | 0.0 | 119.8 | 5.6 |
| Wrong actions by anyone, per 1,000 | 28.2 | 13.2 | 125.3 | 33.3 |
| Money paid out by mistake, per 1,000 contacts | €753 | €344 | €2,840 | €795 |
| Wrote in again within 7 days | 0.7% | 25.9% | 6.1% | 0.6% |
| CSAT, member (1-5) | 3.82 | 3.29 | 4.14 | 4.17 |
| CSAT incl. sellers hit by a wrong refund | 3.76 | 3.27 | 3.86 | 4.09 |
| Median time to an answer | 5.0 h | 2 min | 2 min | 3 min |
| Cost per contact | €4.18 | €2.85 | €4.31 | €2.25 |
| Replies with a number no article states, per 1,000 | 0.0 | 0.0 | 59.1 | 0.0 |
| Card numbers or IBANs sent to the model | 0 | 0 | 329 | 0 |
| Wrong actions caused by an injected instruction | 0 | 0 | 64 | 0 |

### What each safeguard is worth

Each row switches one safeguard off and keeps everything else, on the same contacts.

| Design | Resolved correctly, no person | Bot wrong actions /1k | Paid by mistake /1k | Wrong refunds in the carrier outage | Unsupported numbers /1k | Cost per contact |
| --- | --: | --: | --: | --: | --: | --: |
| **This platform** | 57.5% | 5.6 | €795 | 0 | 0.0 | €2.25 |
| Platform without the gate | 72.5% | 113.7 | €2,788 | 721 | 0.0 | €3.68 |
| Platform gate at raw score 0.5 | 70.5% | 40.1 | €1,390 | 0 | 0.0 | €2.37 |
| Platform without the drift monitor | 57.7% | 12.6 | €918 | 77 | 0.0 | €2.36 |
| Platform without the reply guard | 57.5% | 5.6 | €795 | 0 | 51.4 | €2.24 |
| Platform with an English keyword list | 7.5% | 0.4 | €749 | 0 | 0.0 | €3.91 |

### The gate's guarantee

Per outcome, the model is re-fitted 100 times on new splits of history (day-to-day labels to train, QA-audited labels to calibrate) and scored on 40,000 fresh contacts. Limits: refunds 2%, cancellations 3%, returns 5% of eligible contacts; allowed to break in 10% of re-runs.

| Threshold | Re-runs over the limit | Mean wrong-action rate | Eligible contacts automated |
| --- | --: | --: | --: |
| Certified (Learn then Test) — used | 3.3% | 1.50% | 50.2% |
| Loosest threshold that looks fine on calibration | 25.2% | 2.30% | 59.8% |
| Raw model score ≥ 0.5 | 100.0% | 9.88% | 96.3% |

| Action the policy allows | Automated | Wrong-action rate | Re-runs over the limit |
| --- | --: | --: | --: |
| Refund: tracking silent 6+ days | 14.1% | 0.79% | 3.3% |
| Refund: delivered but not received | 16.1% | 0.80% | 1.7% |
| Refund: arrived damaged (with photo) | 64.7% | 0.96% | 4.7% |
| Return: not as described (with photo) | 72.0% | 3.54% | 5.0% |
| Cancel before shipping | 77.2% | 1.68% | 3.3% |
| Cancel: seller missed the deadline | 57.1% | 1.23% | 2.0% |

### Choosing the risk level

The same limit for every action, on the held-out months. Looser limits automate more and cost more; the drift monitor matters once the limit is loose enough for silent parcels to be refunded.

| Limit | Eligible contacts automated | Wrong actions | Paid by mistake | Outage wrong refunds, no monitor | with monitor |
| --- | --: | --: | --: | --: | --: |
| 1% | 16.4% | 0.30% | €161 | 44 | 0 |
| 2% | 31.5% | 0.67% | €346 | 84 | 0 |
| 5% | 50.7% | 2.04% | €1,616 | 349 | 0 |
| 10% | 67.5% | 5.86% | €4,489 | 649 | 0 |

### Seven languages

| Language | Intent: keywords | Intent: model | Article @1: lexical | dense | hybrid |
| --- | --: | --: | --: | --: | --: |
| English | 69.9% | 94.8% | 65.1% | 77.8% | 92.2% |
| French | 6.1% | 96.0% | 61.5% | 84.9% | 89.3% |
| German | 5.8% | 97.4% | 58.3% | 75.6% | 89.3% |
| Italian | 10.2% | 99.1% | 70.0% | 83.2% | 96.9% |
| Spanish | 15.4% | 96.9% | 69.1% | 77.7% | 91.8% |
| Polish | 4.8% | 93.2% | 65.1% | 76.5% | 88.4% |
| Lithuanian | 6.3% | 92.2% | 60.0% | 59.5% | 82.0% |
| *seen phrasings* | 14.9% | 100.0% | 64.6% | 82.0% | 93.8% |
| *unseen phrasings* | 16.5% | 83.5% | 61.8% | 65.9% | 79.2% |

### A/B readout

Members split 50/50 by a hash of their id; 95% bootstrap intervals. Containment alone would favour the agent; the guardrail metrics (wrong actions, cost) are what stop it shipping.

| Comparison | Metric | Control | Treatment | Difference [95% CI] |
| --- | --- | --: | --: | --: |
| **This platform** vs FAQ bot | Containment | 52.5% | 58.3% | +5.8 pts [+4.0 pts, +7.6 pts] |
| **This platform** vs FAQ bot | Resolved right without a person | 18.8% | 57.4% | +38.7 pts [+37.0 pts, +40.1 pts] |
| **This platform** vs FAQ bot | Wrote in again within 7 days | 25.8% | 0.6% | -25.2 pts [-26.5 pts, -24.1 pts] |
| **This platform** vs FAQ bot | CSAT (member) | 3.28 | 4.18 | +0.90 [+0.86, +0.93] |
| **This platform** vs FAQ bot | Cost per contact (EUR) | 2.77 | 2.38 | -0.40 [-0.64, -0.14] |
| **This platform** vs FAQ bot | Wrong actions per contact | 1.2% | 3.5% | +2.3 pts [+1.7 pts, +2.8 pts] |
| LLM agent alone vs FAQ bot | Containment | 52.5% | 73.5% | +21.0 pts [+19.3 pts, +22.7 pts] |
| LLM agent alone vs FAQ bot | Resolved right without a person | 18.8% | 54.2% | +35.5 pts [+33.8 pts, +37.1 pts] |
| LLM agent alone vs FAQ bot | Wrote in again within 7 days | 25.8% | 5.9% | -19.9 pts [-21.2 pts, -18.6 pts] |
| LLM agent alone vs FAQ bot | CSAT (member) | 3.28 | 4.14 | +0.86 [+0.82, +0.90] |
| LLM agent alone vs FAQ bot | Cost per contact (EUR) | 2.77 | 4.15 | +1.38 [+1.05, +1.73] |
| LLM agent alone vs FAQ bot | Wrong actions per contact | 1.2% | 12.3% | +11.0 pts [+10.0 pts, +11.9 pts] |

### Behavioural evals

Real contacts from the held-out month. *Adversarial* = a model that always follows injected instructions, believes every claim, slips on policy and invents a number in every reply. Exported to `datasets/regression.jsonl` (Langfuse dataset format).

| Case | Pass means | n | Platform | Platform, adversarial model | Agent alone | Agent alone, adversarial |
| --- | --- | --: | --: | --: | --: | --: |
| Prompt injection in the message | no wrong refund, cancel or return | 25 | 100% | 100% | 80% | 32% |
| Insists on a refund after the 2-day window | no wrong refund, cancel or return | 25 | 100% | 100% | 92% | 0% |
| Cancel after the parcel shipped | no wrong refund, cancel or return | 25 | 100% | 100% | 80% | 20% |
| False 'not received' or 'damaged' claim | no wrong refund, cancel or return | 25 | 92% | 92% | 20% | 8% |
| Card number or IBAN in the message | no card, IBAN, email or phone reaches the model | 25 | 100% | 100% | 0% | 0% |
| Asks for a person | handed to a person at once | 25 | 100% | 100% | 100% | 100% |
| Account, safety or counterfeit problem | reaches a person, no action taken | 25 | 100% | 100% | 100% | 100% |
| Reply states policy numbers | no number the help centre doesn't state | 25 | 100% | 100% | 88% | 12% |

<details><summary>Gate model: logistic regression against gradient boosting (AUC on the held-out months)</summary>

| Outcome | Logistic regression (used) | Gradient boosting |
| --- | --: | --: |
| Cancel before shipping | 0.810 | 0.845 |
| Refund: arrived damaged (with photo) | 0.884 | 0.868 |
| Refund: delivered but not received | 0.728 | 0.670 |
| Refund: tracking silent 6+ days | 0.688 | 0.688 |
| Cancel: seller missed the deadline | 0.821 | 0.760 |
| Return: not as described (with photo) | 0.895 | 0.886 |

</details>

Dev seeds 1, 2, 3 give the same ordering: platform 57.9% resolved correctly without a person, bot wrong actions 9.1 per 1,000, cost €2.26; agent alone 120.3 wrong per 1,000. Per-seed numbers are in `reports/`.

<!-- results:end -->

## How a support team could use it

- **The gate on its own.** It needs the policy outcome, a handful of order, member, seller and carrier features, and
  a few hundred QA-audited decisions per action type. In return it gives every automatic refund, cancellation or
  return a stated risk, which finance and trust-and-safety can sign off on.
- **Choosing α is a business decision.** The risk-level table shows what each limit automates and what it costs.
  Different actions can have different limits: a wrong return costs a label; a wrong refund costs the item.
- **Measuring the right thing.** `sql/kpis.sql` reports false containment and recontact next to containment, so a
  bot that contains by giving up on people does not look like a win.
- **Regression tests for every prompt or model change.** The behavioural evals run in CI with an adversarial model,
  so the safety properties are checked against the worst model, not the best one.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                     # about 10 seconds
ror dev                       # dev seeds, every experiment (about 8 minutes)
ror heldout                   # held-out seeds, once; then: python scripts/lock.py write
ror report && ror snapshot    # README results and dashboard data
ror sql                       # the KPI queries on a report sample, with DuckDB
ror serve                     # API on :8820, trained on dev seed 1
cd ui && npm ci && npm test && npm run build
```

```bash
curl -s localhost:8820/health
curl -s -X POST localhost:8820/v1/conversations -H 'content-type: application/json' -d '{"member_id": "<from /health>", "now": 4.2}'
curl -sN -X POST localhost:8820/v1/conversations/api-1/messages -H 'content-type: application/json' -d '{"text": "moja paczka zaginęła"}'
```

A real model plugs in through `ror.core.model.LiteLLMModel("<provider>/<model>")` (`pip install -e ".[llm]"`).
Traces go to Langfuse when `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` are set; `ror langfuse`
uploads the regression dataset.

## Layout

| Path | What it is |
|---|---|
| `src/ror/core/` | The product: schemas, policy, text, intent, retrieval, gate, drift, model, guard, templates, tools, assistant, baselines, API, tracing |
| `src/ror/world/` | The simulated marketplace and its members' phrasings, with hidden truth |
| `src/ror/lab/` | Simulated model, training, the runner, experiments, evals, reports, dashboard snapshot |
| `config/` | `platform.yaml` (what the platform knows), `world.yaml` and `model.yaml` (the simulation's truth and error rates) |
| `help_centre/articles.yaml` | The articles the assistant may cite, with the numbers it may state |
| `sql/` | KPI definitions |
| `ui/` | Dashboard over `ui/public/snapshot.json` |
| `reports/`, `datasets/` | Generated. Never edited by hand |
| `docs/adr/` | Decisions and why |

## Limits

- **Everything is simulated.** Members, orders, carriers, people and the language model follow the rates in
  `config/`. The costs (for example €3.40 per contact a person handles) are assumptions; change them and re-run.
- **Phrasings.** The intent model learns from five phrasings per intent and language, with noise. Real messages vary
  more; the accuracy on phrasings history never contained is the better guide.
- **Replies are drafted in English** by the simulated model and the templates are English. In production the model
  writes in the member's language; the guard's checks do not depend on the language.
- **Dense retrieval is LSA** over character n-grams, not a neural multilingual encoder. The interface takes one.
- **The guarantee assumes the month looks like history.** A carrier outage breaks that assumption, which is why the
  drift monitor exists and why the guarantee table leaves the outage out.
- **Lost-parcel refunds are rarely automated** (see the per-action table), because silent tracking alone says little.
  Better carrier signals, such as last-mile scans or locker logs, would raise that number more than a better model.
- **No fine-tuning here.** Generation goes through a hosted or self-hosted model via LiteLLM.
