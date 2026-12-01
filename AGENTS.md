# AGENTS.md

refund-or-route-agent is a multilingual support assistant for a second-hand marketplace. Code decides what the
policy allows; a calibrated gate decides whether the bot may act alone; the language model only reads and writes.
A simulated marketplace with hidden truth scores every design.

## Layout

| Path | What it is | May import |
|---|---|---|
| `src/ror/core/` | The product | `ror.core` |
| `src/ror/world/` | The simulated marketplace, with truth | `ror.core` |
| `src/ror/lab/` | Simulated model, training, runner, experiments, evals, reports, snapshot | everything |
| `config/platform.yaml` | What the platform knows or assumes | |
| `config/world.yaml`, `config/model.yaml` | The world's truth and the simulated model's error rates. Read only by `world/` and `lab/` | |
| `help_centre/articles.yaml` | Citable articles and the numbers a reply may state | |
| `ui/` | Dashboard over `ui/public/snapshot.json` | |
| `reports/`, `datasets/` | Generated. Never edit by hand | |

## Invariants

1. `ror.core` never imports `ror.world` or `ror.lab` (`tests/test_boundary.py`).
2. The model never decides eligibility. `ror.core.policy` does, from the order and `config/platform.yaml`.
3. A side effect runs only through `ToolBox.execute`, which requires the policy's action and a gate decision with
   `act=True` for the same action. Actions are idempotent per conversation, action and order.
4. The gate's thresholds come from Learn then Test on QA-audited labels. Do not hand-tune a threshold.
5. Card numbers, IBANs, emails and phone numbers are redacted before any model call or log.
6. Every number in a reply comes from the order facts or a cited article; after `max_repairs` the reply falls back
   to a template.
7. A member who asks for a person gets one, in any of the seven languages, without a clarifying question.
8. Every design runs on the same contacts with the same luck; an ablation is the platform with one safeguard off.
9. Held-out runs once (`ror heldout`); `reports/heldout.lock` freezes the report and the code that made it; CI checks it.
10. README numbers come from `ror report`. Never type a result into the README.

## Commands

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests scripts && mypy
ror dev            # about 8 minutes
ror snapshot
cd ui && npm ci && npm test && npm run build
```
