# SKILLS.md

Repeatable tasks in this repository.

## Add a language
1. Add five phrasings per intent to `src/ror/world/phrases.py` (`BANK`), plus `VAGUE`, `GREETING`, `GENERIC_ITEM`,
   `INSIST`, `ORDER_ANSWER`, `NO_PHOTO`.
2. Add person-request words to `_PERSON` in `src/ror/core/text.py` and a case to `tests/test_text_guard.py`.
3. Give it a share in `config/world.yaml` and an accuracy in `config/model.yaml`; run `ror dev`.

## Add an action the assistant may take
1. Add it to `Action` and `SIDE_EFFECTS` in `src/ror/core/schemas.py`.
2. Teach `ror.core.policy.evaluate` when it is allowed and give it an outcome name.
3. Give it a limit in `config/platform.yaml` (`gate.alpha`) and a harm in `World.harm_eur`.
4. Add a confirmation template in `src/ror/core/templates.py` and a behavioural case in `src/ror/lab/evalrun.py`.

## Change the risk level
Edit `gate.alpha` in `config/platform.yaml`, run `ror dev`, and read the risk-level table. Never move a threshold by hand.

## Run the held-out seeds
Only once, after dev is final: `ror heldout`, `python scripts/lock.py write`, `ror report`, `ror snapshot`. CI fails if
the report or any covered file changes afterwards.

## Connect a real model
Build `Assistant(..., model=LiteLLMModel("<provider>/<model>"), ...)`. The guard and the tool box do not change.

## Export evals to Langfuse
Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` and run `ror langfuse`.

## Refresh the dashboard
`ror snapshot`, then `cd ui && npm run build`; take `docs/dashboard.png` from the built page.
