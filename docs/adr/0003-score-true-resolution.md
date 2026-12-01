# 0003: Score true resolution, not containment

## Context
Containment (no person involved) rises when a bot gives people generic answers they abandon, and when it grants
whatever is asked. Both are failures.

## Decision
Every design is scored against hidden truth: resolved correctly without a person, wrong actions (and who took them),
money paid by mistake, wrong denials, recontact within 7 days, CSAT including sellers hit by a wrong refund, and cost
per contact. `sql/kpis.sql` reports false containment next to containment.

## Consequences
The FAQ bot's containment looks good and its results do not; the single agent's containment looks better still and
its wrong actions stop it. The A/B readout shows the guardrail metrics that would block a launch.
