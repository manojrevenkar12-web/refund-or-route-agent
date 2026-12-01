# 0001: The model reads and writes; code decides

## Context
A single model with every tool can understand a member, pick an order, decide eligibility and call the refund tool
in one step. It is quick to build. It also lets anything in the conversation (insistence, injected instructions, a
misread date) become a refund.

## Decision
Eligibility is decided by `ror.core.policy` from the order and the configured rules. Side effects run only through
`ToolBox.execute`, which needs the policy's action and a certified gate decision. The model writes the reply from the
decided facts, and the guard checks it.

## Consequences
The model can be swapped, or behave adversarially, without changing what money moves; the behavioural evals check
exactly that. Adding an action means changing code, not a prompt.
