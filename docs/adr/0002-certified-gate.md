# 0002: A certified threshold for acting alone

## Context
"Act when the model is confident" needs a threshold. A raw score of 0.5 is not a probability; the loosest threshold
that looks fine on a calibration set breaks its limit about half the time, because the calibration set is small.

## Decision
One logistic model per action type, trained on day-to-day labels, calibrated with isotonic regression on QA-audited
labels. The threshold comes from Learn then Test with fixed-sequence testing and an exact binomial tail: with
probability at least 1 − δ, the share of eligible contacts where the bot acts wrongly is at most α. Limits are set
per action (refund, cancel, return) in `config/platform.yaml`.

## Consequences
Fewer contacts are automated than with a hand-picked threshold, and the risk is stated rather than hoped for. The
guarantee assumes the future looks like the calibration data, so a drift monitor pauses the riskiest action when a
carrier's data breaks. Gradient boosting was tried: on the held-out months it was better for one action, worse for four and level on one, so the simpler, readable model stayed.
