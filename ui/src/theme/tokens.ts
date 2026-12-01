/** Mirrors theme.css for SVG attributes and motion. */
export const color = {
  ink: "var(--ink)", ink2: "var(--ink-2)", ink3: "var(--ink-3)", rule: "var(--rule)", ruleSoft: "var(--rule-soft)", panel: "var(--panel)",
  acted: "var(--acted)", actedSoft: "var(--acted-soft)", person: "var(--person)", personSoft: "var(--person-soft)",
  wrong: "var(--wrong)", wrongSoft: "var(--wrong-soft)",
} as const;

export const designColor: Record<string, string> = {
  human_only: "var(--d-people)", faq_bot: "var(--d-faq)", agent_alone: "var(--d-agent)", platform: "var(--d-platform)",
};

export const designName: Record<string, string> = {
  human_only: "People only", faq_bot: "FAQ bot", agent_alone: "LLM agent alone", platform: "This platform",
  no_gate: "Without the gate", naive_threshold: "Gate at raw 0.5", no_drift_monitor: "Without the drift monitor",
  no_guard: "Without the reply guard", keyword_intent: "English keyword intent",
};

export const ease = { enter: [0.2, 0, 0, 1], move: [0.4, 0, 0.2, 1] } as const;
export const dur = { quick: 0.18, standard: 0.28, emphasised: 0.45 } as const;
export const stagger = 0.05;
