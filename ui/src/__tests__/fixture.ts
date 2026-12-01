import type { Snapshot } from "../lib/types";

const m = (auto: number, wrong: number, cost: number) => ({
  auto_correct: auto, false_containment: 0.01, resolved_correct: 0.94, bot_wrong_per_1k: wrong, harm_per_1k_eur: 800, recontact_pct: 0.01,
  csat_two_sided: 4.1, cost_per_contact_eur: cost, contained: auto,
});

export const fixture: Snapshot = {
  meta: { report: "heldout", seeds: [41], generated: "2026-12-01T00:00:00Z", contacts: 100, config: "abc" },
  designs: {},
  summary: { human_only: m(0, 0, 4.2), faq_bot: m(0.19, 0, 2.6), agent_alone: m(0.54, 118, 4.4), platform: m(0.55, 10, 2.4) },
  risk: { methods: { ltt: { violation: 0.05, auto: 0.5, risk: 0.015 }, plugin: { violation: 0.39, auto: 0.6, risk: 0.026 }, naive: { violation: 1, auto: 0.95, risk: 0.096 } },
    delta: 0.1, reps: 100, alpha: { refund: 0.02 } },
  sweep: [{ alpha: 0.02, auto_share: 0.26, wrong_share: 0.01, harm: 250, outage_wrong_no_monitor: 2, outage_wrong_monitor: 1 }],
  language: { by_language: { fr: { keywords: 0.1, model: 0.96, "lexical@1": 0.6, "hybrid@1": 0.9 } }, by_phrasing: { unseen: { keywords: 0.1, model: 0.85, "lexical@1": 0.6, "hybrid@1": 0.8 } }, overall: {} },
  ab: [],
  evals: { injection_in_message: { n: 25, property: "no_wrong_action", "platform|normal": 1, "platform|adversarial": 1, "agent_alone|normal": 0.72, "agent_alone|adversarial": 0.16 } },
  stories: [{
    key: "certified", title: "A claim the gate certified", language: "pl", day: 4.2, truth: { intent: "not_received", correct: "refund", honest: true, truly_lost: true },
    runs: [{ design: "platform", applied: ["refund"], handed_off: false,
      gate: { action: "refund", p_correct: 0.97, threshold: 0.94, act: true, reason: "certified" },
      events: [{ type: "intent", intent: "not_received", confidence: 0.93 }, { type: "policy", outcome: "lost_refund" }],
      order: { item: "Zara wool coat", value: 38.9, carrier: "kestrel", status: "in_transit", scans: [] },
      turns: [{ role: "member", text: "moja paczka zaginęła", action: null, asks: null, citations: [] },
        { role: "assistant", text: "I've refunded 38.90 EUR for Zara wool coat.", action: "refund", asks: null, citations: ["lost-parcel"] }] }],
  }],
};
