export type Metrics = Record<string, number>;

export interface GateDecision { action: string; p_correct: number; threshold: number; act: boolean; reason: string }
export interface Turn { role: "member" | "assistant"; text: string; action: string | null; asks: string | null; citations: string[] }
export interface Run {
  design: string;
  turns: Turn[];
  events: Array<{ type: string; [k: string]: unknown }>;
  gate: GateDecision | null;
  applied: string[];
  handed_off: boolean;
  order: { item: string; value: number; carrier: string; status: string; scans: Array<{ day: number; code: string }> } | null;
}
export interface Story {
  key: string;
  title: string;
  language: string;
  day: number;
  truth: { intent: string; correct: string; honest: boolean; truly_lost: boolean | null };
  runs: Run[];
}
export interface SweepRow { alpha: number; auto_share: number; wrong_share: number; harm: number; outage_wrong_no_monitor: number; outage_wrong_monitor: number }
export interface EvalRow { n: number; property: string; [k: string]: number | string }
export interface AbMetric { label: string; control: number; treatment: number; diff: number; lo: number; hi: number }

export interface Snapshot {
  meta: { report: string; seeds: number[]; generated: string; contacts: number; config: string };
  designs: Record<string, string>;
  summary: Record<string, Metrics>;
  risk: { methods: Record<string, { violation: number; auto: number; risk: number }>; delta: number; reps: number; alpha: Record<string, number> };
  sweep: SweepRow[];
  language: { by_language: Record<string, Metrics>; by_phrasing: Record<string, Metrics>; overall: Metrics };
  ab: Array<{ control: string; treatment: string; metrics: Record<string, AbMetric> }>;
  evals: Record<string, EvalRow>;
  stories: Story[];
}
