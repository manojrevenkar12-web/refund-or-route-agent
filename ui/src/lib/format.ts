export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;
export const eur = (x: number, d = 2) => `€${x.toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d })}`;
export const num = (x: number, d = 0) => x.toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });
export const pts = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(1)} pts`;

export const LANGUAGE: Record<string, string> = {
  en: "English", fr: "French", de: "German", it: "Italian", es: "Spanish", pl: "Polish", lt: "Lithuanian",
};

export const ACTION_LABEL: Record<string, string> = {
  refund: "Refunded", cancel_refund: "Cancelled and refunded", open_return: "Return opened", info: "Answered", handoff: "Passed to a person",
};

/** Where a probability sits on a 0..1 track, as a percentage; a threshold above 1 means "never acts". */
export function trackPosition(p: number): number {
  return Math.max(0, Math.min(1, p)) * 100;
}
