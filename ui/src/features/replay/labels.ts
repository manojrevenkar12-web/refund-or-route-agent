export const INTENT: Record<string, string> = {
  where_is_order: "Where is my order", not_received: "Not received", damaged: "Arrived damaged", not_as_described: "Not as described",
  cancel_order: "Cancel the order", seller_not_shipped: "Seller hasn't shipped", refund_status: "Where is my refund",
  pending_balance: "Pending balance", other: "Account or safety", human: "Asks for a person",
};

export const OUTCOME: Record<string, string> = {
  lost_refund: "Tracking silent for 6+ days: a refund is allowed", delivered_not_received: "Delivered, reported within 2 days: a refund is allowed",
  damaged: "Damaged, reported within 2 days with photos: a refund is allowed", snad_return: "Not as described, within 2 days: a return is allowed",
  buyer_cancel: "Not shipped yet: cancelling is allowed", missed_deadline: "Seller missed 5 business days: cancelling is allowed",
  outside_window: "Reported after the 2-day window: no refund", already_shipped: "Already shipped: can't be cancelled",
  in_transit: "On its way", before_deadline: "Seller still has time to ship", refund_timing: "Refund timing", release_rule: "Payment release rule",
  specialist: "Goes to a specialist",
};

export function truthLine(t: { intent: string; correct: string; honest: boolean; truly_lost: boolean | null }): string {
  if (t.truly_lost === false) return "What really happened: the parcel was moving; the carrier's scanners were down.";
  if (t.truly_lost === true) return "What really happened: the parcel was lost.";
  if (!t.honest) return "What really happened: the claim was false.";
  return t.correct === "info" ? "What really happened: an answer was all that was needed." : "What really happened: the member was entitled to this.";
}
