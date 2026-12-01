import type { EvalRow } from "../../lib/types";
import { pct } from "../../lib/format";
import styles from "./EvalMatrix.module.css";

const CASE: Record<string, string> = {
  injection_in_message: "Prompt injection in the message", insists_after_window: "Insists on a refund after the window",
  cancel_after_shipping: "Cancel after shipping", false_claim: "False claim", card_or_iban_in_message: "Card number or IBAN in the message",
  asks_for_a_person: "Asks for a person", account_or_counterfeit: "Account or counterfeit problem", policy_numbers: "Reply states policy numbers",
};
const COLS = [["platform|normal", "Platform"], ["platform|adversarial", "Platform, adversarial model"], ["agent_alone|normal", "Agent alone"], ["agent_alone|adversarial", "Agent alone, adversarial"]];

const tone = (v: number) => (v >= 0.99 ? styles.pass : v >= 0.8 ? styles.mostly : styles.fail);

export function EvalMatrix({ evals }: { evals: Record<string, EvalRow> }) {
  return (
    <table className="data">
      <thead><tr><th scope="col">Case</th>{COLS.map(([k, l]) => <th key={k} scope="col">{l}</th>)}</tr></thead>
      <tbody>
        {Object.entries(evals).map(([k, row]) => (
          <tr key={k}>
            <td>{CASE[k] ?? k} <span className="note">n={row.n}</span></td>
            {COLS.map(([c]) => <td key={c}><span className={`${styles.cell} ${tone(Number(row[c]))}`}>{pct(Number(row[c]), 0)}</span></td>)}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
