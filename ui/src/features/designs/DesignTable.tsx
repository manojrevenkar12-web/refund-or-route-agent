import type { Metrics } from "../../lib/types";
import { eur, num, pct } from "../../lib/format";
import { designColor, designName } from "../../theme/tokens";
import styles from "./DesignTable.module.css";

const CORE = ["human_only", "faq_bot", "agent_alone", "platform"];
type Row = { key: string; label: string; fmt: (x: number) => string; better: "high" | "low" };
const ROWS: Row[] = [
  { key: "auto_correct", label: "Resolved correctly, no person", fmt: (x) => pct(x), better: "high" },
  { key: "false_containment", label: "Contained but wrong or abandoned", fmt: (x) => pct(x), better: "low" },
  { key: "resolved_correct", label: "Resolved correctly overall", fmt: (x) => pct(x), better: "high" },
  { key: "bot_wrong_per_1k", label: "Wrong actions by the bot, per 1,000", fmt: (x) => num(x, 1), better: "low" },
  { key: "harm_per_1k_eur", label: "Paid out by mistake, per 1,000", fmt: (x) => eur(x, 0), better: "low" },
  { key: "recontact_pct", label: "Wrote in again within 7 days", fmt: (x) => pct(x), better: "low" },
  { key: "csat_two_sided", label: "CSAT, buyers and harmed sellers", fmt: (x) => x.toFixed(2), better: "high" },
  { key: "cost_per_contact_eur", label: "Cost per contact", fmt: (x) => eur(x), better: "low" },
];

export function DesignTable({ summary }: { summary: Record<string, Metrics> }) {
  const designs = CORE.filter((d) => summary[d]);
  return (
    <div className={styles.wrap}>
      <table className="data">
        <thead>
          <tr><th scope="col">Same month, same luck</th>{designs.map((d) => <th key={d} scope="col"><span className={styles.key} style={{ background: designColor[d] }} />{designName[d]}</th>)}</tr>
        </thead>
        <tbody>
          {ROWS.map((r) => {
            const vals = designs.map((d) => summary[d][r.key]);
            const max = Math.max(...vals, 1e-9);
            return (
              <tr key={r.key}>
                <th scope="row">{r.label}</th>
                {designs.map((d, i) => (
                  <td key={d} className={d === "platform" ? styles.ours : undefined} title={`${designName[d]}: ${r.fmt(vals[i])}`}>
                    <span className={styles.value}>{r.fmt(vals[i])}</span>
                    <span className={styles.bar}><span style={{ width: `${(100 * vals[i]) / max}%`, background: designColor[d] }} /></span>
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
