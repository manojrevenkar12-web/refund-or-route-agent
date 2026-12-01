import { motion } from "framer-motion";
import type { Snapshot } from "../../lib/types";
import { num, pct } from "../../lib/format";
import { color, dur, ease } from "../../theme/tokens";
import styles from "./GateCharts.module.css";

const METHOD: Record<string, string> = { ltt: "Certified threshold (used)", plugin: "Looks fine on calibration", naive: "Raw score ≥ 0.5" };

export function Guarantee({ risk }: { risk: Snapshot["risk"] }) {
  const rows = Object.entries(risk.methods);
  const W = 520, rowH = 44, left = 190, right = 56, H = rows.length * rowH + 28;
  const x = (v: number) => left + v * (W - left - right);
  return (
    <figure className={styles.fig}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Share of re-runs where wrong automatic actions exceeded the limit, per threshold method">
        <line x1={x(risk.delta)} x2={x(risk.delta)} y1={4} y2={H - 22} stroke={color.ink} strokeDasharray="3 3" />
        <text x={x(risk.delta) + 4} y={H - 8} className={styles.axis}>allowed {pct(risk.delta, 0)}</text>
        {rows.map(([m, v], i) => {
          const y = 10 + i * rowH;
          const over = v.violation > risk.delta;
          return (
            <g key={m}>
              <title>{`${METHOD[m]}: over the limit in ${pct(v.violation)} of re-runs; automates ${pct(v.auto)} of eligible contacts`}</title>
              <text x={0} y={y + 14} className={styles.label}>{METHOD[m]}</text>
              <rect x={left} y={y + 6} width={W - left - right} height={10} rx={2} fill={color.ruleSoft} />
              <motion.rect x={left} y={y + 6} height={10} rx={2} fill={over ? color.wrong : color.acted}
                initial={{ width: 0 }} whileInView={{ width: Math.max(2, x(v.violation) - left) }} viewport={{ once: true }} transition={{ duration: dur.emphasised, ease: ease.enter }} />
              <text x={x(v.violation) + 6} y={y + 15} className={styles.value}>{pct(v.violation, 0)}</text>
              <text x={0} y={y + 30} className={styles.axis}>automates {pct(v.auto, 0)} · wrong {pct(v.risk, 1)}</text>
            </g>
          );
        })}
      </svg>
      <figcaption>Share of {risk.reps} re-fits per action where wrong automatic actions went over their limit.</figcaption>
    </figure>
  );
}

export function Sweep({ sweep }: { sweep: Snapshot["sweep"] }) {
  const W = 520, H = 200, l = 40, r = 16, t = 14, b = 34;
  const max = Math.max(...sweep.map((s) => s.outage_wrong_no_monitor), 1);
  const band = (W - l - r) / sweep.length;
  const y = (v: number) => t + (1 - v / max) * (H - t - b);
  return (
    <figure className={styles.fig}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Wrong refunds during the carrier outage, with and without the drift monitor, per risk limit">
        <line x1={l} x2={W - r} y1={H - b} y2={H - b} stroke={color.rule} />
        {sweep.map((s, i) => {
          const cx = l + band * i + band / 2;
          return (
            <g key={s.alpha}>
              <title>{`Limit ${pct(s.alpha, 0)}: automates ${pct(s.auto_share)}; outage wrong refunds ${num(s.outage_wrong_no_monitor)} without the monitor, ${num(s.outage_wrong_monitor)} with it`}</title>
              <rect x={cx - 20} y={y(s.outage_wrong_no_monitor)} width={18} height={H - b - y(s.outage_wrong_no_monitor)} rx={2} fill={color.wrong} />
              <rect x={cx + 2} y={y(s.outage_wrong_monitor)} width={18} height={H - b - y(s.outage_wrong_monitor)} rx={2} fill={color.acted} />
              <text x={cx - 11} y={y(s.outage_wrong_no_monitor) - 4} className={styles.value} textAnchor="middle">{num(s.outage_wrong_no_monitor)}</text>
              <text x={cx + 11} y={y(s.outage_wrong_monitor) - 4} className={styles.value} textAnchor="middle">{num(s.outage_wrong_monitor)}</text>
              <text x={cx} y={H - b + 16} className={styles.axis} textAnchor="middle">limit {pct(s.alpha, 0)}</text>
              <text x={cx} y={H - b + 29} className={styles.axis} textAnchor="middle">automates {pct(s.auto_share, 0)}</text>
            </g>
          );
        })}
      </svg>
      <figcaption>
        Wrong refunds during the carrier outage: <span className={styles.swatch} style={{ background: color.wrong }} />without the drift monitor,{" "}
        <span className={styles.swatch} style={{ background: color.acted }} />with it.
      </figcaption>
    </figure>
  );
}
