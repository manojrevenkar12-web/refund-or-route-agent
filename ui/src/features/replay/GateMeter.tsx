import { motion } from "framer-motion";
import type { GateDecision } from "../../lib/types";
import { trackPosition } from "../../lib/format";
import { dur, ease } from "../../theme/tokens";
import styles from "./Replay.module.css";

const REASON: Record<string, string> = {
  certified: "Above the certified threshold: the assistant acts.",
  below_threshold: "Below the certified threshold: a person decides.",
  carrier_drift: "This carrier's tracking is failing today: automatic refunds are paused.",
  gate_off: "Gate switched off: acts whenever the policy allows.",
  naive: "Raw score against 0.5.",
};

export function GateMeter({ gate }: { gate: GateDecision }) {
  const p = trackPosition(gate.p_correct);
  const never = gate.threshold > 1;
  const t = trackPosition(gate.threshold);
  const tone = gate.act ? styles.acted : styles.person;
  return (
    <div className={styles.gate}>
      <div className={styles.gateHead}>
        <span>Chance that acting is right</span>
        <b className={tone}>{(100 * gate.p_correct).toFixed(1)}%</b>
      </div>
      <div className={styles.track} role="img" aria-label={`Probability ${(100 * gate.p_correct).toFixed(1)} percent, threshold ${never ? "never acts" : (100 * gate.threshold).toFixed(1) + " percent"}`}>
        {!never && <span className={styles.zone} style={{ left: `${t}%` }} />}
        {!never && <span className={styles.tick} style={{ left: `${t}%` }}><em>{(100 * gate.threshold).toFixed(1)}%</em></span>}
        <motion.span className={`${styles.marker} ${tone}`} initial={{ left: "0%" }} animate={{ left: `${p}%` }}
          transition={{ duration: dur.emphasised * 2, ease: ease.move, delay: 0.25 }} />
      </div>
      <p className={styles.gateReason}>{REASON[gate.reason] ?? gate.reason}</p>
    </div>
  );
}
