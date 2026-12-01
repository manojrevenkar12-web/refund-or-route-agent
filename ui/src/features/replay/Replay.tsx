import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import { EmptyState } from "../../components/States";
import { ACTION_LABEL, LANGUAGE, eur } from "../../lib/format";
import type { Run, Story } from "../../lib/types";
import { designName, dur, ease, stagger } from "../../theme/tokens";
import { GateMeter } from "./GateMeter";
import { INTENT, OUTCOME, truthLine } from "./labels";
import styles from "./Replay.module.css";

function finalAction(run: Run): string {
  if (run.applied.length) return run.applied[run.applied.length - 1];
  return run.handed_off ? "handoff" : "info";
}

function Rail({ run, story }: { run: Run; story: Story }) {
  const intent = run.events.find((e) => e.type === "intent");
  const pol = run.events.find((e) => e.type === "policy");
  const action = finalAction(run);
  const wrong = run.applied.length > 0 && action !== story.truth.correct;
  const stampTone = wrong ? styles.wrong : action === "handoff" ? styles.person : styles.acted;
  const steps: Array<{ k: string; label: string; body: React.ReactNode }> = [];
  if (intent) steps.push({ k: "intent", label: "Understood", body: <>{INTENT[String(intent.intent)] ?? String(intent.intent)} <span className={styles.dim}>· confidence {(100 * Number(intent.confidence)).toFixed(0)}%</span></> });
  if (run.order) steps.push({ k: "order", label: "Order", body: <>{run.order.item}, {eur(run.order.value)} <span className={styles.dim}>· {run.order.carrier}, {run.order.status.replace("_", " ")}</span></> });
  if (pol) steps.push({ k: "policy", label: "Policy (code)", body: OUTCOME[String(pol.outcome)] ?? String(pol.outcome) });
  if (!pol && run.design === "agent_alone") steps.push({ k: "policy", label: "Policy", body: <span className={styles.dim}>Read by the model from the help centre; nothing checks its reading.</span> });
  return (
    <ol className={styles.rail}>
      {steps.map((s, i) => (
        <motion.li key={s.k} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: dur.standard, ease: ease.enter, delay: 0.1 + i * stagger }}>
          <span className={styles.stepLabel}>{s.label}</span><span>{s.body}</span>
        </motion.li>
      ))}
      <li className={styles.gateRow}>
        <span className={styles.stepLabel}>Gate</span>
        {run.gate ? <GateMeter gate={run.gate} /> : <span className={styles.dim}>{run.design === "agent_alone" ? "None. The model's choice goes straight to the refund tool." : "No money moves on this outcome."}</span>}
      </li>
      <motion.li className={styles.stampRow} initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: dur.standard, ease: ease.enter, delay: 0.9 }}>
        <span className={styles.stepLabel}>Result</span>
        <span className={`${styles.stamp} ${stampTone}`}>{ACTION_LABEL[action] ?? action}{wrong ? " — wrong" : ""}</span>
      </motion.li>
    </ol>
  );
}

function Bubbles({ run, language }: { run: Run; language: string }) {
  return (
    <div className={styles.chat} lang={language}>
      {run.turns.map((t, i) => (
        <motion.p key={i} className={t.role === "member" ? styles.member : t.asks ? styles.ask : styles.bot}
          initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: dur.standard, ease: ease.enter, delay: i * stagger * 2 }}>
          {t.text === "photo" ? "📷 photo of the item and packaging" : t.text}
        </motion.p>
      ))}
    </div>
  );
}

export function Replay({ stories }: { stories: Story[] }) {
  const [si, setSi] = useState(0);
  const [ri, setRi] = useState(0);
  if (!stories.length) return <EmptyState title="No replays yet">Run <code>ror snapshot</code> to pick three conversations from the simulated month.</EmptyState>;
  const story = stories[Math.min(si, stories.length - 1)];
  const run = story.runs[Math.min(ri, story.runs.length - 1)];
  return (
    <div className={styles.card}>
      <div className={styles.tabs} role="tablist" aria-label="Conversations">
        {stories.map((s, i) => (
          <button key={s.key} role="tab" aria-selected={i === si} className={i === si ? styles.tabOn : styles.tab} onClick={() => { setSi(i); setRi(0); }}>{s.title}</button>
        ))}
      </div>
      {story.runs.length > 1 && (
        <div className={styles.toggle} role="radiogroup" aria-label="Design">
          {story.runs.map((r, i) => (
            <button key={r.design} role="radio" aria-checked={i === ri} className={i === ri ? styles.toggleOn : styles.toggleBtn} onClick={() => setRi(i)}>{designName[r.design]}</button>
          ))}
        </div>
      )}
      <AnimatePresence mode="wait">
        <motion.div key={`${story.key}-${run.design}`} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: dur.quick }}>
          <p className={styles.meta}>{LANGUAGE[story.language] ?? story.language} · day {Math.floor(story.day)} of the month</p>
          <Bubbles run={run} language={story.language} />
          <Rail run={run} story={story} />
          <p className={styles.truth}>{truthLine(story.truth)}</p>
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
