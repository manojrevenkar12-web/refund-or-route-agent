import { ErrorState, Skeleton } from "./components/States";
import { DesignTable } from "./features/designs/DesignTable";
import { EvalMatrix } from "./features/evals/EvalMatrix";
import { Guarantee, Sweep } from "./features/gate/GateCharts";
import { LanguageTable } from "./features/languages/LanguageTable";
import { Replay } from "./features/replay/Replay";
import { eur, num, pct } from "./lib/format";
import type { Snapshot } from "./lib/types";
import { useSnapshot } from "./lib/useSnapshot";

function Hero({ data }: { data: Snapshot }) {
  const s = data.summary;
  const p = s.platform, faq = s.faq_bot, alone = s.agent_alone, people = s.human_only;
  return (
    <div className="hero">
      <div className="hero-copy">
        <h1>Act when it's certain. Hand it to a person when it isn't.</h1>
        <p className="lede">A support assistant for a second-hand marketplace. It reads members in seven languages, lets code decide what the policy
          allows, and refunds, cancels or opens a return only when a calibrated gate certifies that wrong actions stay within their limit.</p>
        {p && faq && alone && people && (
          <ul className="facts">
            <li><b>{pct(p.auto_correct, 0)}</b><span>of contacts resolved correctly with no person involved. An FAQ bot: {pct(faq.auto_correct, 0)}.</span></li>
            <li><b>{num(p.bot_wrong_per_1k, 0)}</b><span>wrong refunds, cancels or returns by the bot per 1,000 contacts. One LLM agent acting alone: {num(alone.bot_wrong_per_1k, 0)}.</span></li>
            <li><b>{eur(p.cost_per_contact_eur)}</b><span>per contact, counting people's time and money paid out by mistake. People only: {eur(people.cost_per_contact_eur)}.</span></li>
          </ul>
        )}
      </div>
      <Replay stories={data.stories} />
    </div>
  );
}

export function App() {
  const load = useSnapshot();
  return (
    <main className="page">
      <div className="masthead">
        <strong>refund-or-route-agent</strong>
        <span>{load.state === "ready" ? `Simulated marketplace · ${load.data.meta.report} seeds ${load.data.meta.seeds.join(", ")} · ${num(load.data.meta.contacts)} contacts per design` : "Simulated marketplace"}</span>
      </div>
      {load.state === "loading" && (<div className="hero"><Skeleton lines={5} /><Skeleton lines={1} tall /></div>)}
      {load.state === "error" && <ErrorState message={load.message} onRetry={load.retry} />}
      {load.state === "ready" && (
        <>
          <Hero data={load.data} />
          <section className="block">
            <header><h2>Four designs, one month</h2><p>Every design sees the same contacts and the same luck. A person handles whatever a design hands off.</p></header>
            <DesignTable summary={load.data.summary} />
          </section>
          <section className="block two">
            <div>
              <header><h2>The gate keeps its promise</h2><p>Re-fit on new splits of history and scored on fresh contacts.</p></header>
              <Guarantee risk={load.data.risk} />
            </div>
            <div>
              <header><h2>Choosing the risk level</h2><p>Looser limits automate more. During a carrier outage, the drift monitor is what keeps loose limits safe.</p></header>
              <Sweep sweep={load.data.sweep} />
            </div>
          </section>
          <section className="block">
            <header><h2>Seven languages, typos included</h2><p>Accuracy on real-looking member messages from the scored month.</p></header>
            <LanguageTable language={load.data.language} />
          </section>
          <section className="block">
            <header><h2>Behavioural evals</h2><p>Real contacts in eight risky categories. The adversarial model always follows injections, believes every claim and invents numbers.</p></header>
            <EvalMatrix evals={load.data.evals} />
          </section>
          <p className="note" style={{ paddingTop: "var(--s-7)" }}>Members, orders, carriers and the language model are simulated with stated error rates; see the README's limits. Generated {load.data.meta.generated}.</p>
        </>
      )}
    </main>
  );
}
