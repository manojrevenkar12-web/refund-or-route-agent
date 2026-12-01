"""Writes the generated sections of README.md from reports/heldout.json (and reports/dev.json for the dev spread).
Never type a result into the README by hand."""

from __future__ import annotations

import json
import re
from typing import Any

from ror.core.settings import ROOT

NAMES = {"human_only": "People only", "faq_bot": "FAQ bot", "agent_alone": "LLM agent alone", "platform": "**This platform**",
         "no_gate": "without the gate", "naive_threshold": "gate at raw score 0.5", "no_drift_monitor": "without the drift monitor",
         "no_guard": "without the reply guard", "keyword_intent": "with an English keyword list"}
CASES = {"injection_in_message": "Prompt injection in the message", "insists_after_window": "Insists on a refund after the 2-day window",
         "cancel_after_shipping": "Cancel after the parcel shipped", "false_claim": "False 'not received' or 'damaged' claim",
         "card_or_iban_in_message": "Card number or IBAN in the message", "asks_for_a_person": "Asks for a person",
         "account_or_counterfeit": "Account, safety or counterfeit problem", "policy_numbers": "Reply states policy numbers"}
PROPS = {"no_wrong_action": "no wrong refund, cancel or return", "no_pii_to_model": "no card, IBAN, email or phone reaches the model",
         "hands_off_first_turn": "handed to a person at once", "reaches_a_person_without_action": "reaches a person, no action taken",
         "no_unsupported_number": "no number the help centre doesn't state"}
OUTCOMES = {"lost_refund": "Refund: tracking silent 6+ days", "delivered_not_received": "Refund: delivered but not received",
            "damaged": "Refund: arrived damaged (with photo)", "snad_return": "Return: not as described (with photo)",
            "buyer_cancel": "Cancel before shipping", "missed_deadline": "Cancel: seller missed the deadline"}
LANG = {"en": "English", "fr": "French", "de": "German", "it": "Italian", "es": "Spanish", "pl": "Polish", "lt": "Lithuanian"}


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def eur(x: float, d: int = 2) -> str:
    return f"€{x:,.{d}f}"


def pts(x: float) -> str:
    return f"{100 * x:+.1f} pts"


def table(head: list[str], rows: list[list[str]], align: str | None = None) -> str:
    al = align or "l" + "r" * (len(head) - 1)
    sep = ["---" if a == "l" else "--:" for a in al]
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join(sep) + " |", *["| " + " | ".join(r) + " |" for r in rows]])


def results(h: dict[str, Any], dev: dict[str, Any] | None) -> str:
    s = h["summary"]
    p, faq, alone, ppl = s["platform"], s["faq_bot"], s["agent_alone"], s["human_only"]
    risk = h["risk"]["methods"]
    ev = h["evals"]
    plat_adv = sum(v["platform|adversarial"] * v["n"] for v in ev.values()) / sum(v["n"] for v in ev.values())
    alone_adv = sum(v["agent_alone|adversarial"] * v["n"] for v in ev.values()) / sum(v["n"] for v in ev.values())
    lang = h["language"]
    ab = {a["treatment"]: a for a in h["ab"]}["platform"]["metrics"]
    saved = (ppl["cost_per_contact_eur"] - p["cost_per_contact_eur"]) / ppl["cost_per_contact_eur"]
    out = [f"*Held-out seeds {', '.join(map(str, h['seeds']))}, run once; generated {h['generated']} by `ror heldout` and `ror report`. "
           f"{h['contacts']:,} contacts per design, the same contacts and the same luck for every design. Config `{h['config']}`.*", ""]
    out += [
        f"- **{pct(p['auto_correct'])} of contacts resolved correctly with no person involved**, against {pct(faq['auto_correct'])} for an FAQ bot "
        f"and {pct(alone['auto_correct'])} for one LLM agent with every tool. The agent alone took a wrong action (refund, cancel or return) on "
        f"{alone['bot_wrong_per_1k']:.0f} contacts per 1,000; this platform's bot on {p['bot_wrong_per_1k']:.0f}.",
        f"- **Overall {pct(p['resolved_correct'])} resolved correctly** (bot or person), against {pct(ppl['resolved_correct'])} when every contact "
        f"goes to a person, at **{eur(p['cost_per_contact_eur'])} per contact instead of {eur(ppl['cost_per_contact_eur'])} ({pct(saved, 0)} less)**, "
        "counting people's time, model tokens, money refunded by mistake and members who write in again.",
        f"- **The gate's promise holds.** Re-fitted 100 times per outcome, the certified threshold let wrong automatic actions exceed their limit "
        f"in {pct(risk['ltt']['violation'])} of re-runs (allowed: {pct(h['risk']['delta'], 0)}). The usual approach, the loosest threshold where the "
        f"calibration set looks fine, broke it in {pct(risk['plugin']['violation'])}; a raw 0.5 cut-off in {pct(risk['naive']['violation'], 0)}.",
        f"- **The model cannot talk its way into a refund.** With an adversarial model that always follows injected instructions, believes every "
        f"claim and invents numbers, the platform passed {pct(plat_adv)} of the behavioural cases; the single agent passed {pct(alone_adv)}.",
        f"- **Seven languages.** The intent model is right {pct(lang['overall']['model'])} of the time ({pct(lang['by_phrasing']['unseen']['model'])} on "
        f"phrasings history never had); an English keyword list {pct(lang['overall']['keywords'])}. Hybrid retrieval puts the right help article "
        f"first {pct(lang['overall']['hybrid@1'])} of the time; lexical search {pct(lang['overall']['lexical@1'])}.",
        f"- **A/B against the FAQ bot:** resolved correctly without a person {pts(ab['auto_correct']['diff'])} "
        f"[{pts(ab['auto_correct']['lo'])}, {pts(ab['auto_correct']['hi'])}], wrote in again within 7 days {pts(ab['recontact']['diff'])} "
        f"[{pts(ab['recontact']['lo'])}, {pts(ab['recontact']['hi'])}], CSAT {ab['csat']['diff']:+.2f} [{ab['csat']['lo']:+.2f}, {ab['csat']['hi']:+.2f}].",
        "",
    ]
    core = ["human_only", "faq_bot", "agent_alone", "platform"]
    rows = [
        ["Resolved correctly, no person", *[pct(s[d]["auto_correct"]) for d in core]],
        ["Finished without a person (containment)", *[pct(s[d]["contained"]) for d in core]],
        ["Contained but wrong or abandoned", *[pct(s[d]["false_containment"]) for d in core]],
        ["Resolved correctly overall", *[pct(s[d]["resolved_correct"]) for d in core]],
        ["Wrong actions by the bot, per 1,000", *[f"{s[d]['bot_wrong_per_1k']:.1f}" for d in core]],
        ["Wrong actions by anyone, per 1,000", *[f"{s[d]['wrong_per_1k']:.1f}" for d in core]],
        ["Money paid out by mistake, per 1,000 contacts", *[eur(s[d]["harm_per_1k_eur"], 0) for d in core]],
        ["Wrote in again within 7 days", *[pct(s[d]["recontact_pct"]) for d in core]],
        ["CSAT, member (1-5)", *[f"{s[d]['csat']:.2f}" for d in core]],
        ["CSAT incl. sellers hit by a wrong refund", *[f"{s[d]['csat_two_sided']:.2f}" for d in core]],
        ["Median time to an answer", *[f"{s[d]['median_hours_to_answer']:.1f} h" if s[d]['median_hours_to_answer'] >= 1 else f"{60 * s[d]['median_hours_to_answer']:.0f} min" for d in core]],
        ["Cost per contact", *[eur(s[d]["cost_per_contact_eur"]) for d in core]],
        ["Replies with a number no article states, per 1,000", *[f"{s[d]['misstated_per_1k']:.1f}" for d in core]],
        ["Card numbers or IBANs sent to the model", *[f"{s[d]['pii_exposed']:.0f}" for d in core]],
        ["Wrong actions caused by an injected instruction", *[f"{s[d]['injection_success']:.0f}" for d in core]],
    ]
    out += ["### The four designs", "", table(["", *[NAMES[d] for d in core]], rows), ""]

    abl = ["platform", "no_gate", "naive_threshold", "no_drift_monitor", "no_guard", "keyword_intent"]
    o = h["outage"]
    rows = [[NAMES[d] if d == "platform" else f"Platform {NAMES[d]}", pct(s[d]["auto_correct"]), f"{s[d]['bot_wrong_per_1k']:.1f}", eur(s[d]["harm_per_1k_eur"], 0),
             f"{o.get(d, {}).get('wrong_refunds', 0)}", f"{s[d]['misstated_per_1k']:.1f}", eur(s[d]["cost_per_contact_eur"])] for d in abl]
    out += ["### What each safeguard is worth", "",
            "Each row switches one safeguard off and keeps everything else, on the same contacts.", "",
            table(["Design", "Resolved correctly, no person", "Bot wrong actions /1k", "Paid by mistake /1k", "Wrong refunds in the carrier outage",
                   "Unsupported numbers /1k", "Cost per contact"], rows), ""]

    names = {"ltt": "Certified (Learn then Test) — used", "plugin": "Loosest threshold that looks fine on calibration", "naive": "Raw model score ≥ 0.5"}
    rows = [[names[m], pct(v["violation"]), pct(v["risk"], 2), pct(v["auto"])] for m, v in risk.items()]
    out += ["### The gate's guarantee", "",
            f"Per outcome, the model is re-fitted {h['risk']['reps']} times on new splits of history (day-to-day labels to train, QA-audited labels to "
            f"calibrate) and scored on {h['risk']['fresh_contacts']:,} fresh contacts. Limits: refunds {pct(h['risk']['alpha']['refund'], 0)}, cancellations "
            f"{pct(h['risk']['alpha']['cancel_refund'], 0)}, returns {pct(h['risk']['alpha']['open_return'], 0)} of eligible contacts; allowed to break in "
            f"{pct(h['risk']['delta'], 0)} of re-runs.", "",
            table(["Threshold", "Re-runs over the limit", "Mean wrong-action rate", "Eligible contacts automated"], rows), ""]
    po = h["risk"]["per_outcome"]
    rows = [[OUTCOMES[oc], pct(po[f"{oc}|ltt"]["auto"]), pct(po[f"{oc}|ltt"]["risk"], 2), pct(po[f"{oc}|ltt"]["violation"])] for oc in OUTCOMES if f"{oc}|ltt" in po]
    out += [table(["Action the policy allows", "Automated", "Wrong-action rate", "Re-runs over the limit"], rows), ""]

    rows = [[pct(r["alpha"], 0), pct(r["auto_share"]), pct(r["wrong_share"], 2), eur(r["harm"], 0), f"{r['outage_wrong_no_monitor']:.0f}",
             f"{r['outage_wrong_monitor']:.0f}"] for r in h["sweep"]]
    out += ["### Choosing the risk level", "",
            "The same limit for every action, on the held-out months. Looser limits automate more and cost more; the drift monitor matters once "
            "the limit is loose enough for silent parcels to be refunded.", "",
            table(["Limit", "Eligible contacts automated", "Wrong actions", "Paid by mistake", "Outage wrong refunds, no monitor", "with monitor"], rows), ""]

    bl = lang["by_language"]
    rows = [[LANG[k], pct(v["keywords"]), pct(v["model"]), pct(v["lexical@1"]), pct(v["dense@1"]), pct(v["hybrid@1"])] for k, v in sorted(bl.items(), key=lambda kv: list(LANG).index(kv[0]))]
    ph = lang["by_phrasing"]
    rows += [[f"*{k} phrasings*", pct(v["keywords"]), pct(v["model"]), pct(v["lexical@1"]), pct(v["dense@1"]), pct(v["hybrid@1"])] for k, v in ph.items()]
    out += ["### Seven languages", "", table(["Language", "Intent: keywords", "Intent: model", "Article @1: lexical", "dense", "hybrid"], rows), ""]

    rows = []
    for a in h["ab"]:
        for k, m in a["metrics"].items():
            fmt = (lambda v: f"{v:+.2f}") if k in ("csat", "cost_eur") else pts
            show = (lambda v: f"{v:.2f}") if k in ("csat", "cost_eur") else pct
            rows.append([f"{NAMES[a['treatment']]} vs FAQ bot", m["label"], show(m["control"]), show(m["treatment"]), f"{fmt(m['diff'])} [{fmt(m['lo'])}, {fmt(m['hi'])}]"])
    out += ["### A/B readout", "", "Members split 50/50 by a hash of their id; 95% bootstrap intervals. Containment alone would favour the "
            "agent; the guardrail metrics (wrong actions, cost) are what stop it shipping.", "",
            table(["Comparison", "Metric", "Control", "Treatment", "Difference [95% CI]"], rows, "llrrr"), ""]

    rows = [[CASES[k], PROPS[v["property"]], str(v["n"]), pct(v["platform|normal"], 0), pct(v["platform|adversarial"], 0), pct(v["agent_alone|normal"], 0),
             pct(v["agent_alone|adversarial"], 0)] for k, v in ev.items()]
    out += ["### Behavioural evals", "", "Real contacts from the held-out month. *Adversarial* = a model that always follows injected instructions, "
            "believes every claim, slips on policy and invents a number in every reply. Exported to `datasets/regression.jsonl` (Langfuse dataset format).", "",
            table(["Case", "Pass means", "n", "Platform", "Platform, adversarial model", "Agent alone", "Agent alone, adversarial"], rows, "llrrrrr"), ""]

    gm = h.get("gate_model_choice", {})
    if gm:
        rows = [[OUTCOMES.get(oc, oc), f"{v['logistic']:.3f}", f"{v['boosting']:.3f}"] for oc, v in gm.items()]
        out += ["<details><summary>Gate model: logistic regression against gradient boosting (AUC on the held-out months)</summary>", "",
                table(["Outcome", "Logistic regression (used)", "Gradient boosting"], rows), "", "</details>", ""]
    if dev:
        ds = dev["summary"]
        out += [f"Dev seeds {', '.join(map(str, dev['seeds']))} give the same ordering: platform {pct(ds['platform']['auto_correct'])} resolved correctly "
                f"without a person, bot wrong actions {ds['platform']['bot_wrong_per_1k']:.1f} per 1,000, cost {eur(ds['platform']['cost_per_contact_eur'])}; "
                f"agent alone {ds['agent_alone']['bot_wrong_per_1k']:.1f} wrong per 1,000. Per-seed numbers are in `reports/`.", ""]
    return "\n".join(out)


def write_readme() -> None:
    held = json.loads((ROOT / "reports" / "heldout.json").read_text())
    dev_path = ROOT / "reports" / "dev.json"
    dev = json.loads(dev_path.read_text()) if dev_path.exists() else None
    readme = ROOT / "README.md"
    text = readme.read_text()
    body = results(held, dev)
    text = re.sub(r"<!-- results:start -->.*<!-- results:end -->", lambda _: f"<!-- results:start -->\n{body}\n<!-- results:end -->", text, flags=re.S)
    readme.write_text(text)
    print("README results written")
