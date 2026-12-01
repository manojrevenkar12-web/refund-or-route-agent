import type { Snapshot } from "../../lib/types";
import { LANGUAGE, pct } from "../../lib/format";

const ORDER = ["en", "fr", "de", "it", "es", "pl", "lt"];

export function LanguageTable({ language }: { language: Snapshot["language"] }) {
  const rows = ORDER.filter((k) => language.by_language[k]).map((k) => [LANGUAGE[k], language.by_language[k]] as const);
  const ph = Object.entries(language.by_phrasing);
  return (
    <table className="data">
      <thead>
        <tr><th scope="col">Language</th><th scope="col">Intent: English keywords</th><th scope="col">Intent: model</th><th scope="col">Right article first: lexical</th><th scope="col">hybrid</th></tr>
      </thead>
      <tbody>
        {[...rows, ...ph.map(([k, v]) => [`${k[0].toUpperCase()}${k.slice(1)} phrasings`, v] as const)].map(([name, v]) => (
          <tr key={name}><td>{name}</td><td>{pct(v.keywords, 0)}</td><td><b>{pct(v.model, 0)}</b></td><td>{pct(v["lexical@1"], 0)}</td><td><b>{pct(v["hybrid@1"], 0)}</b></td></tr>
        ))}
      </tbody>
    </table>
  );
}
