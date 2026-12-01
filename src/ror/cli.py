"""Command line: ror dev | heldout | report | snapshot | sql | serve | langfuse."""

from __future__ import annotations

import argparse
import sys

from ror.core.settings import ROOT, load_yaml


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ror")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="all experiments on the dev seeds")
    d.add_argument("--quick", action="store_true", help="core designs only, no side experiments")
    d.add_argument("--seeds", type=int, nargs="*")
    h = sub.add_parser("heldout", help="run the held-out seeds once")
    h.add_argument("--force", action="store_true")
    sub.add_parser("report", help="write the generated README sections")
    sub.add_parser("snapshot", help="dashboard data for ui/public/snapshot.json")
    q = sub.add_parser("sql", help="run sql/*.sql on a report's sample with DuckDB")
    q.add_argument("--report", default="heldout")
    s = sub.add_parser("serve", help="HTTP API on port 8820, trained on dev seed 1")
    s.add_argument("--port", type=int, default=8820)
    sub.add_parser("langfuse", help="upload datasets/regression.jsonl to Langfuse when keys are set")
    a = p.parse_args(argv)

    if a.cmd == "dev":
        from ror.lab.experiments import run

        run("dev" if not a.quick else "dev_quick", a.seeds or load_yaml("world.yaml")["seeds"]["dev"], quick=a.quick)
    elif a.cmd == "heldout":
        from ror.lab.experiments import run

        if (ROOT / "reports" / "heldout.lock").exists() and not a.force:
            print("held-out already ran once; its lock is in reports/heldout.lock")
            return 1
        run("heldout", load_yaml("world.yaml")["seeds"]["heldout"])
    elif a.cmd == "report":
        from ror.lab.report import write_readme

        write_readme()
    elif a.cmd == "snapshot":
        from ror.lab.snapshot import write_snapshot

        write_snapshot()
    elif a.cmd == "sql":
        import duckdb
        import pandas as pd

        conversations = pd.read_csv(ROOT / "reports" / f"{a.report}_sample.csv.gz")  # noqa: F841  (DuckDB reads the local frame)
        for f in sorted((ROOT / "sql").glob("*.sql")):
            print(f"-- {f.name}")
            print(duckdb.sql(f.read_text()).df().to_string(index=False))
    elif a.cmd == "serve":
        import uvicorn

        from ror.lab.serve import app_for_demo

        uvicorn.run(app_for_demo(), host="0.0.0.0", port=a.port)
    elif a.cmd == "langfuse":
        from ror.lab.evalrun import push_to_langfuse

        print(f"uploaded {push_to_langfuse()} items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
