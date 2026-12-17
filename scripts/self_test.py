"""Local checks. Only Python 3.12+ standard library is needed. No training."""
import ast
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import handoff as h
from prepare import ROOT, SPLITS


class HandoffTests(unittest.TestCase):
    def test_plan(self):
        rows = h.jobs()
        self.assertEqual(len(rows), 9)
        self.assertEqual([j["tag"] for j in rows[:3]], [
            "Kion-C-32-02", "ML20-B-32-01", "ML20-C-32-01"])
        for j in rows:
            args = h.commands(j)[0]
            for opt in ("--seed", "--workers", "--attempt", "--group"):
                self.assertEqual(args[args.index(opt)+1], j[opt[2:]])
        self.assertEqual([(j["seed"], j["model"]) for j in rows[3:]],
                         [(str(s), m) for s in (32,42,52) for m in "BC"])

    def test_report(self):
        def table(name):
            with (ROOT / "analysis" / name).open(encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))
        tbl = table("paper_comparison.csv")
        done = {r["run"]:r for r in tbl if r["run"]}
        refs = table("verified_runs.csv")
        self.assertEqual((len(tbl), len(done), len(refs)), (69,24,37))
        self.assertEqual({r["run"] for r in refs if r["kind"] == "main"}, set(done))
        self.assertEqual([r["run"] for r in refs if r["kind"]=="partial"], ["Kion-C-32-01"])
        for row in refs:
            self.assertLess(float(row["max_metric_error"]),1e-10)
            if row["run"] in done:
                self.assertAlmostEqual(float(row["ndcg@10"]),float(done[row["run"]]["N"]),places=10)

    def test_dispatch(self):
        for host, count in [("A",8), ("B",1)]:
            rows = [j for j in h.jobs() if j["host"] == host]
            calls = {}
            def run(j, card, until):
                calls[j["tag"]] = card
                return True
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                for name in ("audit", "kion_r_time_split", "ml_20m_time_split"):
                    (base/(name+".json")).write_text("{}")
                with mock.patch.multiple(h, AUDIT=base, ROOT=base, RUNS=base, check_code=mock.Mock(),
                                         summary=mock.Mock(),run_one=run), mock.patch.dict(
                        sys.modules,{"torch":mock.Mock(cuda=mock.Mock(device_count=lambda:2))}):
                    h.execute(host,rows,int(h.time.time())+7*3600)
            self.assertEqual(len(calls),count)
            if host=="A":
                self.assertEqual(calls["Kion-C-32-02"],"0")
                self.assertEqual(calls["ML20-B-32-01"],"1")
                self.assertEqual(len({v for k,v in calls.items() if k.startswith("BA-")}),1)

    def test_scripts(self):
        for path in (ROOT/"scripts").glob("*.py"):
            ast.parse(path.read_text(encoding="utf8"),filename=str(path))
        self.assertEqual(set(SPLITS), set(h.SPLIT.values()))


if __name__=="__main__":
    unittest.main()
