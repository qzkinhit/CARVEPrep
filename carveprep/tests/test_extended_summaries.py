"""Test grouped summaries and paired comparisons."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
F2_FIELDS = ["dataset", "seed", "train_seed", "method", "tag", "error_type", "status", "test_acc", "balanced_acc",
             "ref_acc"]


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _f2_rows(method: str, tag: str, seeds, base: float, rng) -> list[dict]:
    rows = []
    for table in ("adult", "beers"):
        for seed in seeds:
            for ts in range(3):
                acc = base + 0.01 * rng.standard_normal()
                rows.append({"dataset": table, "seed": seed, "train_seed": ts, "method": method, "tag": tag,
                             "error_type": "mixture", "status": "ok", "test_acc": acc, "balanced_acc": acc,
                             "ref_acc": acc})
    return rows


def _run_summary(out_root: Path, dest: Path, *extra: str) -> None:
    subprocess.run([sys.executable, str(REPO / "tools" / "summarize_runs.py"), "--out_root", str(out_root),
                    "--dest", str(dest), "--plain_tags", "ms", "--boot", "400", *extra], check=True,
                   capture_output=True)


def _pair_line(md: Path, a: str, b: str, section: str) -> str:
    current = None
    for line in md.read_text().splitlines():
        if line.startswith("### "):
            current = line
        elif current == section and line.startswith(f"| {a} | {b} |"):
            return line
    raise AssertionError(f"no line for {a} - {b} under {section}")


def test_call_rng_depends_only_on_its_parts():
    from tools.summarize_runs import call_rng
    a = call_rng(0, "g", "test_acc", "mean3", "carveprep", "nofix").integers(0, 10**9, 5)
    b = call_rng(0, "g", "test_acc", "mean3", "carveprep", "nofix").integers(0, 10**9, 5)
    c = call_rng(0, "g", "test_acc", "mean3", "carveprep", "jellyfish").integers(0, 10**9, 5)
    d = call_rng(1, "g", "test_acc", "mean3", "carveprep", "nofix").integers(0, 10**9, 5)
    assert (a == b).all() and not (a == c).all() and not (a == d).all()


def test_interval_unchanged_when_groups_and_pairs_are_added(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "runs"
    _write_csv(root / "g1" / "j1" / "f2" / "raw.csv", F2_FIELDS,
               _f2_rows("carveprep", "ms", range(5), 0.80, rng) + _f2_rows("nofix", "ms", range(5), 0.75, rng))
    (tmp_path / "pairs_a.json").write_text('{"g1": [["carveprep", "nofix"]]}')
    _run_summary(root, tmp_path / "a", "--groups", "g1", "--pairs_file", str(tmp_path / "pairs_a.json"))
    _write_csv(root / "g2" / "j2" / "f2" / "raw.csv", F2_FIELDS,
               _f2_rows("carveprep", "x", range(5), 0.82, rng) + _f2_rows("jellyfish", "ms", range(5), 0.70, rng))
    (tmp_path / "pairs_b.json").write_text('{"g1": [["carveprep", "jellyfish"], ["carveprep", "nofix"]], '
                                           '"g2": [["carveprep[x]", "nofix"]]}')
    _run_summary(root, tmp_path / "b", "--groups", "g1", "g2", "--pairs_file", str(tmp_path / "pairs_b.json"))
    section = "### paired differences A - B, test_acc, mean3"
    line_a = _pair_line(tmp_path / "a" / "summary_g1.md", "carveprep", "nofix", section)
    line_b = _pair_line(tmp_path / "b" / "summary_g1.md", "carveprep", "nofix", section)
    assert line_a == line_b


def test_held_out_seeds_stay_in_their_groups(tmp_path):
    rng = np.random.default_rng(1)
    root = tmp_path / "runs"
    _write_csv(root / "main" / "j" / "f2" / "raw.csv", F2_FIELDS,
               _f2_rows("carveprep", "ms", range(5), 0.80, rng) + _f2_rows("nofix", "ms", range(5), 0.70, rng))
    _write_csv(root / "fresh" / "j" / "f2" / "raw.csv", F2_FIELDS,
               _f2_rows("carveprep", "ms", range(5, 10), 0.90, rng) + _f2_rows("nofix", "ms", range(5, 10), 0.60, rng))
    (tmp_path / "pairs.json").write_text('{"main": [["carveprep", "nofix"]], "fresh": [["carveprep", "nofix"]]}')
    _run_summary(root, tmp_path / "out", "--groups", "main", "fresh", "--pairs_file", str(tmp_path / "pairs.json"),
                 "--held_out_seeds", "5", "6", "7", "8", "9", "--held_out_groups", "fresh")
    section = "### paired differences A - B, test_acc, mean3"
    for group, expected in (("main", 0.10), ("fresh", 0.30)):
        cells = [c.strip() for c in _pair_line(tmp_path / "out" / f"summary_{group}.md", "carveprep", "nofix",
                                               section).strip("|").split("|")]
        assert float(cells[2]) == pytest.approx(expected, abs=0.02)
        assert cells[4] == "10/0/0" and cells[6].count("(5)") == 2


def test_ablation_lane_and_placement_groups(tmp_path):
    rng = np.random.default_rng(2)
    root = tmp_path / "runs"
    f5 = []
    for variant, base in (("four_actions", 0.8), ("two_actions", 0.7)):
        for r in _f2_rows(variant, "abl", [0], base, rng):
            r["variant"] = r.pop("method")
            f5.append(r)
    _write_csv(root / "abl" / "job" / "f5" / "raw.csv", [f for f in F2_FIELDS if f != "method"] + ["variant"], f5)
    fields = ["run_id", "dataset", "seed", "train_seed", "method", "tag", "encoder", "placement", "m_cells", "n_kept",
              "kappa", "eta", "test_acc", "ref_acc", "status"]
    rows = []
    for ms in range(2):
        rows.append({"run_id": f"mixed_m{ms}", "dataset": "flights", "seed": 0, "train_seed": ms, "method": "mixed_91",
                     "tag": "pl", "encoder": "c6", "placement": "", "m_cells": 0, "n_kept": 252, "kappa": 0.5,
                     "eta": 1.0, "test_acc": 0.55, "ref_acc": 0.5, "status": "ok"})
        for p, acc in enumerate((0.50, 0.55, 0.60)):
            rows.append({"run_id": f"p{p}_m{ms}", "dataset": "flights", "seed": 0, "train_seed": ms,
                         "method": "gt_placement_91", "tag": "pl", "encoder": "c6", "placement": p, "m_cells": 217,
                         "n_kept": 252, "kappa": 0.4, "eta": 1.0, "test_acc": acc, "ref_acc": 0.5, "status": "ok"})
    _write_csv(root / "pl" / "job" / "placement" / "raw.csv", fields, rows)
    (tmp_path / "pairs.json").write_text('{"abl": [["two_actions[abl]", "four_actions[abl]"]]}')
    _run_summary(root, tmp_path / "out", "--groups", "abl", "pl", "--pairs_file", str(tmp_path / "pairs.json"))
    abl = (tmp_path / "out" / "summary_abl.md").read_text()
    assert "| two_actions[abl] | four_actions[abl] |" in abl
    pl = (tmp_path / "out" / "summary_pl.md").read_text()
    assert "| all | mixed_91 |  | 6 | 0.5000 | 0.5500 | 0.6000 |" in pl and "2/2/2 |" in pl


def test_tep_scenario_ranking_counts_ties_as_first(tmp_path):
    fields = ["dataset", "seed", "train_seed", "method", "status", "balanced_acc"]
    values = {"tep/fault01": {"carveprep": 0.9, "nofix": 0.9, "clean": 1.0},
              "tep/fault02": {"carveprep": 0.8, "nofix": 0.7, "clean": 1.0},
              "tep/fault03": {"carveprep": 0.6, "nofix": 0.7, "clean": 1.0}}
    rows = [{"dataset": d, "seed": 0, "train_seed": ts, "method": m, "status": "ok", "balanced_acc": v}
            for d, per in values.items() for m, v in per.items() for ts in range(3)]
    _write_csv(tmp_path / "e" / "j" / "f2" / "raw.csv", fields, rows)
    out = subprocess.run([sys.executable, str(REPO / "tools" / "tep_scenario_ranking.py"), "--raw",
                          str(tmp_path / "e" / "*" / "f2" / "raw.csv")], check=True, capture_output=True, text=True).stdout
    assert "First or tied first: 2 of 3 scenarios (strictly first 1, tied first 1)." in out
    assert "| carveprep | 0.7667 |" in out


def test_action_rule_matches_the_allocator():
    from tools.adopted_actions import real_allocator, value_rule
    rng = np.random.default_rng(3)
    n = 200
    rec = pd.DataFrame({"v_retain": 0.0, "v_downweight": rng.normal(size=n), "v_repair": rng.normal(size=n),
                        "v_delete": rng.normal(size=n), "record_score": rng.random(n),
                        "n_suspect": rng.integers(0, 3, n), "n_gated": rng.integers(0, 2, n),
                        "label_contradicted": rng.random(n) < 0.3})
    for f in (0.1, 0.3):
        rule, act, contradicted = value_rule(rec, f)
        assert (rule == real_allocator(rec, f, "full")).all()
        assert (rule[act & contradicted] == 3).all() and (rule[~act] == 0).all()


def test_transfer_bootstrap_on_identical_predictions_is_zero(tmp_path):
    from tools.consumers.transfer_summary import boot_diff
    for method in ("carveprep", "nofix"):
        d = tmp_path / "adult" / "seed0" / method
        d.mkdir(parents=True)
        np.savez(d / "xgboost_ms0.npz", y_true=np.array(["a", "b", "a", "b"]), y_pred=np.array(["a", "b", "b", "b"]))
    point, lo, hi = boot_diff(tmp_path, "xgboost", {"adult": [0]}, "carveprep", "nofix", [0], reps=50)
    assert point == lo == hi == 0.0
