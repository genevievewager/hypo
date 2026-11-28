"""Standard results.json (schema results-v1) and per-unit-of-analysis table, as defined in docs/specs/README.md
section 5. `write_results` validates before writing; nothing invalid reaches disk."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_VERSION = "results-v1"
HYPOTHESES = ("prediction", "transitions", "covariance", "coupling", "context")
ARMS = {"prediction": ("primary", "n8"), "transitions": ("primary", "n4"), "covariance": ("primary", "n7"),
        "coupling": ("primary", "n6"), "context": ("primary",)}
KINDS = ("data", "sim")
SPLITS = ("dev", "test", "sim")
DECISIONS = ("supported", "falsified", "inconclusive", "exploratory")
DIRECTIONS = ("greater", "less")
REQUIRED = {
    "schema_version": str, "hypothesis": str, "arm": str, "kind": str, "split": str, "run_id": str,
    "git_hash": (str, type(None)), "spec_commit": (str, type(None)), "split_version": str,
    "unit_rule_version": str, "unit_filter": str, "seeds": list, "sessions": list, "n_sessions": int,
    "n_animals": int, "n_units_total": int, "statistic": dict, "effect_size": dict, "control": dict,
    "decision": str, "per_unit_of_analysis": str, "deviations": list, "runtime_s": (int, float), "gpu": dict,
}
STATISTIC_REQUIRED = ("name", "units", "direction", "estimate", "ci95", "ci90", "p_one_sided", "sesoi",
                      "aggregation", "n_animals_predicted_sign")
PER_UNIT_COLUMNS = ("hypothesis", "arm", "split", "session", "animal", "region", "epoch_pair", "n_units",
                    "metric", "value", "control_value")


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _ci(x) -> bool:
    return isinstance(x, list) and len(x) == 2 and all(_is_num(v) for v in x) and x[0] <= x[1]


def validate_results(r: dict[str, Any]) -> list[str]:
    """List of problems; empty means valid."""
    err = []
    for k, t in REQUIRED.items():
        if k not in r:
            err.append(f"missing {k}")
        elif not isinstance(r[k], t) or (t is int and isinstance(r[k], bool)):
            err.append(f"{k} has type {type(r[k]).__name__}")
    if err:
        return err
    if r["schema_version"] != SCHEMA_VERSION:
        err.append(f"schema_version must be {SCHEMA_VERSION}")
    if r["hypothesis"] not in HYPOTHESES:
        err.append(f"unknown hypothesis {r['hypothesis']!r}")
    elif r["arm"] not in ARMS[r["hypothesis"]]:
        err.append(f"arm {r['arm']!r} not in {ARMS[r['hypothesis']]}")
    if r["kind"] not in KINDS:
        err.append(f"kind must be one of {KINDS}")
    if r["split"] not in SPLITS:
        err.append(f"split must be one of {SPLITS}")
    if (r["kind"] == "sim") != (r["split"] == "sim"):
        err.append("kind 'sim' goes with split 'sim' and vice versa")
    if r["decision"] not in DECISIONS:
        err.append(f"decision must be one of {DECISIONS}")
    if r["split"] == "test" and not r["spec_commit"]:
        err.append("test runs need spec_commit (the analysis-plan lock)")
    if r["split"] == "dev" and r["decision"] != "exploratory":
        err.append("dev runs must have decision 'exploratory'")
    if f"-{r['split']}-" not in r["run_id"]:
        err.append(f"run_id must contain '-{r['split']}-'")
    if r["kind"] == "data" and r["n_sessions"] != len(r["sessions"]):
        err.append("n_sessions != len(sessions)")
    s = r["statistic"]
    for k in STATISTIC_REQUIRED:
        if k not in s:
            err.append(f"statistic missing {k}")
    if not err:
        if s["direction"] not in DIRECTIONS:
            err.append(f"statistic.direction must be one of {DIRECTIONS}")
        for k in ("ci95", "ci90"):
            if not _ci(s[k]):
                err.append(f"statistic.{k} must be [lo, hi] with lo <= hi")
        for k in ("estimate", "sesoi", "p_one_sided"):
            if not _is_num(s[k]) or (isinstance(s[k], float) and math.isnan(s[k]) and k != "estimate"):
                err.append(f"statistic.{k} must be a number")
        if _is_num(s["p_one_sided"]) and not 0 <= s["p_one_sided"] <= 1:
            err.append("statistic.p_one_sided must be in [0, 1]")
    for block in ("effect_size", "control"):
        for k in ("name", "estimate", "ci95"):
            if k not in r[block]:
                err.append(f"{block} missing {k}")
    if "passed" not in r["control"]:
        err.append("control missing passed")
    for k in ("device", "memory_fraction_cap"):
        if k not in r["gpu"]:
            err.append(f"gpu missing {k}")
    if _is_num(r["gpu"].get("memory_fraction_cap")) and r["gpu"]["memory_fraction_cap"] > 0.4:
        err.append("gpu.memory_fraction_cap above 0.4")
    return err


def validate_per_unit_table(df: pd.DataFrame) -> list[str]:
    missing = [c for c in PER_UNIT_COLUMNS if c not in df.columns]
    return [f"per-unit table missing columns {missing}"] if missing else []


def write_results(run_dir: str | Path, results: dict[str, Any], per_unit: pd.DataFrame | None = None) -> Path:
    """Validate, then write results.json (and the per-unit table named in per_unit_of_analysis, if given)."""
    err = validate_results(results)
    if per_unit is not None:
        err += validate_per_unit_table(per_unit)
    if err:
        raise ValueError("invalid results: " + "; ".join(err))
    run_dir = Path(run_dir)
    if per_unit is not None:
        per_unit.to_csv(run_dir / results["per_unit_of_analysis"], index=False)
    p = run_dir / "results.json"
    p.write_text(json.dumps(results, indent=2))
    return p


def load_results(path: str | Path) -> dict[str, Any]:
    r = json.loads(Path(path).read_text())
    err = validate_results(r)
    if err:
        raise ValueError(f"{path}: " + "; ".join(err))
    return r
