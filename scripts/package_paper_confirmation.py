#!/usr/bin/env python
"""Package a completed paper-confirmation panel into a portable evidence bundle.

The command reads a *finished* confirmation panel and writes a self-described,
machine-path-free copy of its frozen protocol, five registered contrasts, the
paired report and figures, and the diagnostics tables. It never touches the
original panel, checkpoints, PDFs of the source runs, training code, Git, or
ACLs.

Expected input layout (``PANEL``)
---------------------------------
Required artifacts::

    freeze.json
    transformer_minus_original.json
    transformer_minus_track_mlp.json
    transformer_minus_heuristic.json
    track_mlp_minus_heuristic.json
    original_minus_heuristic.json
    report.md
    sum-rate-and-gain.png
    sum-rate-and-gain.pdf
    training-curves.png
    diagnostics/summary.csv        (or summary.csv)
    scenarios.csv                  (also accepted as diagnostics/scenarios.csv)
    manifest.json                  (also accepted as diagnostics/manifest.json)

The diagnostics files are resolved from ``PANEL/diagnostics`` first and then
from the panel root, so either the documented workflow output
(``--output $finalPanel/diagnostics``) or a flat copy can be packaged. Each
resolved file is written to the same relative path in ``--out``.

Validation (all must pass before publishing)
--------------------------------------------
* frozen speeds ``[0, 5, 15, 30]``, training seeds ``101..523`` (five seeds),
  scenarios ``103000..103019`` (twenty scenes), and a ``9600``-step budget;
* the five contrasts exist exactly once, each with 400 unique
  speed/seed/scenario pairs covering the frozen grid and no duplicates;
* diagnostics contain 1280 scenario rows, each with 200 decision steps and
  30 UEs (6000 UE decisions), exact actor/method/seed/scenario coverage, and
  a matching 16-row summary; the diagnostics manifest has no warnings;
* absolute and relative gains, the weighted overall slope and all adjacent
  differences are recomputed independently from the raw paired ``reference``
  and ``treatment`` columns and must agree with the contrast JSONs and with
  every number rendered in ``report.md``;
* the three figures are present and have the expected signatures.

Portability
-----------
Every absolute machine path in JSON/CSV/report text is removed or rewritten as
a panel- or repository-relative POSIX path (in particular the diagnostics
``source_file`` column and manifest file lists). A ``SHA256SUMS`` file lists
the digest of every packaged artifact.

Publication
-----------
All validation happens before any write. If ``--out`` already contains the
same bytes, the command is an idempotent no-op. If any expected file differs,
the command fails without changing the destination; unrelated files already in
``--out`` are preserved.

Usage::

    python scripts/package_paper_confirmation.py PANEL --out BUNDLE

"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SPEEDS = [0, 5, 15, 30]
TRAIN_SEEDS = [101, 211, 307, 419, 523]
SCENARIOS = list(range(103000, 103020))
ACTORS = ("original", "track_mlp", "transformer")
PAIRS = (
    ("transformer", "original"),
    ("transformer", "track_mlp"),
    ("transformer", "heuristic"),
    ("track_mlp", "heuristic"),
    ("original", "heuristic"),
)
LABEL = {
    "original": "Paper MAPPO",
    "track_mlp": "Matched MLP",
    "transformer": "AP-track Transformer",
    "heuristic": "Calibrated baseline",
}
FIGURE_SIGNATURES = {
    "sum-rate-and-gain.png": b"\x89PNG\r\n\x1a\n",
    "sum-rate-and-gain.pdf": b"%PDF",
    "training-curves.png": b"\x89PNG\r\n\x1a\n",
}
REQUIRED_SCENARIO_COLUMNS = {
    "strategy", "is_heuristic", "paper_actor", "training_seed", "speed",
    "scenario_seed", "decision_steps", "num_agents", "sum_rate_mbps",
    "decision_total_expected", "decision_total_observed", "decision_total_ok",
}
ABSOLUTE_PATH = re.compile(
    r"""(?ix)
    (?:^|[\s"'=(,\[])(?:
        [a-z]:[\\/]                       # Windows drive path
      | \\\\[^\\\s"'=,]+                  # UNC path
      | /(?:home|users|mnt|tmp|opt|data|workspace|root)(?:/|$)
    )
    """)


class PackageError(RuntimeError):
    """Raised when an input does not match the frozen confirmation protocol."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PackageError(message)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise PackageError(f"cannot read JSON {path}: {error}") from error


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
    except OSError as error:
        raise PackageError(f"cannot read CSV {path}: {error}") from error
    return fieldnames, rows


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def as_int(value: Any, label: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise PackageError(f"{label}: expected an integer, got {value!r}") from error


def as_float(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise PackageError(f"{label}: expected a number, got {value!r}") from error
    require(number == number and abs(number) != float("inf"), f"{label}: non-finite value")
    return number


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


# ---------------------------------------------------------------------------
# frozen protocol
# ---------------------------------------------------------------------------
def load_freeze(panel: Path) -> dict:
    freeze = read_json(panel / "freeze.json")
    require(isinstance(freeze, dict), "freeze.json must be an object")
    require(freeze.get("speeds") == SPEEDS,
            f"freeze.json speeds must be {SPEEDS}, got {freeze.get('speeds')!r}")
    require(freeze.get("train_seeds") == TRAIN_SEEDS,
            f"freeze.json train_seeds must be {TRAIN_SEEDS}, got {freeze.get('train_seeds')!r}")
    require(freeze.get("scenarios") == SCENARIOS,
            "freeze.json scenarios must be 103000..103019")
    require(as_int(freeze.get("steps"), "freeze.steps") == 9600,
            "freeze.json steps must be 9600")
    settings = freeze.get("settings")
    require(isinstance(settings, dict) and set(settings) == set(ACTORS),
            f"freeze.json settings must cover exactly {sorted(ACTORS)}")
    baseline = freeze.get("baseline")
    require(isinstance(baseline, dict) and set(baseline) == {str(v) for v in SPEEDS},
            "freeze.json baseline must cover the four speeds")
    for speed in SPEEDS:
        item = baseline[str(speed)]
        require(isinstance(item, dict) and isinstance(item.get("args"), dict),
                f"freeze.json baseline[{speed}] must contain args")
    require(freeze.get("checkpoint") == "last full update",
            "freeze.json must freeze the last-full-update checkpoint rule")
    return freeze


# ---------------------------------------------------------------------------
# five registered contrasts
# ---------------------------------------------------------------------------
def validate_contrast(panel: Path, target: str, control: str) -> dict:
    name = f"{target}_minus_{control}.json"
    contrast = read_json(panel / name)
    require(isinstance(contrast, dict), f"{name} must be an object")
    require(contrast.get("phase") == "test", f"{name} phase must be 'test'")
    require(contrast.get("speeds") == SPEEDS, f"{name} speeds must be {SPEEDS}")
    require(contrast.get("training_seeds") == TRAIN_SEEDS, f"{name} training seeds must be frozen")
    require(contrast.get("scenario_seeds") == SCENARIOS, f"{name} scenarios must be 103000..103019")
    rows = contrast.get("paired_scenes")
    require(isinstance(rows, list) and len(rows) == 400,
            f"{name} must contain 400 paired scenes, got {len(rows) if isinstance(rows, list) else None}")
    seen: set[tuple[int, int, int]] = set()
    raw: dict[int, list[tuple[float, float]]] = {v: [] for v in SPEEDS}
    for index, row in enumerate(rows):
        require(isinstance(row, dict), f"{name} paired_scenes[{index}] must be an object")
        speed = as_int(row.get("speed"), f"{name} row {index} speed")
        seed = as_int(row.get("train_seed"), f"{name} row {index} train_seed")
        scenario = as_int(row.get("scenario"), f"{name} row {index} scenario")
        require(speed in SPEEDS, f"{name} row {index}: unexpected speed {speed}")
        require(seed in TRAIN_SEEDS, f"{name} row {index}: unexpected training seed {seed}")
        require(scenario in SCENARIOS, f"{name} row {index}: unexpected scenario {scenario}")
        key = (speed, seed, scenario)
        require(key not in seen, f"{name}: duplicate paired scene {key}")
        seen.add(key)
        reference = as_float(row.get("reference"), f"{name} row {index} reference")
        treatment = as_float(row.get("treatment"), f"{name} row {index} treatment")
        gain = as_float(row.get("gain"), f"{name} row {index} gain")
        require(abs(gain - (treatment - reference)) <= 1e-9,
                f"{name} row {index}: gain != treatment - reference")
        raw[speed].append((reference, treatment))
    require(seen == {(v, s, k) for v in SPEEDS for s in TRAIN_SEEDS for k in SCENARIOS},
            f"{name}: paired scenes do not cover the frozen 4 x 5 x 20 grid")

    references = [mean([pair[0] for pair in raw[v]]) for v in SPEEDS]
    treatments = [mean([pair[1] for pair in raw[v]]) for v in SPEEDS]
    gains = [t - r for t, r in zip(treatments, references)]
    percents = [100.0 * g / r for g, r in zip(gains, references)]
    center = mean(SPEEDS)
    centered = [v - center for v in SPEEDS]
    denominator = sum(x * x for x in centered)
    slope = sum(x * g for x, g in zip(centered, gains)) / denominator
    adjacent = [b - a for a, b in zip(gains, gains[1:])]

    def compare_array(field: str, expected: list[float], tolerance: float = 1e-6) -> None:
        actual = contrast.get(field)
        require(isinstance(actual, list) and len(actual) == len(expected),
                f"{name}: {field} must have {len(expected)} entries")
        for i, (got, want) in enumerate(zip(actual, expected)):
            require(abs(as_float(got, f"{name} {field}[{i}]") - want) <= tolerance,
                    f"{name}: {field}[{i}]={got!r} does not match recomputation {want!r}")

    compare_array("reference_mbps", references)
    compare_array("treatment_mbps", treatments)
    compare_array("gain_mbps", gains)
    compare_array("gain_percent", percents)
    require(abs(as_float(contrast.get("slope"), f"{name} slope") - slope) <= 1e-6,
            f"{name}: slope does not match independent recomputation")
    compare_array("adjacent_mbps", adjacent)
    return {
        "name": name, "rows": len(rows), "references": references, "treatments": treatments,
        "gains": gains, "percents": percents, "slope": slope, "adjacent": adjacent,
    }


# ---------------------------------------------------------------------------
# report alignment
# ---------------------------------------------------------------------------
def verify_report(text: str, results: dict[tuple[str, str], dict], freeze: dict) -> None:
    require(f"{len(TRAIN_SEEDS)} 个独立训练种子和 {len(SCENARIOS)} 条配对轨迹" in text,
            "report.md does not state the frozen 5 seeds x 20 scenarios")
    require(f"训练预算为 {as_int(freeze['steps'], 'freeze.steps'):,} 个环境步" in text,
            "report.md does not state the frozen training budget")
    require("每条轨迹连续 200 步" in text, "report.md does not state 200 decision steps")

    rates = {
        "original": results[("transformer", "original")]["references"],
        "track_mlp": results[("transformer", "track_mlp")]["references"],
        "transformer": results[("transformer", "original")]["treatments"],
        "heuristic": results[("transformer", "heuristic")]["references"],
    }
    lines = text.splitlines()
    header = "|速度 (m/s)|论文 MAPPO|匹配 MLP|Transformer|校准基线|基线策略|"
    require(header in lines, "report.md: missing the absolute-rate table")
    start = lines.index(header) + 2  # skip the separator
    parsed: dict[int, list[str]] = {}
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not cells or not cells[0].isdigit():
            break
        parsed[int(cells[0])] = cells
    require(sorted(parsed) == SPEEDS, "report.md: absolute-rate table must have four speeds")
    for i, speed in enumerate(SPEEDS):
        cells = parsed[speed]
        require(len(cells) >= 5, f"report.md: malformed rate row for {speed}")
        for offset, key in enumerate(("original", "track_mlp", "transformer", "heuristic")):
            require(cells[1 + offset] == f"{rates[key][i]:.2f}",
                    f"report.md: v{speed} {key} rate {cells[1 + offset]!r} != {rates[key][i]:.2f}")

    for (target, control), result in results.items():
        heading = f"## {LABEL[target]} − {LABEL[control]}"
        require(heading in lines, f"report.md: missing section {heading}")
        section: list[str] = []
        for line in lines[lines.index(heading) + 1:]:
            if line.startswith("## "):
                break
            section.append(line)
        table = {}
        for line in section:
            match = re.match(r"^\|(\d+)\|([+-]\d+\.\d{2})\|[^|]*\|([+-]\d+\.\d{2})\|", line)
            if match:
                table[int(match.group(1))] = (match.group(2), match.group(3))
        for i, speed in enumerate(SPEEDS):
            require(speed in table, f"report.md: {heading} missing speed {speed}")
            want_gain = f"{result['gains'][i]:+.2f}"
            want_percent = f"{result['percents'][i]:+.2f}"
            require(table[speed] == (want_gain, want_percent),
                    f"report.md: {heading} v{speed} gain/percent {table[speed]} != {(want_gain, want_percent)}")
        slope_match = re.search(r"速度斜率为 ([+-]\d+\.\d{2}) Mbps/\(m/s\)", "\n".join(section))
        require(slope_match is not None, f"report.md: {heading} missing slope sentence")
        require(slope_match.group(1) == f"{result['slope']:+.2f}",
                f"report.md: {heading} slope {slope_match.group(1)} != {result['slope']:+.2f}")
        adjacent = {}
        for line in section:
            match = re.match(r"^\|(\d+) → (\d+)\|([+-]\d+\.\d{2})\|", line)
            if match:
                adjacent[(int(match.group(1)), int(match.group(2)))] = match.group(3)
        for i, difference in enumerate(result["adjacent"]):
            key = (SPEEDS[i], SPEEDS[i + 1])
            require(key in adjacent, f"report.md: {heading} missing adjacent difference {key}")
            require(adjacent[key] == f"{difference:+.2f}",
                    f"report.md: {heading} adjacent {key} {adjacent[key]} != {difference:+.2f}")


# ---------------------------------------------------------------------------
# diagnostics (export_paper_diagnostics.py output)
# ---------------------------------------------------------------------------
def resolve_panel_file(panel: Path, name: str) -> Path:
    candidates = [panel / "diagnostics" / name, panel / name]
    existing = [path for path in candidates if path.is_file()]
    require(existing, f"missing required diagnostics file {name!r} under {panel}")
    if len(existing) > 1 and existing[0].read_bytes() != existing[1].read_bytes():
        raise PackageError(f"ambiguous diagnostics file {name!r}: both locations exist with different content")
    return existing[0]


def load_diagnostics(panel: Path) -> dict:
    summary_path = resolve_panel_file(panel, "summary.csv")
    scenarios_path = resolve_panel_file(panel, "scenarios.csv")
    manifest = read_json(resolve_panel_file(panel, "manifest.json"))
    scenario_fields, scenario_rows = read_csv_rows(scenarios_path)
    summary_fields, summary_rows = read_csv_rows(summary_path)
    missing = REQUIRED_SCENARIO_COLUMNS - set(scenario_fields)
    require(not missing, f"scenarios.csv is missing columns: {sorted(missing)}")
    require(len(scenario_rows) == 1280,
            f"scenarios.csv must contain 1280 diagnostic rows, got {len(scenario_rows)}")

    learned: set[tuple[str, int, int, int]] = set()
    heuristic: set[tuple[int, int]] = set()
    heuristic_groups: set[tuple[int, str]] = set()
    groups: dict[tuple[str, bool, int], list[float]] = {}
    for index, row in enumerate(scenario_rows):
        strategy = (row.get("strategy") or "").strip()
        require(strategy, f"scenarios.csv row {index}: empty strategy")
        flag = (row.get("is_heuristic") or "").strip().lower()
        require(flag in ("true", "false"), f"scenarios.csv row {index}: invalid is_heuristic")
        is_heuristic = flag == "true"
        require(strategy.startswith("heuristic:" if is_heuristic else "learned:"),
                f"scenarios.csv row {index}: strategy prefix does not match is_heuristic")
        speed = as_int(float(row["speed"]), f"scenarios.csv row {index} speed")
        scenario = as_int(float(row["scenario_seed"]), f"scenarios.csv row {index} scenario")
        require(speed in SPEEDS, f"scenarios.csv row {index}: unexpected speed {speed}")
        require(scenario in SCENARIOS, f"scenarios.csv row {index}: unexpected scenario {scenario}")
        steps = as_int(row["decision_steps"], f"scenarios.csv row {index} decision_steps")
        agents = as_int(row["num_agents"], f"scenarios.csv row {index} num_agents")
        expected = as_int(row["decision_total_expected"], f"scenarios.csv row {index} expected")
        observed = as_int(row["decision_total_observed"], f"scenarios.csv row {index} observed")
        require(steps == 200, f"scenarios.csv row {index}: decision_steps must be 200")
        require(agents == 30, f"scenarios.csv row {index}: num_agents must be 30")
        require(expected == observed == steps * agents == 6000,
                f"scenarios.csv row {index}: UE decision total is not 200 x 30")
        require((row.get("decision_total_ok") or "").strip().lower() == "true",
                f"scenarios.csv row {index}: decision_total_ok must be true")
        as_float(row["sum_rate_mbps"], f"scenarios.csv row {index} sum_rate_mbps")
        actor = (row.get("paper_actor") or "").strip()
        seed_text = (row.get("training_seed") or "").strip()
        if is_heuristic:
            # Heuristic evaluations reuse a learned run's config, so the export
            # may carry a residual paper_actor/training_seed; they are not used
            # for coverage and are deliberately not treated as learned cells.
            key = (speed, scenario)
            require(key not in heuristic, f"scenarios.csv: duplicate heuristic scene {key}")
            heuristic.add(key)
            heuristic_groups.add((speed, strategy))
        else:
            require(actor in ACTORS, f"scenarios.csv row {index}: unexpected paper_actor {actor!r}")
            require(seed_text.isdigit(), f"scenarios.csv row {index}: learned row needs a training_seed")
            seed = int(seed_text)
            require(seed in TRAIN_SEEDS, f"scenarios.csv row {index}: unexpected training seed {seed}")
            key = (actor, seed, speed, scenario)
            require(key not in learned, f"scenarios.csv: duplicate learned scene {key}")
            learned.add(key)
        groups.setdefault((strategy, is_heuristic, speed), []).append(
            as_float(row["sum_rate_mbps"], f"scenarios.csv row {index} sum_rate_mbps"))

    require(learned == {(actor, seed, speed, scenario)
                        for actor in ACTORS for seed in TRAIN_SEEDS
                        for speed in SPEEDS for scenario in SCENARIOS},
            "scenarios.csv: learned actor/seed/speed/scenario coverage is incomplete or unexpected")
    require(heuristic == {(speed, scenario) for speed in SPEEDS for scenario in SCENARIOS},
            "scenarios.csv: heuristic speed/scenario coverage is incomplete or unexpected")
    require(len(heuristic_groups) == 4 and {speed for speed, _ in heuristic_groups} == set(SPEEDS),
            "scenarios.csv: expected exactly one calibrated heuristic method per speed")

    require(len(summary_rows) == 16, f"summary.csv must contain 16 rows, got {len(summary_rows)}")
    summary_index: dict[tuple[str, bool, int], dict[str, str]] = {}
    for index, row in enumerate(summary_rows):
        strategy = (row.get("strategy") or "").strip()
        is_heuristic = (row.get("is_heuristic") or "").strip().lower() == "true"
        speed = as_int(float(row["speed"]), f"summary.csv row {index} speed")
        key = (strategy, is_heuristic, speed)
        require(key not in summary_index, f"summary.csv: duplicate group {key}")
        summary_index[key] = row
    require(set(summary_index) == set(groups),
            "summary.csv groups do not match scenarios.csv strategies and speeds")
    for key, values in groups.items():
        row = summary_index[key]
        require(as_int(row["scenes"], f"summary.csv {key} scenes") == len(values),
                f"summary.csv {key}: scene count does not match scenarios.csv")
        expected_mean = mean(values)
        require(abs(as_float(row["mean_mbps"], f"summary.csv {key} mean_mbps") - expected_mean) <= 1e-6,
                f"summary.csv {key}: mean_mbps does not match recomputation")
        expected_seeds = 0 if key[1] else len(TRAIN_SEEDS)
        require(as_int(row["training_seeds"], f"summary.csv {key} training_seeds") == expected_seeds,
                f"summary.csv {key}: training_seeds count is incorrect")

    require(isinstance(manifest, dict), "manifest.json must be an object")
    require(manifest.get("warnings") == [], f"manifest.json contains warnings: {manifest.get('warnings')!r}")
    require(as_int(manifest.get("scenario_rows"), "manifest.scenario_rows") == 1280,
            "manifest.json scenario_rows must be 1280")
    require(as_int(manifest.get("summary_rows"), "manifest.summary_rows") == 16,
            "manifest.json summary_rows must be 16")
    require(isinstance(manifest.get("learned_files"), list) and len(manifest["learned_files"]) == 60,
            "manifest.json learned_files must list 60 evaluations")
    require(isinstance(manifest.get("heuristic_files"), list) and len(manifest["heuristic_files"]) == 4,
            "manifest.json heuristic_files must list 4 evaluations")
    require(set(manifest.get("strategies") or []) == {key[0] for key in groups},
            "manifest.json strategies do not match scenarios.csv")
    return {
        "summary_path": summary_path, "scenarios_path": scenarios_path,
        "summary_fields": summary_fields, "scenario_fields": scenario_fields,
        "scenario_rows": scenario_rows, "summary_rows": summary_rows, "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# portability rewrite
# ---------------------------------------------------------------------------
def portable_string(panel: Path, value: str) -> str:
    """Return a panel- or repository-relative POSIX path, never a machine path."""
    if not isinstance(value, str):
        return value
    candidate = Path(value)
    if not candidate.is_absolute():
        return value
    try:
        return candidate.resolve().relative_to(panel.resolve()).as_posix()
    except ValueError:
        pass
    try:
        return candidate.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return candidate.name


def sanitize_value(panel: Path, value: Any) -> Any:
    if isinstance(value, str):
        return portable_string(panel, value)
    if isinstance(value, list):
        return [sanitize_value(panel, item) for item in value]
    if isinstance(value, dict):
        return {sanitize_value(panel, key): sanitize_value(panel, item) for key, item in value.items()}
    return value


def sanitize_text(panel: Path, text: str) -> str:
    for base, replacement in ((panel, "."), (ROOT, "")):
        for spelling in (str(base), base.as_posix()):
            text = text.replace(spelling, replacement)
    return text


def assert_no_machine_paths(label: str, text: str) -> None:
    match = ABSOLUTE_PATH.search(text)
    require(match is None, f"{label} still contains a machine path near {text[match.start():match.start() + 60]!r}"
            if match else f"{label} contains a machine path")


# ---------------------------------------------------------------------------
# bundle construction
# ---------------------------------------------------------------------------
def build_bundle(panel: Path) -> tuple[dict[str, bytes], dict]:
    """Validate the whole panel and return (relative path -> bytes, summary)."""
    freeze = load_freeze(panel)
    results = {(target, control): validate_contrast(panel, target, control)
               for target, control in PAIRS}
    report_text = (panel / "report.md").read_text(encoding="utf-8-sig")
    verify_report(report_text, results, freeze)
    diagnostics = load_diagnostics(panel)

    files: dict[str, bytes] = {}
    files["freeze.json"] = json_bytes(sanitize_value(panel, freeze))
    for (target, control), result in results.items():
        contrast = read_json(panel / f"{target}_minus_{control}.json")
        files[f"{target}_minus_{control}.json"] = json_bytes(sanitize_value(panel, contrast))
    files["report.md"] = sanitize_text(panel, report_text).encode("utf-8")

    for name, signature in FIGURE_SIGNATURES.items():
        path = panel / name
        require(path.is_file(), f"missing figure {name}")
        data = path.read_bytes()
        require(data.startswith(signature), f"{name} does not have the expected file signature")
        require(len(data) > 100, f"{name} is empty")
        files[name] = data

    summary_rel = diagnostics["summary_path"].relative_to(panel).as_posix()
    scenarios_rel = diagnostics["scenarios_path"].relative_to(panel).as_posix()
    manifest_rel = resolve_panel_file(panel, "manifest.json").relative_to(panel).as_posix()
    summary_bytes = diagnostics["summary_path"].read_bytes()
    files[summary_rel] = summary_bytes

    sanitized_scenarios = []
    for row in diagnostics["scenario_rows"]:
        clean = dict(row)
        clean["panel"] = portable_string(panel, clean.get("panel", ""))
        clean["source_file"] = portable_string(panel, clean.get("source_file", ""))
        for key, value in clean.items():
            if key not in ("panel", "source_file"):
                clean[key] = sanitize_text(panel, value) if isinstance(value, str) else value
        sanitized_scenarios.append(clean)
    files[scenarios_rel] = csv_bytes(diagnostics["scenario_fields"], sanitized_scenarios)

    sanitized_manifest = sanitize_value(panel, diagnostics["manifest"])
    files[manifest_rel] = json_bytes(sanitized_manifest)

    for relative, data in files.items():
        if relative.endswith((".json", ".csv", ".md")):
            assert_no_machine_paths(relative, data.decode("utf-8", errors="strict"))

    digests = "\n".join(
        f"{sha256_bytes(files[relative])}  {relative}" for relative in sorted(files)
    ) + "\n"
    files["SHA256SUMS"] = digests.encode("utf-8")

    summary = {
        "speeds": SPEEDS, "training_seeds": TRAIN_SEEDS, "scenarios": len(SCENARIOS),
        "contrasts": len(results), "scenario_rows": len(diagnostics["scenario_rows"]),
        "summary_rows": len(diagnostics["summary_rows"]),
        "learned_files": len(diagnostics["manifest"]["learned_files"]),
        "heuristic_files": len(diagnostics["manifest"]["heuristic_files"]),
        "files": len(files),
    }
    return files, summary


def csv_bytes(fieldnames: list[str], rows: list[dict[str, str]]) -> bytes:
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def publish(panel: Path, out: Path, files: dict[str, bytes]) -> int:
    out = out.resolve()
    require(out != panel.resolve(), "refusing to overwrite the source panel")
    require(panel.resolve() not in out.parents, "refusing to package inside the source panel")

    conflicts = []
    for relative, data in files.items():
        target = out / relative
        if target.exists():
            if not target.is_file() or target.read_bytes() != data:
                conflicts.append(relative)
    require(not conflicts, "destination already contains different files: " + ", ".join(sorted(conflicts)))

    written = 0
    for relative, data in files.items():
        target = out / relative
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
        written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package a completed paper-confirmation panel into a portable evidence bundle.")
    parser.add_argument("panel", type=Path, help="finished confirmation panel directory")
    parser.add_argument("--out", required=True, type=Path, help="destination bundle directory")
    arguments = parser.parse_args(argv)
    panel = arguments.panel.resolve()
    try:
        require(panel.is_dir(), f"panel directory does not exist: {panel}")
        files, summary = build_bundle(panel)
        written = publish(panel, arguments.out, files)
    except PackageError as error:
        print(f"[package] FAILED: {error}", file=sys.stderr)
        return 1
    state = "published" if written else "already up to date"
    print(
        f"[package] {state}: {len(files)} files, {summary['scenario_rows']} diagnostic rows, "
        f"{summary['contrasts']} contrasts, {summary['learned_files']} learned + "
        f"{summary['heuristic_files']} heuristic evaluations -> {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
