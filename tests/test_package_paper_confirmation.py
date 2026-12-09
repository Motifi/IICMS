"""Synthetic tests for the portable paper-confirmation packager."""
import csv
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

from scripts import package_paper_confirmation as pkg

SPEEDS = [0, 5, 15, 30]
SEEDS = [101, 211, 307, 419, 523]
SCENARIOS = list(range(103000, 103020))
ACTORS = ("original", "track_mlp", "transformer")
PAIRS = (
    ("transformer", "original"),
    ("transformer", "track_mlp"),
    ("transformer", "heuristic"),
    ("track_mlp", "heuristic"),
    ("original", "heuristic"),
)
HEURISTIC_ACTION = {0: "CB_L5", 5: "CB_L5", 15: "CB_L5", 30: "NC"}
LABEL = pkg.LABEL


def rate(actor, speed, seed, scenario):
    base = 1000.0 + 20.0 * speed + (seed % 10) + 0.1 * (scenario - 103000)
    if actor == "original":
        return base
    if actor == "track_mlp":
        return base + 5.0 + speed + 0.01 * (scenario - 103000)
    if actor == "transformer":
        return base + 10.0 + 2.0 * speed + 0.02 * (scenario - 103000)
    if actor == "heuristic":
        return 900.0 + 17.0 * speed + 0.05 * (scenario - 103000)
    raise ValueError(actor)


def summarise(rows):
    references, treatments, gains = [], [], []
    for speed in SPEEDS:
        subset = [row for row in rows if row["speed"] == speed]
        reference = sum(row["reference"] for row in subset) / len(subset)
        treatment = sum(row["treatment"] for row in subset) / len(subset)
        references.append(reference)
        treatments.append(treatment)
        gains.append(treatment - reference)
    percents = [100.0 * gain / reference for gain, reference in zip(gains, references)]
    center = sum(SPEEDS) / len(SPEEDS)
    centered = [speed - center for speed in SPEEDS]
    denominator = sum(value * value for value in centered)
    slope = sum(x * gain for x, gain in zip(centered, gains)) / denominator
    adjacent = [b - a for a, b in zip(gains, gains[1:])]
    return {
        "reference_mbps": references, "treatment_mbps": treatments, "gain_mbps": gains,
        "gain_percent": percents, "slope": slope, "adjacent_mbps": adjacent,
    }


def contrast(target, control):
    rows = []
    for speed in SPEEDS:
        for seed in SEEDS:
            for scenario in SCENARIOS:
                reference = rate(control, speed, seed, scenario)
                treatment = rate(target, speed, seed, scenario)
                rows.append(dict(speed=speed, train_seed=seed, scenario=scenario,
                                 reference=reference, treatment=treatment,
                                 gain=treatment - reference))
    summary = summarise(rows)
    return {
        "speeds": SPEEDS, "training_seeds": SEEDS, "scenario_seeds": SCENARIOS, "phase": "test",
        "paired_scenes": rows,
        **summary,
        "gain_ci95": [[0.0, 0.0] for _ in SPEEDS],
        "gain_percent_ci95": [[0.0, 0.0] for _ in SPEEDS],
        "slope_ci95": [0.0, 0.0],
        "adjacent_ci95": [[0.0, 0.0] for _ in range(3)],
        "adjacent_familywise_ci95": [[0.0, 0.0] for _ in range(3)],
        "mean_gain": sum(summary["gain_mbps"]) / len(SPEEDS),
        "mean_gain_ci95": [0.0, 0.0],
    }


def build_report(contrasts, steps=9600):
    lines = [
        "# 合成确认测试", "",
        f"每档速度使用 {len(SEEDS)} 个独立训练种子和 {len(SCENARIOS)} 条配对轨迹。"
        "每条轨迹连续 200 步，累计 100 秒。"
        f"训练预算为 {steps:,} 个环境步。主指标为实际交付、JT 去重后的系统 Sum Rate。",
        "", "|速度 (m/s)|论文 MAPPO|匹配 MLP|Transformer|校准基线|基线策略|",
        "|---:|---:|---:|---:|---:|---|",
    ]
    arrays = {
        "original": contrasts[("transformer", "original")]["reference_mbps"],
        "track_mlp": contrasts[("transformer", "track_mlp")]["reference_mbps"],
        "transformer": contrasts[("transformer", "original")]["treatment_mbps"],
        "heuristic": contrasts[("transformer", "heuristic")]["reference_mbps"],
    }
    for i, speed in enumerate(SPEEDS):
        lines.append("|" + f"{speed}|" + "|".join(
            f"{arrays[key][i]:.2f}" for key in ("original", "track_mlp", "transformer", "heuristic"))
            + "|fixed|")
    for (target, control), summary in contrasts.items():
        lines.extend(["", f"## {LABEL[target]} − {LABEL[control]}", "",
                      "|速度 (m/s)|Δ Mbps|配对 95% 区间|相对差 %|相对差 95% 区间 (%)|",
                      "|---:|---:|---:|---:|---:|"])
        for i, speed in enumerate(SPEEDS):
            interval = "[0.00, 0.00]"
            lines.append(f"|{speed}|{summary['gain_mbps'][i]:+.2f}|{interval}|"
                         f"{summary['gain_percent'][i]:+.2f}|{interval}|")
        lines.extend(["", f"速度斜率为 {summary['slope']:+.2f} Mbps/(m/s)，配对 95% 区间 [0.00, 0.00]。", "",
                      "|相邻速度 (m/s)|Δ 变化 (Mbps)|同时 95% 区间（Bonferroni）|", "|---|---:|---:|"])
        for i, difference in enumerate(summary["adjacent_mbps"]):
            lines.append(f"|{SPEEDS[i]} → {SPEEDS[i + 1]}|{difference:+.2f}|[0.00, 0.00]|")
    return "\n".join(lines) + "\n"


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def scenario_rows(panel):
    rows = []
    for actor in ACTORS:
        for speed in SPEEDS:
            for seed in SEEDS:
                for scenario in SCENARIOS:
                    rows.append({
                        "strategy": f"learned:{actor}:share=0:peer=0", "is_heuristic": "False",
                        "paper_actor": actor, "training_seed": str(seed), "speed": f"{speed}.0",
                        "scenario_seed": str(scenario), "decision_steps": "200", "num_agents": "30",
                        "sum_rate_mbps": f"{rate(actor, speed, seed, scenario):.6f}",
                        "decision_total_expected": "6000", "decision_total_observed": "6000",
                        "decision_total_ok": "True",
                        "panel": str(panel), "source_file": str(
                            panel / f"final_{actor}" / f"v{speed}" / f"{actor}_s{seed}" / "evaluation.json"),
                    })
    for speed in SPEEDS:
        for scenario in SCENARIOS:
            rows.append({
                "strategy": f"heuristic:fixed_action:fixed_{HEURISTIC_ACTION[speed]}",
                "is_heuristic": "True", "paper_actor": "original", "training_seed": "101", "speed": f"{speed}.0",
                "scenario_seed": str(scenario), "decision_steps": "200", "num_agents": "30",
                "sum_rate_mbps": f"{rate('heuristic', speed, 0, scenario):.6f}",
                "decision_total_expected": "6000", "decision_total_observed": "6000",
                "decision_total_ok": "True",
                "panel": str(panel), "source_file": str(panel / "heuristic_v0" / "run1.json"),
            })
    return rows


def summary_rows(rows):
    groups = {}
    for row in rows:
        key = (row["strategy"], row["is_heuristic"], int(float(row["speed"])))
        groups.setdefault(key, []).append(float(row["sum_rate_mbps"]))
    output = []
    for (strategy, flag, speed), values in groups.items():
        output.append({
            "strategy": strategy, "is_heuristic": flag, "speed": f"{speed}.0",
            "scenes": str(len(values)), "mean_mbps": f"{sum(values) / len(values):.6f}",
            "training_seeds": "0" if flag == "True" else str(len(SEEDS)),
        })
    return output


def build_panel(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "freeze.json").write_text(json.dumps({
        "speeds": SPEEDS, "train_seeds": SEEDS, "scenarios": SCENARIOS, "steps": 9600,
        "settings": {actor: {"setting": 0} for actor in ACTORS},
        "baseline": {str(speed): {"args": {"fixed_action": HEURISTIC_ACTION[speed]}} for speed in SPEEDS},
        "checkpoint": "last full update", "panel": str(root),
        "calibration_data": {"runs/cell/evaluation.json": "deadbeef"},
        "sources": {"envs/env.py": "cafebabe"},
    }, indent=2), encoding="utf8")
    contrasts = {}
    for target, control in PAIRS:
        contrasts[target, control] = contrast(target, control)
        (root / f"{target}_minus_{control}.json").write_text(
            json.dumps(contrasts[target, control], indent=2), encoding="utf8")
    (root / "report.md").write_text(build_report(contrasts), encoding="utf8")
    (root / "sum-rate-and-gain.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 2000)
    (root / "sum-rate-and-gain.pdf").write_bytes(b"%PDF-1.4\n" + b"x" * 2000)
    (root / "training-curves.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 2000)
    rows = scenario_rows(root)
    write_csv(root / "diagnostics" / "summary.csv", list(summary_rows(rows)[0]), summary_rows(rows))
    write_csv(root / "scenarios.csv", list(rows[0]), rows)
    (root / "manifest.json").write_text(json.dumps({
        "panel": str(root), "strict": True,
        "learned_files": [str(root / f"final_{actor}" / f"v{speed}" / f"{actor}_s{seed}" / "evaluation.json")
                          for actor in ACTORS for speed in SPEEDS for seed in SEEDS],
        "heuristic_files": [str(root / f"heuristic_v{speed}" / "run1.json") for speed in SPEEDS],
        "scenario_rows": 1280, "summary_rows": 16,
        "warnings": [],
        "strategies": sorted({row["strategy"] for row in rows}),
    }, indent=2), encoding="utf8")
    return contrasts, rows


def no_machine_path(text):
    return pkg.ABSOLUTE_PATH.search(text) is None


class PackagePaperConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.panel = self.base / "panel"
        self.out = self.base / "bundle"
        self.contrasts, self.rows = build_panel(self.panel)

    def run_cli(self):
        return pkg.main([str(self.panel), "--out", str(self.out)])

    def test_happy_path_creates_portable_bundle_with_checksums(self):
        self.assertEqual(self.run_cli(), 0)
        expected = [
            "freeze.json", "report.md", "SHA256SUMS",
            "transformer_minus_original.json", "transformer_minus_track_mlp.json",
            "transformer_minus_heuristic.json", "track_mlp_minus_heuristic.json",
            "original_minus_heuristic.json",
            "sum-rate-and-gain.png", "sum-rate-and-gain.pdf", "training-curves.png",
            "diagnostics/summary.csv", "scenarios.csv", "manifest.json",
        ]
        for name in expected:
            self.assertTrue((self.out / name).is_file(), name)
        self.assertFalse(list(self.out.rglob("*.pt")))
        self.assertEqual([path.suffix for path in self.out.rglob("*.pdf")], [".pdf"])

        freeze = json.loads((self.out / "freeze.json").read_text(encoding="utf8"))
        self.assertEqual(freeze["speeds"], SPEEDS)
        self.assertEqual(freeze["panel"], ".")
        scenarios_text = (self.out / "scenarios.csv").read_text(encoding="utf8")
        manifest_text = (self.out / "manifest.json").read_text(encoding="utf8")
        for text in (scenarios_text, manifest_text):
            self.assertNotIn(str(self.panel), text)
            self.assertTrue(no_machine_path(text))
        with (self.out / "scenarios.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1280)
        self.assertEqual(rows[0]["panel"], ".")
        self.assertTrue(rows[0]["source_file"].startswith("final_original/v0/"))
        sha_lines = (self.out / "SHA256SUMS").read_text(encoding="utf8").splitlines()
        self.assertEqual(len(sha_lines), len(expected) - 1)
        for line in sha_lines:
            digest, relative = line.split("  ", 1)
            self.assertEqual(pkg.sha256_bytes((self.out / relative).read_bytes()), digest)

    def test_second_run_is_idempotent_and_preserves_extra_files(self):
        self.assertEqual(self.run_cli(), 0)
        before = {path.relative_to(self.out).as_posix(): path.read_bytes()
                  for path in self.out.rglob("*") if path.is_file()}
        (self.out / "keep.txt").write_text("user file", encoding="utf8")
        self.assertEqual(self.run_cli(), 0)
        after = {path.relative_to(self.out).as_posix(): path.read_bytes()
                 for path in self.out.rglob("*") if path.is_file() and path.name != "keep.txt"}
        self.assertEqual(before, after)
        self.assertEqual((self.out / "keep.txt").read_text(encoding="utf8"), "user file")

    def test_missing_diagnostic_row_fails_before_publish(self):
        rows = self.rows[:-1]
        write_csv(self.panel / "scenarios.csv", list(rows[0]), rows)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_duplicate_diagnostic_scene_fails(self):
        rows = list(self.rows)
        rows[1] = dict(rows[0])
        write_csv(self.panel / "scenarios.csv", list(rows[0]), rows)
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_contrast_numeric_mismatch_fails(self):
        path = self.panel / "transformer_minus_original.json"
        contrast = json.loads(path.read_text(encoding="utf8"))
        contrast["gain_mbps"][0] += 0.01
        path.write_text(json.dumps(contrast, indent=2), encoding="utf8")
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_paired_gain_inconsistency_fails(self):
        path = self.panel / "transformer_minus_original.json"
        contrast = json.loads(path.read_text(encoding="utf8"))
        contrast["paired_scenes"][0]["gain"] += 0.01
        path.write_text(json.dumps(contrast, indent=2), encoding="utf8")
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_report_numeric_mismatch_fails(self):
        report = (self.panel / "report.md").read_text(encoding="utf8")
        summary = self.contrasts[("transformer", "original")]
        wrong = f"{summary['gain_mbps'][0] + 0.01:+.2f}"
        right = f"{summary['gain_mbps'][0]:+.2f}"
        self.assertIn(right, report)
        (self.panel / "report.md").write_text(report.replace(right, wrong, 1), encoding="utf8")
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_manifest_warnings_fail(self):
        path = self.panel / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf8"))
        manifest["warnings"] = ["imbalanced scenes"]
        path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_conflicting_destination_is_not_overwritten(self):
        self.assertEqual(self.run_cli(), 0)
        target = self.out / "report.md"
        target.write_bytes(b"previous report")
        (self.out / "keep.txt").write_text("user file", encoding="utf8")
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(target.read_bytes(), b"previous report")
        self.assertEqual((self.out / "keep.txt").read_text(encoding="utf8"), "user file")

    def test_missing_figure_fails(self):
        (self.panel / "training-curves.png").unlink()
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())

    def test_frozen_seed_mismatch_fails(self):
        path = self.panel / "freeze.json"
        freeze = json.loads(path.read_text(encoding="utf8"))
        freeze["train_seeds"] = [101, 211, 307, 419]
        path.write_text(json.dumps(freeze, indent=2), encoding="utf8")
        self.assertEqual(self.run_cli(), 1)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
