"""Validate the aggregate release and render its split comparison using only Python."""
import argparse
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate():
    metrics = read("metrics.csv")
    auc = {row["model"]: float(row["roc_auc"]) for row in metrics}
    check(len(metrics) == 7 and set(auc) == {"M0","M1","M2","M3","M2R","M3R","M4"}, "Model list")
    for row in metrics:
        check(all(isfinite(float(v)) for k,v in row.items() if k != "model"), "Missing metric")
        check(0 <= float(row["roc_auc_ci_low"]) <= auc[row["model"]] <= float(row["roc_auc_ci_high"]) <= 1, "AUC interval")
    pairs = read("paired_auc.csv")
    check(len(pairs) == len({(r["model"], r["reference"]) for r in pairs}) == 9, "Missing comparisons")
    for row in pairs:
        delta = float(row["delta_auc"])
        check(isclose(auc[row["model"]] - auc[row["reference"]], delta, abs_tol=1e-12), "Paired delta")
        check(float(row["conditional_ci_low"]) <= delta <= float(row["conditional_ci_high"]), "Delta interval")

    rows = read("stability.csv")
    check(len(rows) == 48 and {(r["mode"], int(r["k"])) for r in rows} ==
          {(m,k) for m in ("base","fixed","expanded") for k in range(16)}, "Missing runs")
    groups = {"original": [], "stratified": [], "site": []}
    for row in rows:
        k = int(row["k"])
        check(row["split"] == ("original" if k == 0 else "stratified" if k <= 10 else "site"), "Split label")
        check(all(0 <= float(v) <= 1 for key,v in row.items() if key not in ("mode","k","split")), "Metric range")
        if row["mode"] == "base":
            if k == 0:
                for model in ("M1", "M3", "M3R"):
                    check(isclose(float(row[model]), auc[model], abs_tol=1e-12), model)
            groups[row["split"]].append(float(row["M3R"]) - float(row["M1"]))
    return groups


def compare_rerun():
    """Check every rerun metric against the corresponding mode and split."""
    with (RESULTS.parent / "outputs/ADNI4_stability.csv").open(encoding="utf-8-sig") as handle:
        rerun = list(csv.DictReader(handle))
    by_key = {(r["mode"], r["k"]): r for r in rerun}
    check(len(rerun) == len(by_key) == 48, "Expected 48 distinct reruns")
    for row in read("stability.csv"):
        key = (row["mode"], row["k"])
        check(key in by_key, f"Missing rerun {key}")
        actual = by_key[key]
        check(row["split"] == actual["split"], f"Split mismatch for {key}")
        for field, value in row.items():
            if field not in ("mode", "k", "split"):
                check(isclose(float(value), float(actual[field]), rel_tol=0, abs_tol=1e-8),
                      f"{field} differs for {key}. Check the audit environment and input snapshot.")
    print("All 48 local stability runs match the published estimates within 1e-8.")


def plot(groups):
    def x(value):
        return 720 + value * 12000

    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 336" width="980" height="336" role="img">',
        '<title>Change in pooled ROC AUC after adding regional PET to plasma and demographics</title>',
        '<rect width="980" height="336" fill="#f7f9fb" rx="12"/>',
        '<g font-family="Arial, sans-serif" fill="#142d42">',
        '<text x="32" y="41" font-size="23" font-weight="bold">Does regional PET improve discrimination?</text>',
        '<text x="32" y="70" font-size="16">Change in ROC AUC (M3R − M1)   ·   Each dot represents one five-fold partition</text>',
        '<text x="910" y="101" font-size="14" text-anchor="middle" font-weight="bold">MEAN</text>',
    ]
    for tick in range(-3, 2):
        pos = x(tick / 100)
        color = "#354f65" if tick == 0 else "#d7e1e8"
        label = f"{tick/100:+.2f}" if tick else "0"
        elements.append(f'<path d="M{pos} 108V268" stroke="{color}" stroke-width="1.5"/>')
        elements.append(f'<text x="{pos}" y="291" font-size="15" text-anchor="middle">{label}</text>')
    labels = ["Original folds", "Stratified reshuffles", "PET sites held out"]
    for i, (label, values) in enumerate(zip(labels, groups.values())):
        y = 132 + 55 * i
        elements.append(f'<text x="32" y="{y+6}" font-size="18">{label}</text>')
        elements.append(f'<text x="220" y="{y+6}" font-size="16" fill="#516a79">n = {len(values)}</text>')
        elements.append(f'<path d="M300 {y}H840" stroke="#d7e1e8"/>')
        elements.append(f'<text x="910" y="{y+6}" font-size="18" text-anchor="middle" font-weight="bold">{mean(values):+.4f}</text>')
        points = []
        for value in sorted(values):
            cx = x(value)
            cy = next(y + j for j in (0,-12,12,-24,24) if all((cx-a)**2+(y+j-b)**2 >= 144 for a,b in points))
            points.append((cx, cy))
            fill = "#087f78" if value > 0 else "#43649a"
            elements.append(f'<circle cx="{cx:.2f}" cy="{cy}" r="5.6" fill="{fill}"/>')
    elements.extend(['<text x="32" y="319" font-size="14" fill="#516a79">Same 293 participants throughout   ·   Original regularization grid   ·   Positive values favor regional fusion</text>', '</g></svg>'])
    return "\n".join(elements) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Regenerate results/stability.svg")
    parser.add_argument("--compare", action="store_true", help="Check the local stability rerun")
    args = parser.parse_args()
    groups = validate()
    if args.compare:
        compare_rerun()
    figure = RESULTS / "stability.svg"
    if args.render:
        figure.write_text(plot(groups), encoding="utf-8")
    check(figure.read_text(encoding="utf-8") == plot(groups), "Chart is stale. Run with --render.")
    print("Verified 7 models, 9 paired comparisons and 48 stability runs.")
    for name, values in groups.items():
        print(f"{name:12}  mean change {mean(values):+.4f}   positive {sum(v>0 for v in values)}/{len(values)}")
