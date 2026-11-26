#!/usr/bin/env python3
"""Reconstruct every experimental figure in the historical manuscript.

The 13-page paper has one experimental figure: Figure 2, with MRR and
NDCG@10 panels. Figure 1 is an architecture diagram; Tables I-VII are tables.

Data are transcribed from the printed Table I (PDF page 9), not raw runs.
The original Figure 2 (page 8) plots the threshold policy under the label
GVP. The default redraw distinguishes that policy from finite-plan GVPlanner.
Use --planner-variant threshold to reproduce the original method selection.

Usage:
    python generate_experiment_figures.py
    python generate_experiment_figures.py --formats svg pdf --dpi 300
    python generate_experiment_figures.py --planner-variant threshold --output-dir original_comparison

Outputs use paper figure numbers: historical_figure2, historical_figure2a and historical_figure2b, each in the requested
formats (default: SVG, PDF, PNG). Requires Python >= 3.10 and matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "experiment_figure_data/table1_published_results.csv"
DATASETS = ["MAG", "Amazon", "Prime"]
METHODS = ["VectorRAG", "GraphRAG", "StaticHybrid", "RRFHybrid",
           "GVPlanner-Threshold", "GVPlanner"]
COLORS = {"MAG": "#0072B2", "Amazon": "#D55E00", "Prime": "#009E73"}
# Large hollow squares and smaller triangles expose exactly coincident values.
STYLES = {
    "GraphRAG": {"marker": "s", "s": 105, "open": True},
    "StaticHybrid": {"marker": "^", "s": 44, "open": False},
    "GVPlanner-Threshold": {"marker": "o", "s": 95, "open": True},
    "VectorRAG": {"marker": "D", "s": 47, "open": False},
    "GVPlanner": {"marker": "*", "s": 150, "open": False},
}
LABELS = {"VectorRAG": "VectorRAG", "GraphRAG": "GraphRAG",
          "StaticHybrid": "StaticHybrid", "GVPlanner-Threshold": "GVPlanner-Threshold",
          "GVPlanner": "GVPlanner (finite plans)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelsize": 11, "axes.titlesize": 12,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "graph-retrieval-planning-historical",
})


def load_data(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(d, m) for d in DATASETS for m in METHODS}
    actual = [(r["dataset"], r["method"]) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Expected exactly one Table I row per dataset/method (18 rows).")
    for row in rows:
        for key in ("hit_at10", "mrr", "ndcg_at10", "latency_ms", "expanded_edges"):
            value = float(row[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}: {row['dataset']}/{row['method']}")
            if key in {"hit_at10", "mrr", "ndcg_at10"} and value > 1:
                raise ValueError(f"{key} must be in [0,1].")
            row[key] = value
    lookup = {(r["dataset"], r["method"]): r for r in rows}
    for dataset in DATASETS:
        if lookup[(dataset, "RRFHybrid")]["expanded_edges"] <= 0:
            raise ValueError(f"RRF edge baseline must be positive for {dataset}.")
    return rows, lookup


def derive_points(rows, lookup):
    points = []
    for row in rows:
        base = lookup[(row["dataset"], "RRFHybrid")]
        points.append({
            "dataset": row["dataset"], "method": row["method"],
            "edge_saved_percent": 100 * (1 - row["expanded_edges"] / base["expanded_edges"]),
            "delta_mrr": row["mrr"] - base["mrr"],
            "delta_ndcg_at10": row["ndcg_at10"] - base["ndcg_at10"],
        })
    return points


def selected_methods(variant):
    return [method for method in STYLES
            if not (variant == "threshold" and method == "GVPlanner")
            and not (variant == "finite" and method == "GVPlanner-Threshold")]


def plot_panel(ax, points, methods, metric, panel):
    key, label = ("delta_mrr", "MRR") if metric == "mrr" else ("delta_ndcg_at10", "NDCG@10")
    plotted = [p for p in points if p["method"] in methods]
    ax.axhline(0, color="#777777", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.axvline(0, color="#777777", lw=0.8, ls=(0, (4, 3)), zorder=1)
    for method in methods:
        style = STYLES[method]
        for dataset in DATASETS:
            p = next(p for p in plotted if p["dataset"] == dataset and p["method"] == method)
            ax.scatter(p["edge_saved_percent"], p[key], marker=style["marker"],
                       s=style["s"], facecolors="none" if style["open"] else COLORS[dataset],
                       edgecolors=COLORS[dataset], linewidths=1.25,
                       zorder=3 if style["open"] else 4)

    # Label the finite planner; in the original-comparison mode label threshold.
    annotated = "GVPlanner" if "GVPlanner" in methods else "GVPlanner-Threshold"
    for p in plotted:
        if p["method"] != annotated:
            continue
        if annotated == "GVPlanner":
            offset = {"MAG": (7, 7), "Amazon": (7, -15), "Prime": (7, 7)}[p["dataset"]]
            align = "left"
        else:
            offset = {"MAG": (7, -15), "Amazon": (-8, 10), "Prime": (-8, -16)}[p["dataset"]]
            align = "left" if p["dataset"] == "MAG" else "right"
        ax.annotate(p["dataset"], (p["edge_saved_percent"], p[key]),
                    xytext=offset, textcoords="offset points", fontsize=9,
                    color=COLORS[p["dataset"]], ha=align, va="center")

    # Limits retain every plotted value, including all negative quality changes.
    xs = [p["edge_saved_percent"] for p in plotted]
    ys = [p[key] for p in plotted]
    ax.set_xlim(min(-5, min(xs) - 5), max(105, max(xs) + 5))
    ax.set_ylim(min(-0.19, min(ys) - 0.025), max(0.12, max(ys) + 0.025))
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(color="#DCE2E8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Graph edges saved vs. RRF (%)")
    ax.set_ylabel(f"Change in {label} vs. RRF")
    ax.set_title(f"({panel}) {label}-cost displacement", loc="left", pad=11)


def add_legends(fig, methods, single=False):
    data_handles = [Line2D([], [], marker="o", color=COLORS[d], linestyle="none",
                          markersize=6, label=d) for d in DATASETS]
    method_handles = [Line2D([], [], marker=STYLES[m]["marker"], linestyle="none",
                            color="#333333", markerfacecolor="none" if STYLES[m]["open"] else "#333333",
                            markersize=8 if m == "GVPlanner" else 6, label=LABELS[m]) for m in methods]
    fig.legend(handles=data_handles, loc="lower center", bbox_to_anchor=(0.52, 0.125 if single else 0.092),
               ncol=3, frameon=False, fontsize=9, columnspacing=2.2)
    fig.legend(handles=method_handles, loc="lower center", bbox_to_anchor=(0.52, 0.055 if single else 0.045),
               ncol=3, frameon=False, fontsize=8.2, columnspacing=1.7,
               handletextpad=0.6, labelspacing=0.65)
    fig.text(0.52, 0.015 if single else 0.012,
             "Published Table I values; fixed RRF is the per-dataset baseline.",
             ha="center", fontsize=8, color="#555555")


def build_figures(points, variant):
    methods = selected_methods(variant)
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 8.6))
    fig.subplots_adjust(left=0.115, right=0.965, top=0.94, bottom=0.20, hspace=0.48)
    plot_panel(axes[0], points, methods, "mrr", "a")
    plot_panel(axes[1], points, methods, "ndcg", "b")
    add_legends(fig, methods)
    yield "historical_figure2", "Cost-quality displacement", fig
    for suffix, metric, title in (("a", "mrr", "MRR-cost displacement"),
                                  ("b", "ndcg", "NDCG@10-cost displacement")):
        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        fig.subplots_adjust(left=0.115, right=0.965, top=0.90, bottom=0.29)
        plot_panel(ax, points, methods, metric, suffix)
        add_legends(fig, methods, single=True)
        yield f"historical_figure2{suffix}", title, fig


def save_gallery(out, records, variant):
    cards = []
    for row in records:
        outputs = row["outputs"]
        image_path = outputs.get("png", outputs.get("svg"))
        preview = (f'<img src="{html.escape(image_path)}" alt="{html.escape(row["title"])}">'
                   if image_path else f'<object data="{html.escape(outputs["pdf"])}" type="application/pdf"></object>')
        links = " | ".join(f'<a href="{html.escape(path)}">{fmt.upper()}</a>' for fmt, path in outputs.items())
        cards.append(f'<article><h2>{row["name"]}: {html.escape(row["title"])}</h2>{preview}<p>{links}</p></article>')
    doc = ('<!doctype html><html lang="en"><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width,initial-scale=1">'
           '<title>Historical experimental figures</title><style>body{max-width:1000px;margin:32px auto;padding:0 20px;'
           'font:16px/1.65 system-ui;color:#233746;background:#f4f7fa}article{background:white;'
           'padding:24px;margin:24px 0;border:1px solid #dce3ea;border-radius:8px}'
           'img{max-width:100%;height:auto}object{width:100%;height:660px}a{color:#006b9e}</style>'
           '<h1>Historical Figure 2 and its two panels</h1><p>Figure 2 appeared on page 8 of the historical paper; '
           'the data are transcribed from Table I on page 9, not recovered experiment logs.</p>'
           f'<p>Policy display: {html.escape(variant)}. The threshold and finite-plan policies are distinguished.</p>'
           '<p><a href="manifest.json">Provenance and figure inventory</a> | <a href="plot_points.csv">Plot coordinates</a></p>'
           + ''.join(cards) + '</html>')
    (out / "index.html").write_text(doc, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--source-pdf", type=Path, help="Optional locally supplied historical paper; only basename and SHA-256 are recorded")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated_experiment_figures")
    parser.add_argument("--formats", nargs="+", choices=("svg", "pdf", "png"), default=["svg", "pdf", "png"])
    parser.add_argument("--planner-variant", choices=("both", "finite", "threshold"), default="both")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print("historical_figure2: combined Figure 2; historical_figure2a: MRR; historical_figure2b: NDCG@10 (paper PDF page 8)")
        return
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    data_path, out = args.data.resolve(), args.output_dir.resolve()
    rows, lookup = load_data(data_path)
    points = derive_points(rows, lookup)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name, title, fig in build_figures(points, args.planner_variant):
        outputs = {}
        for fmt in dict.fromkeys(args.formats):
            path = out / fmt / f"{name}.{fmt}"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, format=fmt, dpi=args.dpi, facecolor="white")
            outputs[fmt] = path.relative_to(out).as_posix()
        plt.close(fig)
        records.append({"name": name, "paper_figure": 2, "title": title,
                        "source_figure_pdf_page": 8, "source_table": "Table I, PDF page 9",
                        "outputs": outputs})
        print(f"Generated {name}: {', '.join(outputs)}")
    with (out / "plot_points.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        for row in points:
            writer.writerow({k: f"{v:.10f}" if isinstance(v, float) else v for k, v in row.items()})
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_origin": "Values manually transcribed from printed Table I; not raw experiment runs.",
        "precision_note": "Quality metrics have four printed decimals; mean edges have two. Derived coordinates do not recover missing raw precision.",
        "source_pdf": args.source_pdf.name if args.source_pdf else None,
        "source_pdf_sha256": hashlib.sha256(args.source_pdf.read_bytes()).hexdigest() if args.source_pdf else None,
        "data_csv": data_path.relative_to(ROOT).as_posix() if data_path.is_relative_to(ROOT) else data_path.name, "data_csv_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "table_rows": len(rows), "planner_variant": args.planner_variant,
        "plotted_methods": selected_methods(args.planner_variant),
        "plotted_points_per_panel": 3 * len(selected_methods(args.planner_variant)),
        "original_figure_note": "Original Figure 2 GVP points correspond to GVPlanner-Threshold, not the finite-plan GVPlanner rows in Table I. The default redraw shows both explicitly.",
        "formulas": {"x": "100 * (1 - method_edges / RRFHybrid_edges)",
                     "y_mrr": "method_mrr - RRFHybrid_mrr", "y_ndcg": "method_ndcg_at10 - RRFHybrid_ndcg_at10"},
        "scope": "Figure 2 is the sole experimental figure in this 13-page manuscript. Figure 1 is architecture; Tables I-VII are not renumbered as figures.",
        "figures": records,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    save_gallery(out, records, args.planner_variant)
    print(f"Validated {len(rows)} published table rows. Open {out / 'index.html'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
