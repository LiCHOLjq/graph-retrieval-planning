# Historical figure reconstruction

`experiment_figure_data/table1_published_results.csv` preserves the 18 printed rows (six policies in each of three domains) from the historical Table I. `generate_experiment_figures.py` reconstructs the historical Figure 2 and two individual panels. It does not run a retrieval experiment.

```sh
python historical_figure/generate_experiment_figures.py --output-dir outputs/historical-figures
```

Outputs are `historical_figure2`, `historical_figure2a` and `historical_figure2b` in SVG/PDF/PNG, accompanied by `plot_points.csv`, a provenance manifest and an HTML gallery. `--planner-variant both` (the default) distinguishes the threshold and finite-plan policies; `threshold` reproduces the original policy selection. The x coordinate is percentage graph work saved relative to the fixed RRF baseline in the same domain, and y is the MRR or NDCG difference relative to that baseline. Printed rounding limits the precision. A local historical PDF may be supplied with `--source-pdf PATH` to add its basename and SHA-256, but is neither required nor distributed.

This reconstruction differs from `analysis/make_figures.py`, whose historical comparison uses Tables 1 and 5, seven policies, MRR relative to VectorRAG and edge usage as a percentage of fixed RRF. The archived coordinates and scripts keep these definitions separate. Both plot only preserved aggregate records and imply no validation sweep or statistical interval. The actual full-corpus validation sweep is Figure 3 from `analysis/make_figure3.py`.
