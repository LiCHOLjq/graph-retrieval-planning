# Linux execution

This directory records the independent Linux execution and its supplementary analyses. Complete retrieval and generator outputs are in [results/linux](../../results/linux/); the [Windows reference](../../results/windows/) is retained separately. [platform_comparison.csv](platform_comparison.csv) contains both observations for all four ranking metrics and logical work of the six shared retrieval policies. Column names identify operating systems.

## Environment and protocol

Ubuntu 24.04.5 LTS, Intel Xeon w9-3475X (36 physical cores), approximately 125 GiB RAM, Linux kernel 6.17. Main retrieval and dense runs used Python 3.11.14 in an isolated environment; [python_packages.txt](python_packages.txt) records its packages. The separate generator pilot used Python 3.12.3 and Ollama 0.6.3. All 42 benchmark file hashes were verified, as were MiniLM model/tokenizer hashes. The validation partition, seeds, search grid and statistical tests were preserved. Outputs were generated in a fresh directory, with separate diagnostic and Kuzu caches.

The full test split contains 2,801 queries. Warm timing uses 280 official profiling queries in three shuffled passes, with backends profiled sequentially. Work counts emitted neighbor occurrences. SQLite was 3.50.4 and Kuzu 0.11.3. Machine and software differences affect latency; these are descriptive measurements on the same workload.

The main dense results use eight ONNX CPU threads, matching the Windows setting. [dense_default_6threads](dense_default_6threads/) retains the additional six-thread sensitivity execution. The Qwen pilot used the same Q4_K_M model digest, fixed 64-query sample and two policies. All 128 input prompt hashes matched across hosts; output strings and selected entities can still vary. The pilot's mechanical citation check does not establish semantic entailment.

## Rebuild and compare

Follow the environment/input setup in the [main README](../../README.md), then run its replay, diagnostics, Kuzu, dense and pilot commands into fresh output/cache directories. The pilot requires an already running local Ollama service with the pinned model.

From the repository root:

```sh
python analysis/compare_runs.py --reference results/windows --rerun results/linux --out ../platform-comparison
```

Exit code 1 records cross-platform reproducibility differences, including the observed dense rankings. Exit code 2 flags missing coverage or internal consistency errors. The script retains every difference and never filters test queries.

The `analysis_run/` directory preserves recomputed cap expectations, historical contrasts and figures. `historical_plot/` preserves the separate historical Table I reconstruction. The earlier capped workloads lack their original engine and query/inclusion manifests; these reconstructed quantities are not new measurements of that engine. `scientific_audit.json` records all-query agreement counts and dense sensitivity summaries.

For BM25, the broad policy summary oracle uses price 0.01, while `diagnostics.json` compares regret at the selected price 0.04. For the generator, `grounded_exact_match` requires a correct entity, matching citation number and verbatim quote. The directory's SHA-256 manifest uses repository-root-relative paths and covers this directory plus the complete Linux result tree; the root manifest covers the full distribution.
