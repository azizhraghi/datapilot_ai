# Real-world evaluation

The benchmark uses two publicly available datasets from the UCI Machine Learning Repository. Both are distributed under Creative Commons Attribution 4.0 International.

- R. A. Fisher (1936), *Iris*, UCI Machine Learning Repository, [DOI 10.24432/C56C76](https://doi.org/10.24432/C56C76). The corrected `bezdekIris.data` version is included as `data/iris.data`. [Dataset page](https://archive.ics.uci.edu/dataset/53/iris)
- P. Cortez, A. Cerdeira, F. Almeida, T. Matos, and J. Reis (2009), *Wine Quality*, UCI Machine Learning Repository, [DOI 10.24432/C56S3T](https://doi.org/10.24432/C56S3T). The red wine subset is included as `data/winequality-red.csv`. [Dataset page](https://archive.ics.uci.edu/dataset/186/wine+quality)

The runner uses the standard DataPilot workflow, removes exact duplicates, reserves an independent 20% holdout split, fits preprocessing and feature selection inside each development fold, and selects among baseline, Ridge/Nearest Centroid and K-Nearest Neighbors using cross-validation. Only afterwards is the selected model evaluated on the holdout. The fixed random seed is 42. Dataset duplicates are removed consistently before splitting.

Run from the project root with the installed Python environment:

```bash
python benchmarks/run_benchmark.py
```

The detailed results, model-level cross-validation scores, holdout metrics, baseline metrics, and diagnostic values are saved to `results.json`. The runtime is machine-dependent.

| Dataset | Cleaned rows | Selected model | Independent holdout | Baseline holdout |
|---|---:|---|---|---|
| Iris | 149 | K-Nearest Neighbors | Accuracy 0.9667, weighted F1 0.9666 | Accuracy 0.3333, weighted F1 0.1667 |
| Red Wine Quality | 1,359 | Ridge Regression | R² 0.3671, MAE 0.4878 | R² -0.0032, MAE 0.6699 |

## Limitations

These benchmarks evaluate two small tabular datasets. They do not establish general performance on other domains or guarantee performance on unseen operational data. The OpenRouter planner is tested separately with mocked responses because live inference requires a regular API key.
