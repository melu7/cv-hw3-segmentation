#!/usr/bin/env bash
# Reproduces every reported result. Run from the repository root.
# Delete the results/ folder first for a full re-run from scratch.
set -e

python scripts/check_env.py | tee results/logs/environment.txt
python -c "from src import dataset; dataset.write_split_files()"
python scripts/dataset_stats.py

# 1. Choose k (color-only k-means, validation subset) -- see notebook cell / src.experiment
python scripts/select_k.py

# 2. Choose lambda per method (validation subset only)
python scripts/tune_lambda.py --method kmeans --k 3
python scripts/tune_lambda.py --method agglomerative --k 3
python scripts/tune_lambda.py --method gmm --k 3 --lambdas 4.0 8.0

# 3. Freeze parameters, evaluate once on the test set
python scripts/freeze_params.py
python scripts/run_test.py

# 4. Tables, paired comparisons, figures
python scripts/analyze_test.py
python scripts/make_figures.py
