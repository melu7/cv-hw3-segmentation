# Homework 3 - Image Segmentation with Unsupervised Clustering (BSDS500)

Computer Vision. Author: Melat Habtemariyam Ekubay

Pixel clustering (k-means, Gaussian mixture, agglomerative) on the BSDS500 images, with
color-only and color+position features, evaluated against the human annotations with mIoU,
ARI and boundary F-score. No supervised model is trained, and annotations are never used
during segmentation.

## Environment
Experiments were run in Google Colab (CPU runtime). Versions are recorded in
`results/logs/environment.txt` and `requirements.txt`:

- Python 3.13.18
- numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1, scikit-image 0.25.2,
  matplotlib 3.10.0, pandas 2.2.3, pillow 13.0.0, pyyaml 6.0.4

Install: `pip install -r requirements.txt`  (Colab already provides most packages.)

## Dataset
BSDS500 (Arbelaez, Maire, Fowlkes, Malik, "Contour Detection and Hierarchical Image
Segmentation", IEEE TPAMI 33(5), 2011), from the UC Berkeley Computer Vision Group
(project page: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html).
The dataset is not included in this repository; please check the Berkeley page for its terms
of use (used here for academic research only).

    mkdir -p data
    wget -q https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz -O data/BSR_bsds500.tgz
    tar -xzf data/BSR_bsds500.tgz -C data

Official splits: train 200, val 100, test 200 images (lists in `configs/splits/`).
All images are 481x321 or 321x481, no resizing is applied.

## Reproducing the experiments
All commands are run from the repository root.

    python scripts/check_env.py          # prints and logs package versions
    bash scripts/run_all.sh              # runs everything below in order

Individual steps:

    python scripts/dataset_stats.py                              # image sizes and annotation statistics
    python scripts/select_k.py                                   # choose k (validation subset)
    python scripts/tune_lambda.py --method kmeans --k 3          # choose lambda, k-means
    python scripts/tune_lambda.py --method agglomerative --k 3   # choose lambda, agglomerative
    python scripts/tune_lambda.py --method gmm --k 3 --lambdas 4.0 8.0   # GMM (grid extended once)
    python scripts/freeze_params.py                              # write configs/selected_params.json
    python scripts/run_test.py                                   # single evaluation on the test split
    python scripts/analyze_test.py                               # results table + paired comparisons
    python scripts/make_figures.py                               # qualitative figure

The tuning and test scripts skip results already saved in `results/`; delete the folder
for a run from scratch.

## Protocol
- Features: CIE Lab (L/100, (a+128)/255, (b+128)/255); with position: x and y divided by
  max(height, width) and multiplied by the spatial weight lambda.
- Methods: k-means (k-means++, 10 inits, tol 1e-4, max 300 iters), Gaussian mixture
  (full covariance, 3 inits, tol 1e-3, max 100 iters), Ward agglomerative clustering.
  k-means and GMM are fitted on 20,000 random pixels, agglomerative on 4,000; all pixels
  are then assigned (predict / nearest centroid). Each cluster is one region.
- k and lambda are selected on a fixed random subset of 40 validation images (seed 42)
  with the mean of (mIoU, ARI, boundary F). k = 3 (chosen with color-only k-means, then used
  for all methods). The GMM lambda grid was extended once (4.0, 8.0) because its best value
  was at the edge. Test data is only used in `run_test.py` (guarded in the code).
- Metrics, computed against each human annotation and averaged per image, then over images:
  matched mIoU (Hungarian matching), ARI over pixels, boundary F-score (tolerance 0.0075 x
  image diagonal). Runtime is segmentation time per image (CPU, Colab).

## Repository layout
    configs/      config.yaml, selected_params.json, splits/
    src/          dataset, preprocessing, clustering, metrics, experiment, utils
    scripts/      entry points listed above
    results/      validation/ (tuning), test/ (per-image scores, summary, tables), figures/, logs/

## Reproducibility notes
- Seed 42 is set for Python, NumPy and every scikit-learn estimator (`random_state`).
  Repeated runs give identical label maps in our checks; the figure script re-computes
  segmentations and matches the saved scores to about 1e-16.
- Remaining sources of variation: package versions or CPU/BLAS libraries (different
  scikit-learn / numpy builds can change k-means and GMM results slightly), and runtimes,
  which depend on the Colab machine and load.
