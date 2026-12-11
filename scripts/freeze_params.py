"""Collect the parameters selected on validation into one file used by the test run."""
import json
from pathlib import Path

selected_k = json.load(open("results/validation/selected_k.json"))["k"]
params = {"seed": 42, "k": selected_k, "lambda": {},
          "chosen_on": "validation subset of 40 images"}
for method in ["kmeans", "gmm", "agglomerative"]:
    sel = json.load(open(f"results/validation/lambda_search/selected_{method}.json"))
    params["lambda"][method] = sel["lambda"]
Path("configs/selected_params.json").write_text(json.dumps(params, indent=2))
print(json.dumps(params, indent=2))
