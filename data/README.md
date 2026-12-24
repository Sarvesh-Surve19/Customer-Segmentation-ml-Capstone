# Dataset provenance

This project uses the **Breast Cancer Wisconsin (Diagnostic)** dataset, originally associated with the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).

The workflow accesses the maintained copy distributed by `sklearn.datasets.load_breast_cancer(as_frame=True)`. The project records the UCI origin here and in the main README. The packaged dataset contains 569 observations, 30 numeric features, and two diagnosis classes.

No raw dataset file is committed because the source is reproducible through scikit-learn. Run `python src/evaluate.py` to load it and generate the analysis outputs.
