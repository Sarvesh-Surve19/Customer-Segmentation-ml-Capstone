# Breast Cancer Prediction ML

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![scikit--learn](https://img.shields.io/badge/scikit--learn-modeling-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible machine-learning project that compares five classifiers for distinguishing benign and malignant cases in the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. The project includes data checks, exploratory analysis, leakage-safe pipelines, stratified hyperparameter tuning, model interpretation, saved estimators, and an interactive Streamlit demonstration.

> **Educational use only:** This project is not a medical diagnostic tool. Its metrics come from one held-out split and do not establish clinical validity.

## Project overview

The task is binary classification. The malignant class is encoded as the positive class so that recall directly measures the proportion of malignant test cases detected. The workflow uses an 80/20 stratified split with `random_state=42` and five-fold stratified cross-validation during tuning.

## Dataset and provenance

The source is the [UCI Breast Cancer Wisconsin (Diagnostic) dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). The implementation accesses the maintained copy packaged by `sklearn.datasets.load_breast_cancer(as_frame=True)`. It contains 569 observations, 30 numeric predictors, and two classes. The scikit-learn target encoding is recoded so malignant is 1 and benign is 0. See [`data/README.md`](data/README.md).

## Workflow

1. Load the dataset and inspect dimensions, data types, missing values, duplicates, and class balance.
2. Split the data with stratification. Apply `StandardScaler` inside model pipelines where scale matters.
3. Explore class counts, missingness, correlations, feature distributions, ROC curves, and confusion matrices.
4. Compare Logistic Regression, Decision Tree, Random Forest, SVM, and KNN.
5. Tune each model with `GridSearchCV` and stratified five-fold cross-validation.
6. Save tuned estimators and write evaluation tables and visualizations.
7. Run the Streamlit prediction interface with an explicit educational-use notice.

## Results from the executed workflow

The table below is generated from `results/model_comparison.csv`. Tuning selected malignant recall as the cross-validation scoring objective. The final model choice below uses held-out ROC-AUC, with malignant recall used as a secondary consideration.

| Tuned model | Accuracy | Precision | Malignant recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 | 0.997 | 72 | 0 | 3 | 39 |
| Logistic Regression | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 | 71 | 1 | 3 | 39 |
| SVM | 0.974 | 1.000 | 0.929 | 0.963 | 0.993 | 72 | 0 | 3 | 39 |
| KNN | 0.939 | 0.973 | 0.857 | 0.911 | 0.982 | 71 | 1 | 6 | 36 |
| Decision Tree | 0.939 | 0.949 | 0.881 | 0.914 | 0.922 | 70 | 2 | 5 | 37 |

**Selected model:** Random Forest, based on the highest tuned held-out ROC-AUC of **0.997**. Its malignant recall was **0.929**, with **3** false negatives in the test partition.

## Visualizations

Generated figures are stored in [`results/visualizations/`](results/visualizations/).

![Class distribution](results/visualizations/class_distribution.png)

![Correlation heatmap](results/visualizations/correlation_heatmap.png)

![ROC curves](results/visualizations/roc_curves.png)

![Confusion matrix](results/visualizations/best_confusion_matrix.png)

## Repository structure

```text
breast-cancer-prediction-ml/
├── data/
│   └── README.md
├── notebooks/
│   └── breast_cancer_analysis.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
│   └── *_tuned.joblib
├── app/
│   └── streamlit_app.py
├── results/
│   ├── visualizations/
│   └── model_comparison.csv
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Installation

```bash
git clone <repository-url>
cd breast-cancer-prediction-ml
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the analysis

```bash
PYTHONPATH=src python src/evaluate.py
```

This command loads the real dataset, trains the baseline and tuned models, saves serialized estimators under `models/`, and regenerates the metrics and figures.

## Launch the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

The app accepts all 30 measurements, returns a benign/malignant label and an estimated malignant probability, and repeats the educational-use limitation in the interface.

## Key findings and limitations

- Random Forest achieved the highest tuned held-out ROC-AUC in this run (0.997).
- Malignant recall was 0.929; the test partition contained 3 false negatives.
- The dataset has no missing predictor values, and the workflow performs no manual outlier deletion.
- The dataset is small and historical. A single split can produce optimistic or unstable estimates.
- The project does not perform external validation, clinical calibration, fairness analysis, prospective testing, or regulatory review.
- Feature importance is descriptive and is not a causal explanation.

## Future improvements

- Add repeated nested cross-validation and external validation on an independently collected dataset.
- Compare probability calibration methods and evaluate threshold choices against explicit false-negative costs.
- Add fairness checks across relevant patient subgroups when appropriate metadata are available.
- Add automated tests, CI, data versioning, and model-card documentation.

## Author

Sanskruti Surve — [GitHub profile placeholder](https://github.com/your-username)

## License

Released under the MIT License.
