# MNIST – Classification

A project from my studies of **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd edition)** by Aurélien Géron.

**Chapter studied:** Chapter 3 – Classification

## What it does

The notebook [`pipeline.ipynb`](pipeline.ipynb) classifies handwritten digits from the MNIST dataset. It starts with a binary classifier ("5" vs. "not 5"), studies the main classification performance metrics, and then moves to multiclass classification and error analysis.

## Dataset

MNIST, loaded with `fetch_openml('mnist_784')`: 70,000 images of 28×28 pixels (784 features, each from 0 to 255). The first 60,000 images are the training set and the last 10,000 are the test set.

## Workflow

1. **Load and inspect the data:** shapes, labels and a plot of a single digit.
2. **Train a binary classifier:** `SGDClassifier` to detect the digit 5.
3. **Measure accuracy:** cross-validation, compared with a `DummyClassifier` baseline, and a manual cross-validation with `StratifiedKFold`.
4. **Confusion matrix:** precision, recall and F1 score, calculated by hand and with Scikit-Learn.
5. **Precision/recall trade-off:** decision thresholds, `precision_recall_curve` and choosing a threshold for 90% precision.
6. **ROC curve:** `roc_curve` and the area under the curve (AUC).
7. **Compare models:** `SGDClassifier` vs. `RandomForestClassifier`.
8. **Multiclass classification:** `SVC`, `OneVsRestClassifier` and `SGDClassifier` on all 10 digits, with feature scaling in a `Pipeline`.
9. **Error analysis:** confusion matrices with `ConfusionMatrixDisplay` (raw, normalized and only the errors).

## Results

Binary classifier (5 vs. not 5), evaluated with 3-fold cross-validation on the training set:

| Model | Metric | Value |
|---|---|---|
| Dummy (always "not 5") | Accuracy | 90.97% |
| SGD | Accuracy | 95.0% – 96.0% |
| SGD | Precision / Recall / F1 | 83.7% / 65.1% / 73.3% |
| SGD | AUC | 0.960 |
| SGD (threshold for 90% precision) | Recall | 48.0% |
| Random Forest | Precision / Recall (threshold 0.5) | 98.97% / 87.25% |
| Random Forest | AUC | 99.83% |

The accuracy of the dummy model shows why accuracy alone is a bad metric when the classes are unbalanced. Random Forest was much better than SGD in this task.

Multiclass classifier (all 10 digits), accuracy with 3-fold cross-validation:

| Model | Accuracy per fold |
|---|---|
| SGD | 87.7%, 85.8%, 87.0% |
| StandardScaler + SGD | 89.0%, 89.1%, 90.1% |

Scaling the features improved the SGD model. The error analysis showed that many digits were wrongly predicted as 8.

## Tools

Python, pandas, NumPy, Matplotlib, Scikit-Learn, JupyterLab

## How to run

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14 or newer. From this folder:

```bash
uv sync
```

```bash
uv run jupyter lab
```

Then open `pipeline.ipynb` and run the cells in order. The MNIST dataset is downloaded from OpenML on the first run.
