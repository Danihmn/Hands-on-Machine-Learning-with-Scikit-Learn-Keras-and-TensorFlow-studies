# Support Vector Machines

A project from my studies of **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd edition)** by Aurélien Géron.

**Chapter studied:** Chapter 5 – Support Vector Machines

**Status:** In progress

## What it does

The notebook [`svm.ipynb`](svm.ipynb) studies classification with Support Vector Machines (SVM). It starts with a linear SVM classifier and the `C` parameter, and then uses polynomial features to classify data that is not linearly separable. The decision boundary and the margins of each model are plotted.

## Dataset

- **Iris**, loaded with `load_iris`: 150 flowers, using only the petal length and petal width to detect *Iris virginica*.
- **Moons**, generated with `make_moons`: 100 instances in two interleaving half circles, with noise of 0.5.

## Workflow

1. **Linear SVM classification:** `StandardScaler` and `LinearSVC(C=1)` in a pipeline, with a plot of the decision boundary and margins, and predictions for two new flowers.
2. **Nonlinear SVM classification:** `PolynomialFeatures(degree=3)`, `StandardScaler` and `LinearSVC` in a pipeline, with a plot of the curved decision boundary.

## Results

Predictions of the linear SVM on the Iris dataset:

| Petal length (cm) | Petal width (cm) | *Virginica*? |
|---|---|---|
| 5.5 | 1.7 | Yes |
| 5.0 | 1.5 | No |

## Next steps

- SVM kernels
- SVM regression

## Tools

Python, pandas, Matplotlib, Scikit-Learn, JupyterLab

## How to run

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14 or newer. From this folder:

```bash
uv sync
```

```bash
uv run jupyter lab
```

Then open `svm.ipynb` and run the cells in order.
