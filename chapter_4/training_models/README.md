# Training Models

A project from my studies of **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd edition)** by Aurélien Géron.

**Chapter studied:** Chapter 4 – Training Models

**Status:** In progress

## What it does

The notebook [`training_models.ipynb`](training_models.ipynb) studies how linear models are trained. It finds the parameters with the normal equation and with gradient descent, first by hand with NumPy and then with Scikit-Learn. After that, it moves to polynomial regression, learning curves and regularization.

## Dataset

Synthetic data generated with NumPy, with 100 instances and Gaussian noise in each set:

- **Linear:** `y = 4 + 3x + noise`
- **Quadratic:** `y = 6x² + x + 2 + noise`

## Workflow

1. **Normal equation:** calculates the best parameters in a single step, compared with `LinearRegression`.
2. **Batch Gradient Descent:** implemented by hand, using the whole training set in each step.
3. **Stochastic Gradient Descent:** implemented by hand with a learning schedule, then with `SGDRegressor`.
4. **Polynomial regression:** `PolynomialFeatures` with a linear model to fit the quadratic data.
5. **Learning curves:** `learning_curve` to compare an underfitting linear model with a 10th-degree polynomial model.
6. **Regularization:** `Ridge`, `SGDRegressor` with an L2 penalty, `Lasso` and `ElasticNet`.

## Results

Parameters found for the linear data:

| Method | Intercept | Weight |
|---|---|---|
| Real values (without noise) | 4 | 3 |
| Normal equation | 4.215 | 2.770 |
| `LinearRegression` | 4.215 | 2.770 |
| Batch Gradient Descent | 4.215 | 2.770 |
| Stochastic Gradient Descent (by hand) | 4.211 | 2.749 |
| `SGDRegressor` | 4.213 | 2.773 |

Batch Gradient Descent reached the same solution as the normal equation, and the stochastic versions got very close to it.

Parameters found for the quadratic data, with `PolynomialFeatures(degree=2)` and `LinearRegression`:

| | Intercept | x | x² |
|---|---|---|---|
| Real values (without noise) | 2 | 1 | 6 |
| Learned values | 1.781 | 0.934 | 6.065 |

Predictions of the regularized models for `x = 1.5`:

| Model | Prediction |
|---|---|
| `Ridge(alpha=0.1)` | 20.880 |
| `SGDRegressor` (L2 penalty) | 20.870 |
| `Lasso(alpha=0.1)` | 20.934 |
| `ElasticNet(l1_ratio=0.5)` | 20.937 |

These models were trained on the quadratic data without polynomial features, so they show how to use each regularization technique, not a good fit. The real value without noise is 17.

## Next steps

- Early stopping

## Tools

Python, NumPy, Matplotlib, Scikit-Learn, JupyterLab

## How to run

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14 or newer. From this folder:

```bash
uv sync
```

```bash
uv run jupyter lab
```

Then open `training_models.ipynb` and run the cells in order.
