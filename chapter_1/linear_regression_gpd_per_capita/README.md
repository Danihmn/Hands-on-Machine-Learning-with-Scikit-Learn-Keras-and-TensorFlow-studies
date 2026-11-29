# Life Satisfaction vs. GDP per Capita

A small project from my studies of **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd edition)** by Aurélien Géron.

**Chapter studied:** Chapter 1 – The Machine Learning Landscape

## What it does

The notebook [`gpd_per_capita.ipynb`](gpd_per_capita.ipynb) predicts a country's life satisfaction from its GDP per capita, using two different learning approaches:

1. Loads the `lifesat` dataset from the book's data repository ([ageron/data](https://github.com/ageron/data)).
2. Plots GDP per capita against life satisfaction in a scatter plot.
3. Trains a **Linear Regression** model (model-based learning).
4. Trains a **k-Nearest Neighbors** regressor with 3 neighbors (instance-based learning).
5. Predicts the life satisfaction for a new GDP per capita value with both models.

## Results

Predictions for a GDP per capita of 59,687.49 USD:

| Model | Learning approach | Predicted life satisfaction |
|---|---|---|
| `LinearRegression` | Model-based | 7.80 |
| `KNeighborsRegressor(n_neighbors=3)` | Instance-based | 7.30 |

## What I learned

- The difference between model-based and instance-based learning.
- Scikit-Learn expects `X` as a 2D array (rows and columns), so I used `lifesat[["GDP per capita (USD)"]]`.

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

Then open `gpd_per_capita.ipynb` and run all cells. An internet connection is needed, because the dataset is downloaded when the notebook runs.
