# California Housing Prices – End-to-End ML Project

A project from my studies of **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd edition)** by Aurélien Géron.

**Chapter studied:** Chapter 2 – End-to-End Machine Learning Project

## What it does

The notebook [`pipeline.ipynb`](pipeline.ipynb) builds a regression model that predicts the median house value (`median_house_value`) of California districts, going through every step from loading the raw data to evaluating the final model.

## Dataset

The California housing dataset from [ageron/data](https://github.com/ageron/data), with 20,640 districts and 10 columns. It is included in [`datasets/`](datasets), and the notebook only downloads it again if the archive is missing.

## Workflow

1. **Load and inspect the data:** summary statistics, category counts and histograms.
2. **Split train and test sets:** random shuffling, hashing of identifiers, Scikit-Learn's `train_test_split`, and stratified sampling by income category.
3. **Explore the training set:** geographic scatter plots, correlation matrix and scatter matrix.
4. **Create new attributes:** rooms per house, bedrooms ratio and people per house.
5. **Clean and encode:** median imputation for missing values, `OrdinalEncoder` and `OneHotEncoder` for `ocean_proximity`.
6. **Scale features:** min-max scaling, standardization and target transformation with `TransformedTargetRegressor`.
7. **Write custom transformers:** `FunctionTransformer`, a `StandardScaler` clone and a transformer that measures similarity to K-Means geographic clusters.
8. **Build the preprocessing pipeline:** `Pipeline` and `ColumnTransformer` combining ratios, log transforms, cluster similarities and categorical encoding into 24 features.
9. **Train and compare models:** Linear Regression, Decision Tree and Random Forest, validated with cross-validation.
10. **Tune hyperparameters:** `GridSearchCV` and `RandomizedSearchCV`.
11. **Evaluate the final model:** feature importances, test set error and a 95% confidence interval.

## Results

Root mean squared error (RMSE) in USD, lower is better:

| Model | Evaluated on | RMSE |
|---|---|---|
| Linear Regression | Training set | 68,973 |
| Decision Tree | Training set | 0 (overfitting) |
| Decision Tree | 10-fold cross-validation (mean) | 67,367 |
| Random Forest | 10-fold cross-validation (mean) | 47,125 |
| Random Forest + Grid Search | 3-fold cross-validation (best) | 44,080 |
| Random Forest + Randomized Search | 3-fold cross-validation (best) | 42,103 |
| **Final model** | **Test set** | **41,422** (95% CI: 39,273 – 43,465) |

The final model is the best estimator from the randomized search (45 geographic clusters and `max_features=9`). Median income was its most important feature.

## Tools

Python, pandas, NumPy, SciPy, Matplotlib, Scikit-Learn, JupyterLab

## How to run

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14 or newer. From this folder:

```bash
uv sync
```

```bash
uv run jupyter lab
```

Then open `pipeline.ipynb` and run the cells in order. One cell in the encoding section raises an error on purpose, to show how `OneHotEncoder` reacts to unknown categories. **Run All** stops there, so continue from the next cell.
