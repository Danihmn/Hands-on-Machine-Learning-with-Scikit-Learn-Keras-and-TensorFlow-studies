# Hands-On Machine Learning – Study Projects

My study projects based on the book **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd edition)** by Aurélien Géron. Each chapter has its own folder with an independent project, where I practice the concepts in Jupyter notebooks.

## Projects

| Chapter | Project | What it does | Status |
|---|---|---|---|
| 1 – The Machine Learning Landscape | [Life Satisfaction vs. GDP per Capita](chapter_1/linear_regression_gpd_per_capita) | Predicts life satisfaction from GDP per capita, comparing Linear Regression (model-based) with k-Nearest Neighbors (instance-based). | Done |
| 2 – End-to-End Machine Learning Project | [California Housing Prices](chapter_2/end_to_end_ml_project) | Predicts median house values with a full workflow: data exploration, preprocessing pipelines, model comparison, hyperparameter tuning and test evaluation. | Done |
| 3 – Classification | [MNIST](chapter_3/mnist) | Classifies handwritten digits (binary and multiclass) and studies performance metrics: confusion matrix, precision/recall, ROC curve and error analysis. | Done |
| 4 – Training Models | [Training Models](chapter_4/training_models) | Studies how models are trained: normal equation, gradient descent, polynomial regression, learning curves, regularization, and logistic and softmax regression. | Done |
| 5 – Support Vector Machines | [Support Vector Machines](chapter_5/support_vector_machines) | Studies SVM classification: linear SVM, the `C` parameter, decision boundary and margins, and polynomial features for nonlinear data. | In progress |

## Repository structure

```text
.
├── chapter_1/
│   └── linear_regression_gpd_per_capita/
├── chapter_2/
│   └── end_to_end_ml_project/
├── chapter_3/
│   └── mnist/
├── chapter_4/
│   └── training_models/
└── chapter_5/
    └── support_vector_machines/
```

## Tech stack

- Python 3.14
- [uv](https://docs.astral.sh/uv/) for dependency management
- JupyterLab
- pandas, NumPy, SciPy
- Matplotlib
- Scikit-Learn

## Getting started

Clone the repository:

```bash
git clone https://github.com/Danihmn/Hands-on-Machine-Learning-with-Scikit-Learn-Keras-and-TensorFlow-studies.git
```

Each project manages its own dependencies. Go to the project folder, for example:

```bash
cd Hands-on-Machine-Learning-with-Scikit-Learn-Keras-and-TensorFlow-studies/chapter_2/end_to_end_ml_project
```

Install the dependencies:

```bash
uv sync
```

Start JupyterLab and open the notebook:

```bash
uv run jupyter lab
```

See each project's README for details.
