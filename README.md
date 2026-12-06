# Telco Customer Churn Prediction and Retention Management

**Group 13 — Enterprise Data Science Bootcamp (EDSB)**  
NOVA IMS · 2026–2027

| Name | Student ID |
|---|---|
| David Jorge | 20250300 |
| Gonçalo Pais | 20251645 |
| João Rosa | 20250317 |
| Tomás Franco | 20250308 |

## 1. Project Overview

This project aims to develop a machine learning solution
to predict customer churn in the telecommunications
industry.

The main objective is to identify customers who are
more likely to leave the company and provide actionable
insights to support customer retention strategies.

## 2. Project Structure

The repository follows a modular architecture: `src/` contains reusable functions, `pipeline/` combines
them in intermediate workflows and `main.py` orchestrates the main execution sequence.

```text
EDSB26_G13/
├── .github/                         # GitHub automation settings
│   └── workflows/                   # Automated workflow definitions
│       └── churn-ml-pipeline.yml     # Machine learning pipeline workflow
├── artifacts/                       # Saved models and supporting artifacts [generated]
│   ├── best_model/                  # Best development model and metadata
│   ├── feature_selection/           # Feature selection outputs
│   └── final_model/                 # Final fitted model and evaluation artifacts
├── data/                            # Original and intermediate datasets
│   ├── cleaned/                     # Cleaned datasets [generated]
│   ├── engineered/                  # Datasets with engineered features [generated]
│   ├── merged/                      # Integrated customer datasets [generated]
│   ├── raw/                         # Original input data; kept unchanged
│   └── split/                       # Training, validation and test subsets [generated]
├── models/                          # Best historical model versions and associated artifacts [generated]
│   ├── baseline_(base_rate)/        # Class-prevalence benchmark
│   ├── catboost/                    # CatBoost classifier
│   ├── decision_tree/               # Decision Tree classifier
│   ├── histgradientboosting/        # Histogram-based gradient boosting
│   ├── k-nearest_neighbors/         # K-Nearest Neighbors classifier
│   ├── lightgbm/                    # LightGBM classifier
│   ├── logistic_regression/         # Logistic Regression classifier
│   ├── random_forest/               # Random Forest classifier
│   └── xgboost/                     # XGBoost classifier
├── pipeline/                        # Intermediate workflows combining reusable functions from src/
│   ├── eda.py                       # Exploratory data analysis and profiling
│   ├── feature_importance.py        # Predictor importance analysis
│   ├── feature_selection.py         # Feature selection and subset application
│   ├── featuring.py                 # Feature transformation workflows
│   ├── model_evaluation.py          # Performance and threshold evaluation
│   ├── modeling.py                  # Development and final model training
│   ├── preprocessing.py             # Data preparation, engineering and splitting
│   └── tuning.py                    # Hyperparameter optimisation
├── references/                      # Supporting documentation and reference material
├── reports/                         # Model analytics, execution history, SHAP and quality reports [generated]
├── src/                             # Python functions and configuration
│   ├── a_prep/                      # Data loading, cleaning, feature engineering and splitting
│   ├── b_eda/                       # Exploratory analysis and data profiling
│   ├── c_transformers/              # Outlier treatment, scaling, power transformation and encoding
│   ├── d_feat_select/               # Feature selection and redundancy analysis
│   ├── e_modeling/                  # Model training, evaluation, threshold optimization, persistence and quality assessment
│   ├── f_inference/                 # Prediction using trained model artifacts
│   ├── g_analytics/                 # Analytics and reporting
│   ├── h_shap/                      # SHAP data preparation and explainability
│   ├── z_config/                    # Centralized project configuration
│   └── __init__.py
├── tests/                           # Automated project tests
│   ├── __init__.py
│   ├── test_cleaning.py              # Data cleaning tests
│   ├── test_feature_engineering.py   # Feature engineering tests
│   ├── test_loading.py               # Data loading tests
│   └── test_model.py                 # Model-related tests
├── .gitignore                       # Git exclusion rules
├── main.py                          # Main pipeline entry point and orchestration
├── README.md                        # Project documentation
├── requirements.txt                 # Python package dependencies
└── telco_churn_app.py                # Interactive Gradio application
```

Keep the original input data in `data/raw/` unchanged. The other data directories contain intermediate or processed outputs.

Directories marked as `[generated]` are created during the execution
of the corresponding project workflows and may not be present when
the repository is first cloned.

## 3. Methodology

### 3.1. Data preparation and feature engineering

The telecommunications customer data is loaded, merged and cleaned. Additional predictors are then created through feature engineering.

The classification task focuses on existing customers (`Churned` and `Stayed`); newly joined customers are excluded from the modeling population. 

The project uses a stratified hold-out split. The modeling population consists of 6,589 customers,
with a churn rate of approximately 28.4%.

| Dataset | Share | Customers | Churned | Stayed |
|---|---:|---:|---:|---:|
| Training | 70% | 4,612 | 1,308 | 3,304 |
| Validation | 15% | 988 | 280 | 708 |
| Test | 15% | 989 | 281 | 708 |
| Total | 100% | 6,589 | 1,869 | 4,720 |

The training set is used for feature selection and model training. The validation set supports model comparison and classification threshold optimization. The test set is reserved for final evaluation.

This stage can be executed independently using `pipeline/preprocessing.py`.

### 3.2. Exploratory Data Analysis (EDA)

Exploratory Data Analysis includes outlier detection using the Interquartile Range (IQR) method and automated data profiling using `ydata-profiling`.

This stage can be executed independently using `pipeline/eda.py`.

### 3.3. Feature Transformation

Feature transformation is performed to prepare the predictors according to the requirements of different feature selection methods and machine learning algorithms. The transformations include:

- Outlier treatment: reduces the influence of extreme values using the Interquartile Range (IQR) method.
- Power transformation: applies the Yeo-Johnson method to reduce skewness in numerical features.
- Categorical encoding: converts categorical features into numerical representations suitable for machine learning algorithms.
- Feature scaling: standardises numerical features to ensure comparable scales.

These transformations are applied selectively according to the requirements of each method and model. To prevent data leakage, transformations are fitted only on the data used for training at each stage and subsequently applied to validation
or test data without refitting.

The transformers are implemented in `src/c_transformers/` and integrated into the feature selection and modeling workflows.

### 3.4. Feature selection

Feature selection aims to remove irrelevant, redundant and weakly predictive variables and reduce the risk of overfitting. The project's feature-selection methodology uses five-fold cross-validation to assess selection stability on training data.

- **Categorical features:** Chi-Square test; retain features selected in at least four of five folds.
- **Non-binary numerical features:** Spearman correlation screening (`|rho| > 0.8`) with Decision Tree importance to resolve correlated groups, followed by Recursive Feature Elimination (RFE), Lasso and Decision Tree feature selection.
- **Binary features:** RFE, L1-regularised Logistic Regression and Decision Tree feature selection.

For the numerical and binary selection methods, a method counts as a vote when the feature is selected in at least three of five folds. Features supported by three methods are classified as `KEEP`, two as `TRY WITH AND WITHOUT`, and zero or one as `REMOVE`. Correlation-based removals are handled before the subsequent selection methods.

This stage can be executed independently using `pipeline/feature_selection.py`.

### 3.5. Model Development

Each selected model is trained on the training dataset (70%) and evaluated on
the validation dataset (15%), using model-specific transformations,
selected features and tuning hyperparameters.

Models are evaluated using classification and probability-based metrics,
including ROC-AUC, PR-AUC, F1-score, Precision, Recall, Accuracy,
Balanced Accuracy, Log Loss, Brier Score and MCC.

The optimal classification threshold is determined by maximizing
the validation F1-score across thresholds ranging from 0.05 to 0.95,
in increments of 0.01.

Validation ROC-AUC is the primary model selection criterion. The best
historical version of each algorithm and the best overall model are saved,
together with their configurations, selected features and fitted transformers.

All executions are recorded in `model_execution_history.csv`.

The best model is retrained using the combined training and validation
datasets (85%), preserving its selected features, hyperparameters and
optimized classification threshold.

The transformation pipeline is refitted, and the final model is evaluated
on the independent test dataset (15%).

The final model and its artifacts are saved for deployment and reporting.

These procedures are implemented in `pipeline/modeling.py`
and `src/e_modeling/`, and orchestrated by `main.py`.

### 3.6. Model Explainability (SHAP)

SHAP is used to explain the contribution of individual features to churn
predictions.

Depending on the explainability configuration, the analysis generates:
- Global feature importance based on mean absolute SHAP values.
- Beeswarm plots showing feature impact on churn probability.
- Dependence plots for the most important features.

These steps are implemented in `src/h_shap/`.

### 3.7. Model Quality Gate

The final model must satisfy three minimum performance requirements:

- ROC-AUC >= 0.70
- F1-score >= 0.50
- PR-AUC above the no-skill baseline (test churn rate)

If any requirement fails, the main pipeline terminates with an error.
Quality gate results are exported in JSON and Markdown formats.

This procedure is implemented in `src/e_modeling/quality_gate.py`.

### 3.8. Model Inference

The saved final model, fitted transformations, selected features and
classification threshold are loaded to support churn predictions.

The inference process validates the required input features, applies the
previously fitted transformations and estimates churn probabilities and
binary classifications for individual customers or batches of customers.

The model loading mechanism supports both local execution and deployment
on Hugging Face Spaces.

These procedures are implemented in `src/f_inference/`.

### 3.9. Analytics and Reporting

Model analytics use saved artifacts and execution history to generate:

- Model comparison dashboard with interactive dataset filters.
- Confusion matrix comparisons.
- ROC and Precision-Recall curve comparisons.
- Classification threshold analysis.
- Business quadrant analysis combining churn probability and Monthly Charge
  to identify high-risk, high-value customers.

This optional stage is implemented in `src/g_analytics/` and coordinated
by `src/g_analytics/run_analytics.py`.

### 3.10. Pipeline Orchestration

The end-to-end model development workflow is orchestrated by `main.py`,
integrating the intermediate workflows from `pipeline/` and the reusable
components from `src/`.

EDA and analytics are optional stages, while final model training,
artifact persistence, SHAP analysis and quality assessment are integrated
into the main execution workflow.

## 4. Installation

Use Python 3.13 and Git.

Clone the repository and open its root directory:

```bash
git clone <repository-url>
cd EDSB26_G13
```

Replace `<repository-url>` with the actual repository URL.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

In VS Code, select the interpreter from `.venv` using **Python: Select Interpreter**. Before running the pipeline, ensure that the required original input files are available in `data/raw/` with the names expected by the project configuration.

## 5. Execution

Run commands from the repository root with the virtual environment activated.

### 5.1. Main pipeline

```bash
python main.py
```

This executes preprocessing, model-specific feature selection, model development, threshold optimization, best-model selection, final training and test evaluation, model persistence, SHAP analysis and the quality gate.

### 5.2. Gradio application

```bash
python telco_churn_app.py
```

Open the local URL displayed in the terminal. The application is intended to use the trained model and supporting artifacts for customer churn prediction. Ensure the required model artifacts are available and the quality gate has passed before relying on predictions.

### 5.3. Optional workflows

Hyperparameter tuning, exploratory data analysis and model analytics
are maintained as separate workflows:

- `pipeline/tuning.py`
- `pipeline/eda.py`
- `src/g_analytics/run_analytics.py`

Inspect the corresponding modules for their execution entry points
and configuration before running them.

### 5.4. Automated tests

```bash
python -m pytest tests
```

The test suite includes checks for data loading, cleaning, feature engineering and modeling. The GitHub Actions workflow is defined in `.github/workflows/churn-ml-pipeline.yml`.

## 6. Models and Results

### 6.1. Candidate Models

The project supports the following candidate models. The subset executed
in each development run is controlled by `MODELS_SELECTED`, while
model-specific hyperparameters and transformation pipelines are defined
in `MODEL_CONFIGS`.

| Model | Description |
|---|---|
| Baseline (Base Rate) | Reference model based on the observed class prevalence. |
| Logistic Regression | Linear probabilistic classifier. |
| Decision Tree | Rule-based tree classifier. |
| Random Forest | Ensemble of decision trees. |
| K-Nearest Neighbors | Similarity-based classifier. |
| HistGradientBoosting | Histogram-based gradient boosting. |
| XGBoost | Gradient-boosted decision trees. |
| LightGBM | Efficient gradient-boosted tree implementation. |
| CatBoost | Gradient boosting with support for categorical features. |

### 6.2. Evaluation Framework

Model evaluation considers ranking performance, classification
performance and probability estimation quality.

| Metric | Interpretation |
|---|---|
| ROC-AUC | Ability to rank churners above non-churners independently of the classification threshold. |
| PR-AUC (Average Precision) | Precision-recall performance with emphasis on the positive class. |
| Precision | Proportion of predicted churners who actually churn. |
| Recall | Proportion of actual churners correctly identified. |
| F1-score | Harmonic mean of precision and recall. |
| Accuracy | Overall proportion of correct predictions. |
| Balanced Accuracy | Mean recall across both classes. |
| Log Loss | Penalizes incorrect and overconfident probability estimates. |
| Brier Score | Mean squared error of predicted probabilities. |
| Matthews Correlation Coefficient (MCC) | Classification performance accounting for all confusion matrix outcomes. |

Validation ROC-AUC is the primary model selection criterion, while
validation F1-score is used to optimize the classification threshold.

During development, classification metrics are calculated using the
configured threshold. The optimized threshold is subsequently applied
during final model evaluation.

The final model is evaluated on the independent test dataset.

### 6.3. Results and Artifacts

The project maintains the best historical version of each algorithm
and the best overall model, selected according to validation ROC-AUC.

The selected model is subsequently retrained using the combined
training and validation datasets and evaluated on the test dataset.

| Location / File | Role |
|---|---|
| `artifacts/feature_selection/` | Feature selection outputs. |
| `artifacts/best_model/` | Best overall development model, metadata and analytics. |
| `artifacts/final_model/` | Final trained model, metadata, analytics and SHAP data. |
| `models/` | Best historical version of each evaluated model. |
| `model_execution_history.csv` | Performance metrics and configurations from all model executions. |
| `model_comparison_dashboard.html` | Interactive comparison of the latest execution of each non-baseline model. |

Additional analytics include confusion matrices, ROC and Precision-Recall
curves, threshold analysis and business quadrant analysis.

SHAP outputs include global feature importance, beeswarm plots and
dependence plots, according to the explainability configuration.

### 6.4. Model Quality Gate

The final model is assessed against three predefined performance
requirements on the independent test dataset.

| Metric | Requirement |
|---|---|
| ROC-AUC | >= 0.70 |
| F1-score | >= 0.50 |
| PR-AUC (Average Precision) | Above the no-skill baseline (test churn rate). |

All requirements must be satisfied for the quality gate to pass.

The results are recorded in `quality_gate.json` and `quality_gate.md`
and included in the GitHub Actions summary when applicable.

If any requirement fails, the main pipeline terminates with an error.

## 7. Technologies

| Technology | Purpose |
|---|---|
| Python | Core programming language. |
| Pandas and NumPy | Data manipulation and numerical operations. |
| Scikit-learn | Feature transformation, feature selection, modeling and evaluation. |
| XGBoost, LightGBM and CatBoost | Gradient boosting algorithms. |
| SHAP | Model explainability and feature contribution analysis. |
| ydata-profiling | Automated exploratory data analysis and data profiling. |
| Matplotlib, Seaborn and Plotly | Data visualization, model performance analysis and interactive dashboards. |
| Joblib | Model serialization and artifact persistence. |
| Gradio | Interactive application for customer churn prediction. |
| Hugging Face Spaces and spaces | Application hosting and deployment support. |
| Jupyter and ipykernel | Interactive development and notebook execution. |
| Jupytext | Synchronization between Jupyter notebooks and Python scripts. |
| Black | Automated Python code formatting. |
| pathlib | File system path management. |
| setuptools | Python packaging and dependency compatibility. |
| pytest | Automated testing and code validation. |
| Git and GitHub | Version control and collaborative development. |
| GitHub Actions | Continuous integration, workflow automation and model quality assessment. |

Project dependencies are managed through `requirements.txt`.

## 8. Authors and Acknowledgments

**Group 13 — Enterprise Data Science Bootcamp, NOVA IMS (2026–2027).**

| Name | Student ID |
|---|---|
| David Jorge | 20250300 |
| Gonçalo Pais | 20251645 |
| João Rosa | 20250317 |
| Tomás Franco | 20250308 |


