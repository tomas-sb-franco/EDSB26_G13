# Customer churn deployment: integration with the current `modeling.py`

This starter **uses the hyperparameters already set in `src/config.py`** and never calls tuning. Run training once to produce updated export artifacts. It exports the `KEEP_AND_MAYBE` version of each model selected in `MODELS_SELECTED`.

## Install files

Copy `pipeline/modeling.py` to your project's `pipeline/modeling.py` (make a backup of your existing file first). Copy the entire `deployment/` folder into the root of the project. Keep `deployment/__init__.py`.

Run from the project root:

```powershell
python -m pipeline.modeling
```

Outputs:

- Your existing `reports/modeling_results.csv`, `modeling_comparison.csv`, `modeling_history.csv` (same behavior as before).
- `deployment/models/<model_slug>.joblib` (full fitted preprocessing + fitted estimator).
- `deployment/models/<model_slug>.json` (feature order, model name, threshold, reference profile).

Models available in exported files depend on `MODELS_SELECTED`; configure the desired models in `src/config.py`. Exports of the same model replace the previous version in `deployment/models` (unlike the append-only history CSV). Back up those model artifacts before retraining if you need versioning.

## Test the exports

```python
from deployment.inference import available_models, get_model_metadata, predict_churn

print(available_models())
model_name = "CatBoost"
meta = get_model_metadata(model_name)
print(meta["editable_features"])
result = predict_churn(model_name, {})  # Baseline reference profile: unchanged
print(result)
```

Important: `predict_churn` intentionally blocks modifying `Tenure in Months` when `Tenure Category` / `Revenue per Tenure` / `Months Until Expiry` are required, and `Number of Referrals` when `Referral Category` is required. The project-specific feature-engineering rules must be integrated before enabling these sliders. Other dependencies may exist; review them before deployment.

## Requirements / current limitations

- The full `src/` modules remain necessary at inference time, because saved `ChurnPreprocessor` invokes the project's `apply_*` functions. They must be available in Hugging Face with compatible dependency versions.
- The row selected from training data is a coherent starting point, but **review `reference_profile` for personal identifiers, free text and sensitive data** before publication. Export only the necessary, non-identifying predictor columns; publishing a real customer's full record is not appropriate. Prefer an explicitly curated/synthetic reference profile when deploying publicly.
- This code assumes `fit_encoder`, `apply_encoder`, `fit_scaler` and `apply_scaler` preserve the column layout consistently. It deliberately errors on a mismatch; inspect your actual modules if that happens. It also assumes `train_model` returns `(fitted_estimator, results_dataframe)`.
- `MODELS_SELECTED` may include the baseline. For a meaningful deployment, include the models you want to compare.
- Use a trusted source for `.joblib` files, as they are pickle-based.
- The app (`app.py`) is the next stage, once exported artifacts and derived-feature consistency rules are verified.
