# Run this cell AFTER all model-training and evaluation cells have completed.
# It avoids pickling XGBoost objects: XGBoost models are saved in native JSON format.

import os
import joblib
import sklearn
from sklearn.linear_model import LinearRegression

STACK_NAME = "Stacking (RF+XGB+LGBM+MLP)"

# The notebook's Linear Regression baseline was evaluated but not retained in `fitted`.
# Fit it once more (fast) so the dashboard can display its prediction too.
fitted["Linear Regression"] = LinearRegression().fit(X_train, y_train)

# 1) Save all regular sklearn/LightGBM estimators, excluding XGBoost and Stacking.
safe_models = {
    name: model for name, model in fitted.items()
    if name not in ["XGBoost", STACK_NAME]
}

bundle = {
    "models": safe_models,
    "features": FEATURES,
    "city_codes": CITY_CODES,
    "metrics": res.to_dict(orient="records"),
    "sklearn_version": sklearn.__version__,
    "xgboost_version": __import__("xgboost").__version__,
}
joblib.dump(bundle, "models_bundle.pkl", compress=3)

# 2) Save the standalone XGBoost model using XGBoost's native JSON format.
fitted["XGBoost"].save_model("xgboost_model.json")

# 3) Decompose Stacking into its fitted base estimators and meta-estimator.
# StackingRegressor estimator order: RF, XGB, LightGBM, MLP.
stack = fitted[STACK_NAME]
stack_parts = {
    "rf": stack.estimators_[0],
    "lgbm": stack.estimators_[2],
    "mlp": stack.estimators_[3],
    "meta": stack.final_estimator_,
}
joblib.dump(stack_parts, "stacking_components.pkl", compress=3)
stack.estimators_[1].save_model("stack_xgboost_model.json")

print("Export complete")
print("Regular models:", list(safe_models.keys()))
print("Additional files: xgboost_model.json, stack_xgboost_model.json, stacking_components.pkl")
print("scikit-learn:", sklearn.__version__)
print("XGBoost:", __import__("xgboost").__version__)

# Download all four files from Google Colab.
from google.colab import files
for filename in [
    "models_bundle.pkl",
    "xgboost_model.json",
    "stack_xgboost_model.json",
    "stacking_components.pkl",
]:
    files.download(filename)
