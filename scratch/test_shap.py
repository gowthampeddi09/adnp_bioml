import traceback
import joblib
import numpy as np
import pandas as pd
from src.models.explainability import compute_shap_values

def main():
    model = joblib.load('outputs/models/xgboost_model.pkl')
    X = np.load('data/processed/features_X.npy')
    feature_names = pd.read_csv('data/processed/feature_names.csv')['0'].tolist()
    import shap
    try:
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X, min(50, len(X))))
        shap_values = explainer.shap_values(X[:10])
        print("Success with KernelExplainer!")
    except Exception as e:
        print("Failed!")
        traceback.print_exc()

if __name__ == '__main__':
    main()
