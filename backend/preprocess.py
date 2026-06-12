import numpy as np
import joblib
import os

SELECTED_FEATURES = [
    'age', 'bmi', 'HbA1c_level', 'glucose', 'cholesterol', 'sleep_hours',
    'triglycerides', 'physical_activity', 'family_history', 'stress_level',
    'high_blood_pressure', 'sugar_consumption', 'crp_level',
    'gender_Male', 'smoking_Former', 'smoking_Never',
    'education_level_Secondary', 'education_level_Tertiary',
    'employment_status_Retired', 'employment_status_Unemployed',
]


NUMERIC_FEATURES = [
    'age', 'bmi', 'HbA1c_level', 'glucose', 'cholesterol', 'sleep_hours',
    'triglycerides', 'physical_activity', 'family_history', 'stress_level',
    'high_blood_pressure', 'sugar_consumption', 'crp_level',
]
NUMERIC_IDX = [SELECTED_FEATURES.index(f) for f in NUMERIC_FEATURES]

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_scaler = joblib.load(os.path.join(_BASE_DIR, "scaler.pkl"))
print("✅ Scaler chargé")


def preprocess_input(data: dict) -> np.ndarray:
    
    values = np.array(
        [data.get(col, 0) for col in SELECTED_FEATURES],
        dtype=float
    )

    
    values[NUMERIC_IDX] = _scaler.transform(
        values[NUMERIC_IDX].reshape(1, -1)
    )[0]

    X = values.reshape(1, -1)
    print(f"✅ Shape: {X.shape}")
    return X
