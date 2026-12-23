"""Shared feature-engineering code (used by the notebook AND by the API / Streamlit app)."""
import pandas as pd

FE_SCALE_COLS = ['BadDays_Total', 'ChronicCount', 'RiskBehaviors', 'BMI_Category',
                 'Age_x_GenHealth', 'Age_x_DiffWalking', 'Age_x_Diabetic', 'DiffWalk_x_Health']


def engineer_features(X_raw, X_proc):
    """Add the new features to the already-preprocessed data.

    X_raw  : raw dataframe (before the preprocessor)
    X_proc : output of the preprocessor for the same rows (same index)
    """
    out = X_proc.copy()
    yes = lambda c: (X_raw[c] == 'Yes').astype(float)
    diabetic = (X_raw['Diabetic'] == 'Yes').astype(float)

    out['BadDays_Total'] = (X_raw['PhysicalHealth'] + X_raw['MentalHealth']).astype(float)
    out['ChronicCount'] = yes('Stroke') + yes('KidneyDisease') + yes('Asthma') + yes('SkinCancer') + diabetic
    out['RiskBehaviors'] = yes('Smoking') + yes('AlcoholDrinking') + (X_raw['PhysicalActivity'] == 'No').astype(float)
    out['BMI_Category'] = pd.cut(X_raw['BMI'], bins=[0, 18.5, 25, 30, float('inf')],
                                 labels=False, right=False).astype(float)
    out['Sleep_Abnormal'] = ((X_raw['SleepTime'] < 6) | (X_raw['SleepTime'] > 9)).astype(float)
    # AgeCategory: 0..12 (older = higher) | GenHealth: 0 = Poor ... 4 = Excellent
    out['Age_x_GenHealth'] = out['AgeCategory'] * (4 - out['GenHealth'])
    out['Age_x_DiffWalking'] = out['AgeCategory'] * yes('DiffWalking')
    out['Age_x_Diabetic'] = out['AgeCategory'] * diabetic
    out['DiffWalk_x_Health'] = yes('DiffWalking') * (4 - out['GenHealth'])
    return out


def prepare_for_model(X_raw, preprocessor, fe_scaler, selected_features):
    """Raw dataframe -> exactly the columns the final model was trained on (used in deployment)."""
    X_proc = preprocessor.transform(X_raw)
    X_fe = engineer_features(X_raw, X_proc)
    X_fe[FE_SCALE_COLS] = fe_scaler.transform(X_fe[FE_SCALE_COLS])
    return X_fe[selected_features]