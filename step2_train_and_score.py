"""
================================================================================
PenFed × Salesforce Digital Lending — Party Profile Risk Pipeline
STEP 2: Train XGBoost + LightGBM Ensemble → Score Applications
================================================================================

PURPOSE:
    Pulls feature data from the Databricks `loan_applications` Delta table,
    trains an XGBoost + LightGBM ensemble model (mirroring PenFed's current
    JPMML pattern), generates risk scores, and prepares a scored DataFrame
    ready for Salesforce `PartyProfileRisk` writeback in Step 3.

MODEL DESIGN — mirrors PenFed's current JPMML approach:
    - XGBoost gradient boosted trees  (credit risk industry standard)
    - LightGBM gradient boosted trees (fast, low memory, handles sparse features)
    - Ensemble: weighted average of both model probabilities
    - Output: risk_score (0.0–1.0), risk_band (LOW/MEDIUM/HIGH/VERY_HIGH)
    - Threshold: configurable per product line (matches DM Policy concept)

FEATURES USED:
    All bureau, income, employment, and application features from Step 1 table.
    Maps to PenFed's DM Global characteristics + DM Policy rules structure.

REFERENCES:
    PenFed DME April 2023: Analytic Module — JPMML, XGBoost, LightGBM section
    Salesforce Data Model: PartyProfileRisk entity
    XGBoost docs:          https://xgboost.readthedocs.io/en/stable/
    LightGBM docs:         https://lightgbm.readthedocs.io/en/latest/

INSTALL:
    pip install databricks-sql-connector xgboost lightgbm scikit-learn pandas joblib
================================================================================
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from databricks import sql
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Databricks Config ─────────────────────────────────────────────────────────
DATABRICKS_SERVER_HOSTNAME = os.environ["DATABRICKS_SERVER_HOSTNAME"]
DATABRICKS_HTTP_PATH       = os.environ["DATABRICKS_HTTP_PATH"]
DATABRICKS_TOKEN           = os.environ["DATABRICKS_TOKEN"]

# In Databricks UI this maps to:
# My organization → workspace → catalog `workspace` → schema `crm` → table `loan_applications`
FULL_TABLE = "workspace.crm.loan_applications"

# ── Model Config ──────────────────────────────────────────────────────────────
MODEL_OUTPUT_DIR  = "./models"          # Local directory to save trained models
XGB_MODEL_PATH    = f"{MODEL_OUTPUT_DIR}/xgb_party_risk.json"
LGB_MODEL_PATH    = f"{MODEL_OUTPUT_DIR}/lgb_party_risk.txt"
ENCODER_PATH      = f"{MODEL_OUTPUT_DIR}/label_encoders.joblib"

# Ensemble weights — tunable per PenFed's product line thresholds
XGB_WEIGHT = 0.55
LGB_WEIGHT = 0.45

# Risk band thresholds — mirrors DM Policy tiered decisioning
# These map to PenFed's soft/hard pull offer decision boundaries
RISK_BAND_THRESHOLDS = {
    "LOW":       (0.00, 0.20),   # Strong approve candidate
    "MEDIUM":    (0.20, 0.45),   # Standard policy review
    "HIGH":      (0.45, 0.70),   # Enhanced underwriting required
    "VERY_HIGH": (0.70, 1.01),   # High decline probability
}


# ── Feature Definitions ───────────────────────────────────────────────────────
@dataclass
class FeatureConfig:
    """
    Feature sets matching PenFed DM Global bureau characteristics structure.
    Reference: PenFed DME April 2023 — DM Global section
    """
    numeric: list = field(default_factory=lambda: [
        # Bureau features (DM Global — bureau normalization)
        "credit_score",
        "hard_inquiries_6m",
        "delinquencies_24m",
        "existing_accounts",
        "oldest_account_months",
        "revolving_utilization",
        # Income / expense (PartyIncome, PartyExpense)
        "annual_income",
        "monthly_expenses",
        "dti_ratio",
        # Employment (PersonEmployment)
        "months_employed",
        # Application (ApplicationFormProduct)
        "loan_amount",
        "loan_term_months",
        "ltv_ratio",
        # Risk flags (PartyProfileRisk, PartyFinancialAssetLien)
        "lien_count",
        "fraud_score",
    ])

    categorical: list = field(default_factory=lambda: [
        # Maps to Salesforce enum fields
        "credit_score_bureau",    # EFX | EXP | TU
        "employment_status",      # EMPLOYED | SELF_EMPLOYED | RETIRED | UNEMPLOYED
        "employer_industry",
        "loan_purpose",
        "product_type",           # CREDIT_CARD | PERSONAL_LOAN | AUTO | DEPOSIT
    ])

    binary: list = field(default_factory=lambda: [
        "bankruptcy_flag",        # PartyProfileRisk
        "watchlist_flag",         # PartyScreeningSummary — AML/OFAC
    ])

    target: str = "default_flag"


FEAT = FeatureConfig()
ALL_FEATURES = FEAT.numeric + FEAT.categorical + FEAT.binary


# ── Data Loading ──────────────────────────────────────────────────────────────
def load_from_databricks() -> pd.DataFrame:
    """
    Pull loan application features from Databricks Delta table.
    Selects all model features + target label.
    """
    cols = ", ".join(ALL_FEATURES + [FEAT.target, "applicant_id", "application_id"])
    query = f"""
        SELECT {cols}
        FROM {FULL_TABLE}
        WHERE snapshot_date >= CURRENT_DATE - INTERVAL 90 DAYS
        ORDER BY snapshot_date DESC
    """
    log.info("Pulling features from Databricks: %s", FULL_TABLE)
    with sql.connect(
        server_hostname = DATABRICKS_SERVER_HOSTNAME,
        http_path       = DATABRICKS_HTTP_PATH,
        access_token    = DATABRICKS_TOKEN,
    ) as conn:
        with conn.cursor() as cursor:
            cursor.execute(query)
            rows    = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]

    df = pd.DataFrame(rows, columns=columns)
    log.info("Loaded %d records with %d columns.", len(df), len(df.columns))
    return df


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(
    df: pd.DataFrame,
    encoders: dict = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """
    Encode categoricals, fill nulls, cast booleans.
    If fit=True, fits new LabelEncoders (training).
    If fit=False, uses existing encoders (inference).
    """
    df = df.copy()

    # Fill nulls
    df[FEAT.numeric] = df[FEAT.numeric].fillna(df[FEAT.numeric].median())
    df[FEAT.categorical] = df[FEAT.categorical].fillna("UNKNOWN")
    df[FEAT.binary] = df[FEAT.binary].fillna(False).astype(int)

    # LTV ratio is null for non-auto products — fill with 0
    df["ltv_ratio"] = df["ltv_ratio"].fillna(0.0)

    # Encode categoricals
    if encoders is None:
        encoders = {}

    for col in FEAT.categorical:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # Handle unseen labels gracefully during inference
            known = set(le.classes_)
            df[col] = df[col].apply(
                lambda x: x if x in known else le.classes_[0]
            )
            df[col] = le.transform(df[col].astype(str))

    # Boolean → int
    if FEAT.target in df.columns:
        df[FEAT.target] = df[FEAT.target].astype(int)

    return df, encoders


# ── XGBoost Model ─────────────────────────────────────────────────────────────
def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> xgb.XGBClassifier:
    """
    Train XGBoost binary classifier.
    Hyperparameters aligned with credit risk use case (imbalanced classes).
    Reference: PenFed DME April 2023 — Analytic Module, XGBoost
    """
    log.info("Training XGBoost model...")

    # Handle class imbalance — common in credit default datasets
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    log.info("  Class ratio neg/pos: %.2f (scale_pos_weight=%.2f)",
             scale_pos_weight, scale_pos_weight)

    model = xgb.XGBClassifier(
        n_estimators       = 500,
        max_depth          = 6,          # Shallow trees — avoid overfitting
        learning_rate      = 0.05,
        subsample          = 0.8,
        colsample_bytree   = 0.8,
        min_child_weight   = 5,
        scale_pos_weight   = scale_pos_weight,
        objective          = "binary:logistic",
        eval_metric        = "auc",
        use_label_encoder  = False,
        random_state       = 42,
        n_jobs             = -1,
        early_stopping_rounds = 30,
    )

    model.fit(
        X_train, y_train,
        eval_set           = [(X_val, y_val)],
        verbose            = False,
    )

    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    log.info("  XGBoost Validation AUC: %.4f", val_auc)
    log.info("  Best iteration: %d", model.best_iteration)
    return model


# ── LightGBM Model ────────────────────────────────────────────────────────────
def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> lgb.LGBMClassifier:
    """
    Train LightGBM binary classifier.
    Reference: PenFed DME April 2023 — Analytic Module, LightGBM
    """
    log.info("Training LightGBM model...")

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    model = lgb.LGBMClassifier(
        n_estimators       = 500,
        max_depth          = 7,
        learning_rate      = 0.05,
        num_leaves         = 63,
        subsample          = 0.8,
        colsample_bytree   = 0.8,
        min_child_samples  = 20,
        scale_pos_weight   = scale_pos_weight,
        objective          = "binary",
        metric             = "auc",
        random_state       = 42,
        n_jobs             = -1,
        verbose            = -1,
    )

    callbacks = [lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)]

    model.fit(
        X_train, y_train,
        eval_set   = [(X_val, y_val)],
        callbacks  = callbacks,
    )

    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    log.info("  LightGBM Validation AUC: %.4f", val_auc)
    return model


# ── Scoring ───────────────────────────────────────────────────────────────────
def score_to_risk_band(score: float) -> str:
    """
    Convert probability score to risk band.
    Bands mirror PenFed's DM Policy tiered decisioning structure.
    Reference: PenFed DME April 2023 — DM Policy section
    """
    for band, (low, high) in RISK_BAND_THRESHOLDS.items():
        if low <= score < high:
            return band
    return "VERY_HIGH"


def ensemble_score(
    xgb_model: xgb.XGBClassifier,
    lgb_model: lgb.LGBMClassifier,
    X: pd.DataFrame,
) -> pd.Series:
    """
    Weighted ensemble probability. Mirrors JPMML multi-model pattern.
    """
    xgb_proba = xgb_model.predict_proba(X)[:, 1]
    lgb_proba = lgb_model.predict_proba(X)[:, 1]
    return pd.Series(
        XGB_WEIGHT * xgb_proba + LGB_WEIGHT * lgb_proba,
        index=X.index,
    )


# ── Feature Importance ────────────────────────────────────────────────────────
def log_feature_importance(
    xgb_model: xgb.XGBClassifier,
    lgb_model: lgb.LGBMClassifier,
    feature_names: list,
    top_n: int = 10,
):
    """Log top feature drivers — useful for DM Global characteristic tuning."""
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=feature_names)
    lgb_imp = pd.Series(lgb_model.feature_importances_, index=feature_names)
    ensemble_imp = (XGB_WEIGHT * xgb_imp + LGB_WEIGHT * lgb_imp).sort_values(
        ascending=False
    )
    log.info("Top %d feature importances (ensemble):", top_n)
    for feat, imp in ensemble_imp.head(top_n).items():
        log.info("  %-35s %.4f", feat, imp)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    import os
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    # ── 1. Load data from Databricks ──────────────────────────────────────────
    df_raw = load_from_databricks()

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    df_processed, encoders = preprocess(df_raw, fit=True)

    X = df_processed[ALL_FEATURES]
    y = df_processed[FEAT.target]

    log.info("Feature matrix shape: %s | Default rate: %.2f%%",
             X.shape, y.mean() * 100)

    # ── 3. Train / validation split (stratified) ──────────────────────────────
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size    = 0.2,
        stratify     = y,
        random_state = 42,
    )
    log.info("Train: %d | Val: %d", len(X_train), len(X_val))

    # ── 4. Train models ───────────────────────────────────────────────────────
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val)
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)

    # ── 5. Ensemble evaluation ────────────────────────────────────────────────
    ensemble_proba = ensemble_score(xgb_model, lgb_model, X_val)
    ensemble_auc   = roc_auc_score(y_val, ensemble_proba)
    log.info("Ensemble Validation AUC: %.4f", ensemble_auc)

    ensemble_preds = (ensemble_proba >= 0.5).astype(int)
    log.info("Classification report (threshold=0.50):\n%s",
             classification_report(y_val, ensemble_preds,
                                   target_names=["No Default", "Default"]))

    log_feature_importance(xgb_model, lgb_model, ALL_FEATURES)

    # ── 6. Score ALL records (full inference pass) ────────────────────────────
    log.info("Scoring all %d records...", len(df_processed))
    X_all       = df_processed[ALL_FEATURES]
    risk_scores = ensemble_score(xgb_model, lgb_model, X_all)

    df_scored = df_raw[["applicant_id", "application_id", "product_type"]].copy()
    df_scored["risk_score"]   = risk_scores.round(6).values
    df_scored["risk_band"]    = df_scored["risk_score"].apply(score_to_risk_band)
    df_scored["model_version"] = "xgb-lgb-ensemble-v1"
    df_scored["scored_at"]    = pd.Timestamp.utcnow().isoformat()

    # Distribution summary
    log.info("Risk band distribution:\n%s",
             df_scored["risk_band"].value_counts().to_string())

    # ── 7. Save models + encoders ─────────────────────────────────────────────
    xgb_model.save_model(XGB_MODEL_PATH)
    lgb_model.booster_.save_model(LGB_MODEL_PATH)
    joblib.dump(encoders, ENCODER_PATH)
    log.info("Models saved to: %s", MODEL_OUTPUT_DIR)
    log.info("  XGBoost:  %s", XGB_MODEL_PATH)
    log.info("  LightGBM: %s", LGB_MODEL_PATH)
    log.info("  Encoders: %s", ENCODER_PATH)

    # ── 8. Save scored output for Step 3 ─────────────────────────────────────
    scored_csv = f"{MODEL_OUTPUT_DIR}/scored_applications.csv"
    df_scored.to_csv(scored_csv, index=False)
    log.info("Scored output saved: %s", scored_csv)
    log.info("Step 2 complete. %d applications scored.", len(df_scored))
    log.info("Next: Run step3_update_salesforce.py")

    return df_scored


if __name__ == "__main__":
    main()
