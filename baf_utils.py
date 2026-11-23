"""Fungsi bantu untuk Kasus A: deteksi penipuan pembukaan rekening (BAF, varian Base).

Modul ini harus ada di folder yang sama dengan notebook, karena pipeline yang
disimpan (joblib) merujuk ke fungsi `clean` di sini.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "fraud_bool"
MONTH = "month"

CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]

NUMERIC = [
    "income", "name_email_similarity", "prev_address_months_count",
    "current_address_months_count", "customer_age", "days_since_request",
    "intended_balcon_amount", "zip_count_4w", "velocity_6h", "velocity_24h",
    "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w",
    "credit_risk_score", "email_is_free", "phone_home_valid", "phone_mobile_valid",
    "bank_months_count", "has_other_cards", "proposed_credit_limit", "foreign_request",
    "session_length_in_minutes", "keep_alive_session", "device_distinct_emails_8w",
    "device_fraud_count",
]

FEATURES = NUMERIC + CATEGORICAL

# Menurut datasheet BAF, nilai -1 pada kolom ini berarti data kosong.
MISSING_IS_MINUS1 = [
    "prev_address_months_count", "current_address_months_count", "bank_months_count",
    "session_length_in_minutes", "device_distinct_emails_8w",
]
# Pada kolom ini, nilai negatif berarti data kosong.
MISSING_IF_NEGATIVE = ["intended_balcon_amount"]


def clean(X: pd.DataFrame) -> pd.DataFrame:
    """Pilih kolom fitur (label dan month dibuang) dan ubah kode kosong menjadi NaN."""
    X = X[FEATURES].copy()
    for c in MISSING_IS_MINUS1:
        X[c] = X[c].where(X[c] != -1, np.nan)
    for c in MISSING_IF_NEGATIVE:
        X[c] = X[c].where(X[c] >= 0, np.nan)
    return X


def make_preprocessor(kind: str = "tree") -> Pipeline:
    """kind='tree': NaN dibiarkan (LightGBM menanganinya). kind='linear': imputasi + skala."""
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "tree":
        num = "passthrough"
    elif kind == "linear":
        num = Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ])
    else:
        raise ValueError(kind)
    cols = ColumnTransformer([("cat", ohe, CATEGORICAL), ("num", num, NUMERIC)])
    return Pipeline([("clean", FunctionTransformer(clean, validate=False)), ("cols", cols)])


def tpr_at_fpr(y_true, score, fpr_limit: float = 0.05):
    """TPR tertinggi dengan FPR <= fpr_limit. Mengembalikan (tpr, ambang, fpr_nyata)."""
    fpr, tpr, thr = roc_curve(y_true, score)
    i = np.searchsorted(fpr, fpr_limit, side="right") - 1
    return float(tpr[i]), float(thr[i]), float(fpr[i])


def tpr_fpr_at_flag_rate(y_true, score, flag_rate: float):
    """Tandai `flag_rate` proporsi pengajuan dengan skor tertinggi, lalu hitung TPR dan FPR nyata."""
    y_true = np.asarray(y_true)
    cut = np.quantile(score, 1 - flag_rate)
    flag = score >= cut
    tpr = flag[y_true == 1].mean()
    fpr = flag[y_true == 0].mean()
    return float(tpr), float(fpr)
