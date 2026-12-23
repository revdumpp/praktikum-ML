import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


def _find_col(cols, keywords):
    for c in cols:
        n = _norm(c)
        if all(k in n for k in keywords):
            return c
    return None


def _parse_sleep_hours(val):
    if pd.isna(val):
        return np.nan
    s = str(val).lower()
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    if not nums:
        return np.nan
    if "less than 5" in s:
        return 4.5
    if "more than 8" in s:
        return 9.0
    return float(np.mean(nums))


class DepressionStudentFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        cols = list(X.columns)
        self.col_age_ = _find_col(cols, ["age"])
        self.col_acad_ = _find_col(cols, ["academic", "pressure"])
        self.col_sat_ = _find_col(cols, ["study", "satisfaction"])
        self.col_fin_ = _find_col(cols, ["financial", "stress"])
        self.col_sleep_ = _find_col(cols, ["sleep"])
        self.col_hours_ = _find_col(cols, ["study", "hours"])
        self.col_suic_ = _find_col(cols, ["suicidal"])
        self.col_fam_ = _find_col(cols, ["family", "history"])
        self.col_diet_ = _find_col(cols, ["dietary"])
        return self

    def transform(self, X):
        out = X.copy()

        for c in [self.col_acad_, self.col_sat_, self.col_fin_, self.col_hours_, self.col_age_]:
            if c and c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")

        if self.col_sleep_ and self.col_sleep_ in out.columns:
            out["fe_sleep_hours"] = out[self.col_sleep_].apply(_parse_sleep_hours)
            out["fe_short_sleep_flag"] = (out["fe_sleep_hours"] < 6.0).astype(float)

        stress_parts = []
        if self.col_acad_ and self.col_acad_ in out.columns:
            stress_parts.append(out[self.col_acad_])
        if self.col_fin_ and self.col_fin_ in out.columns:
            stress_parts.append(out[self.col_fin_])
        if stress_parts:
            out["fe_total_stress"] = np.sum(stress_parts, axis=0)

        if self.col_acad_ and self.col_sat_ and self.col_acad_ in out.columns and self.col_sat_ in out.columns:
            out["fe_pressure_to_sat_ratio"] = out[self.col_acad_] / (out[self.col_sat_].clip(lower=0) + 1.0)

        if self.col_hours_ and "fe_sleep_hours" in out.columns and self.col_hours_ in out.columns:
            out["fe_study_sleep_ratio"] = out[self.col_hours_] / (out["fe_sleep_hours"].clip(lower=1.0))

        for flag_name, src in [("fe_suicidal_flag", self.col_suic_), ("fe_family_hist_flag", self.col_fam_)]:
            if src and src in out.columns:
                out[flag_name] = out[src].astype(str).str.strip().str.lower().map({"yes": 1.0, "no": 0.0})

        return out


class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X_arr, 25, axis=0)
        q3 = np.nanpercentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        self.iqr_nonzero_ = iqr > 0
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float).copy()
        for j in range(X_arr.shape[1]):
            if self.iqr_nonzero_[j]:
                X_arr[:, j] = np.clip(X_arr[:, j], self.lower_[j], self.upper_[j])
        return X_arr
