import gc
import os
import re
import subprocess
import sys
import warnings
from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor


warnings.filterwarnings("ignore")


DATE_COL = "stat_datetime"
VALUE_TARGET = "conv_value_6h"
COST_TARGET = "cost"
RANDOM_STATE = 42
EPS = 1e-6
DEFAULT_TARGET_WINSOR_Q = 0.995
DEFAULT_TARGET_ROAS_RANGE_PCT = 0.16
DEFAULT_TARGET_ROAS_STEP_PCT = 0.02
DEFAULT_RELEASE_YEAR = 2026

# These are outcome / post-spend columns. They should not be used as features
# when the question is "what budget / target_roas should I set before running?".
OUTCOME_COLS = [
    "conv_value_6h",
    "conv_value_3h",
    "cost",
    "clicks",
    "conversions",
    "impressions",
    "cost_code",
    "label_cost",
    "label_cost_code",
]

RAW_DATE_COLS = ["stat_date", "stat_datetime", "release_date"]

SKEWED_OUTCOME_COLS = ["cost", "conv_value_6h", "conv_value_3h"]

SAFE_HISTORY_PREFIXES = ("prev_", "lag_", "rolling_", "hist_", "history_")
LEAKAGE_OUTCOME_PREFIXES = (
    "conv_value",
    "conversion_value",
    "conversions",
    "clicks",
    "impressions",
    "cost_",
    "roas_",
    "cpi",
    "ctr",
)
SAFE_NON_OUTCOME_COLS = {
    "budget",
    "target_roas",
    "log_budget",
    "log_target_roas",
    "budget_x_target_roas",
    "budget_to_prev_cost_mean",
}

FORCE_CAT_COLS = [
    "campaign_id",
    "campaign_name",
    "account_id",
    "language",
    "language_code",
    "prev_label_cost_1row",
]

LABEL_COST_CODE_MAP = {
    "Normal": 0,
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Very High": 4,
}

COST_SPIKE_THRESHOLDS = {
    "Very High": {
        "percent_change_cost_1h": 2.0,
        "percent_change_cost_2h": 2.45,
        "percent_change_cost_3h": 2.97,
        "percent_change_cost_4h": 3.56,
        "percent_change_cost_5h": 4.25,
    },
    "High": {
        "percent_change_cost_1h": 1.0,
        "percent_change_cost_2h": 1.3,
        "percent_change_cost_3h": 1.65,
        "percent_change_cost_4h": 2.04,
        "percent_change_cost_5h": 2.5,
    },
    "Medium": {
        "percent_change_cost_1h": 0.5,
        "percent_change_cost_2h": 0.73,
        "percent_change_cost_3h": 0.98,
        "percent_change_cost_4h": 1.28,
        "percent_change_cost_5h": 1.62,
    },
    "Low": {
        "percent_change_cost_1h": 0.25,
        "percent_change_cost_2h": 0.35,
        "percent_change_cost_3h": 0.5,
        "percent_change_cost_4h": 0.65,
        "percent_change_cost_5h": 0.75,
    },
}

LANG_PATTERNS = {
    "English": r"(?i)(?:^|[\s-])EN(?:[\s-]|$)|Global|- US",
    "Spanish": r"(?i)(?:^|[\s-])ES(?:[\s-]|$)",
    "French": r"(?i)(?:^|[\s-])FR(?:[\s-]|$)",
    "Hebrew": r"(?i)(?:^|[\s-])IW(?:[\s-]|$)",
    "Japanese": r"(?i)(?:^|[\s-])(?:JA|JP)(?:[\s-]|$)",
    "Korean": r"(?i)(?:^|[\s-])KO(?:[\s-]|$)|- KO.|KO_V",
    "Slovak": r"(?i)(?:^|[\s-])(?:SK|SL)(?:[\s-]|$)",
    "Russian": r"(?i)(?:^|[\s-])RU(?:[\s-]|$)",
    "Polish": r"(?i)(?:^|[\s-])PL(?:[\s-]|$)|Pa Lan|PLan",
    "Ukrainian": r"(?i)(?:^|[\s-])(?:UK|UA)(?:[\s-]|$)",
    "Czech": r"(?i)(?:^|[\s-])(?:CS|CZ)(?:[\s-]|$)",
    "Thai": r"(?i)(?:^|[\s-])TH(?:[\s-]|$)|Thai",
    "German": r"(?i)(?:^|[\s-])DE(?:[\s-]|$)|DE02",
    "Farsi": r"(?i)(?:^|[\s-])FA(?:[\s-]|$)",
    "Dutch": r"(?i)(?:^|[\s-])NL(?:[\s-]|$)",
    "Danish": r"(?i)(?:^|[\s-])DA(?:[\s-]|$)",
    "Taiwan": r"(?i)ZH-rTW|ZHTW|(?:^|[\s-])TW(?:[\s-]|$)",
    "Portuguese": r"(?i)(?:^|[\s-])PT(?:[\s-]|$)",
    "Italian": r"(?i)(?:^|[\s-])IT(?:[\s-]|$)",
    "Swedish": r"(?i)(?:^|[\s-])SV(?:[\s-]|$)",
    "Canada": r"(?i)(?:^|[\s-])CA(?:[\s-]|$)",
    "Arabic": r"(?i)(?:^|[\s-])AR(?:[\s-]|$)",
    "Greek": r"(?i)(?:^|[\s-])EL(?:[\s-]|$)",
    "Romanian": r"(?i)(?:^|[\s-])RO(?:[\s-]|$)",
    "Bengali": r"(?i)(?:^|[\s-])BN(?:[\s-]|$)",
    "Turkish": r"(?i)(?:^|[\s-])TR(?:[\s-]|$)",
    "Serbian": r"(?i)(?:^|[\s-])SR(?:[\s-]|$)",
    "Hungarian": r"(?i)(?:^|[\s-])HU(?:[\s-]|$)",
    "Croatian": r"(?i)(?:^|[\s-])HR(?:[\s-]|$)",
    "Indonesian": r"(?i)(?:^|[\s-])ID(?:[\s-]|$)|Indo",
    "Filipino": r"(?i)(?:^|[\s-])FIL(?:[\s-]|$)|Philipin",
    "Hindi": r"(?i)(?:^|[\s-])HI(?:[\s-]|$)|Hindi",
    "Malay": r"(?i)(?:^|[\s-])(?:MS|MY)(?:[\s-]|$)|Malay",
    "Urdu": r"(?i)(?:^|[\s-])UR(?:[\s-]|$)",
    "Finnish": r"(?i)(?:^|[\s-])FI(?:[\s-]|$)",
    "Bulgarian": r"(?i)(?:^|[\s-])BG(?:[\s-]|$)",
    "Norwegian": r"(?i)(?:^|[\s-])NO(?:[\s-]|$)",
    "Vietnamese": r"(?i)(?:^|[\s-])(?:VI|VN)(?:[\s-]|$)",
    "Latvian": r"(?i)(?:^|[\s-])LV(?:[\s-]|$)",
    "Chinese": r"(?i)(?:^|[\s-])ZH(?:[\s-]|$)",
}

LEVEL_ALIASES = {
    "low": "low",
    "thap": "low",
    "thấp": "low",
    "medium": "medium",
    "mid": "medium",
    "trung_binh": "medium",
    "trung bình": "medium",
    "cao": "high",
    "high": "high",
    "very_high": "very_high",
    "rat_cao": "very_high",
    "rất cao": "very_high",
}


PARAMS = {
    "xgboost": {
        "low": dict(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.08,
            min_child_weight=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            reg_alpha=0.0,
            early_stopping_rounds=60,
        ),
        "medium": dict(
            n_estimators=800,
            max_depth=5,
            learning_rate=0.05,
            min_child_weight=10,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=3.0,
            reg_alpha=0.1,
            early_stopping_rounds=80,
        ),
        "high": dict(
            n_estimators=1500,
            max_depth=6,
            learning_rate=0.035,
            min_child_weight=5,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=2.0,
            reg_alpha=0.1,
            early_stopping_rounds=100,
        ),
        "very_high": dict(
            n_estimators=2500,
            max_depth=8,
            learning_rate=0.02,
            min_child_weight=3,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.5,
            reg_alpha=0.05,
            early_stopping_rounds=150,
        ),
    },
    "lightgbm": {
        "low": dict(
            n_estimators=300,
            num_leaves=31,
            learning_rate=0.08,
            min_child_samples=100,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=5.0,
        ),
        "medium": dict(
            n_estimators=800,
            num_leaves=63,
            learning_rate=0.05,
            min_child_samples=70,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=3.0,
        ),
        "high": dict(
            n_estimators=1500,
            num_leaves=127,
            learning_rate=0.035,
            min_child_samples=40,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.9,
            reg_lambda=2.0,
        ),
        "very_high": dict(
            n_estimators=2500,
            num_leaves=255,
            learning_rate=0.02,
            min_child_samples=25,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.9,
            reg_lambda=1.5,
        ),
    },
    "catboost": {
        "low": dict(iterations=300, depth=4, learning_rate=0.08, l2_leaf_reg=8.0),
        "medium": dict(iterations=800, depth=6, learning_rate=0.05, l2_leaf_reg=6.0),
        "high": dict(iterations=1500, depth=8, learning_rate=0.035, l2_leaf_reg=4.0),
        "very_high": dict(iterations=2500, depth=10, learning_rate=0.02, l2_leaf_reg=3.0),
    },
}


LEVEL_PROFILES = {
    "low": {
        "default_sample_n": 150_000,
        "relative_cost": 1.0,
        "target_use": "fast baseline / weak hardware",
        "min_peak_ram_gb": 2.0,
        "memory_multiplier": 5.0,
    },
    "medium": {
        "default_sample_n": 300_000,
        "relative_cost": 2.5,
        "target_use": "recommended starting point",
        "min_peak_ram_gb": 4.0,
        "memory_multiplier": 8.0,
    },
    "high": {
        "default_sample_n": 800_000,
        "relative_cost": 6.0,
        "target_use": "strong hardware / accuracy check",
        "min_peak_ram_gb": 8.0,
        "memory_multiplier": 12.0,
    },
    "very_high": {
        "default_sample_n": None,
        "relative_cost": 12.0,
        "target_use": "offline run / high RAM machine",
        "min_peak_ram_gb": 14.0,
        "memory_multiplier": 18.0,
    },
}

RUNTIME_SAMPLE_CAPS = {
    "local": {
        "low": 150_000,
        "medium": 300_000,
        "high": 800_000,
        "very_high": None,
    },
    "colab_free": {
        "low": 80_000,
        "medium": 150_000,
        "high": 250_000,
        "very_high": 400_000,
    },
}


def normalize_level(level):
    key = str(level).strip().lower()
    if key not in LEVEL_ALIASES:
        raise ValueError("level must be one of: low, medium, high, very_high")
    return LEVEL_ALIASES[key]


def normalize_runtime_profile(runtime_profile):
    key = str(runtime_profile).strip().lower()
    if key not in RUNTIME_SAMPLE_CAPS:
        raise ValueError("runtime_profile must be one of: local, colab_free")
    return key


def _numeric_nonnegative(series):
    return pd.to_numeric(series, errors="coerce").clip(lower=0)


def skewness_report(df, cols=None, cap_q=DEFAULT_TARGET_WINSOR_Q):
    cols = SKEWED_OUTCOME_COLS if cols is None else list(cols)
    rows = []
    for col in cols:
        if col not in df.columns:
            continue

        s = _numeric_nonnegative(df[col]).replace([np.inf, -np.inf], np.nan)
        valid = s.dropna()
        if valid.empty:
            rows.append(
                {
                    "column": col,
                    "count": 0,
                    "missing_pct": float(s.isna().mean()),
                    "zero_pct": np.nan,
                    "mean": np.nan,
                    "median": np.nan,
                    "p90": np.nan,
                    "p95": np.nan,
                    "p99": np.nan,
                    "cap_q": cap_q,
                    "cap_value": np.nan,
                    "max": np.nan,
                    "skew_raw": np.nan,
                    "skew_log1p": np.nan,
                    "skew_log1p_capped": np.nan,
                }
            )
            continue

        cap_value = valid.quantile(cap_q) if cap_q is not None else np.nan
        capped = valid.clip(upper=cap_value) if pd.notna(cap_value) else valid
        rows.append(
            {
                "column": col,
                "count": int(valid.size),
                "missing_pct": float(s.isna().mean()),
                "zero_pct": float((valid == 0).mean()),
                "mean": float(valid.mean()),
                "median": float(valid.median()),
                "p90": float(valid.quantile(0.90)),
                "p95": float(valid.quantile(0.95)),
                "p99": float(valid.quantile(0.99)),
                "cap_q": cap_q,
                "cap_value": float(cap_value) if pd.notna(cap_value) else np.nan,
                "max": float(valid.max()),
                "skew_raw": float(valid.skew()),
                "skew_log1p": float(np.log1p(valid).skew()),
                "skew_log1p_capped": float(np.log1p(capped).skew()),
            }
        )
    return pd.DataFrame(rows)


def winsorize_right_tail(df, cols=None, q=DEFAULT_TARGET_WINSOR_Q, suffix="_winsor"):
    cols = SKEWED_OUTCOME_COLS if cols is None else list(cols)
    out = df.copy()
    caps = {}
    for col in cols:
        if col not in out.columns:
            continue
        s = _numeric_nonnegative(out[col])
        cap_value = s.quantile(q)
        caps[col] = cap_value
        out[f"{col}{suffix}"] = s.clip(upper=cap_value)
        out[f"log1p_{col}{suffix}"] = np.log1p(out[f"{col}{suffix}"])
    return out, caps


def _target_cap_from_train(y_train_raw, target_winsor_q):
    if target_winsor_q is None:
        return None
    if not 0 < float(target_winsor_q) <= 1:
        raise ValueError("target_winsor_q must be in (0, 1].")

    y = pd.to_numeric(pd.Series(y_train_raw), errors="coerce").clip(lower=0)
    y = y.replace([np.inf, -np.inf], np.nan).dropna()
    if y.empty:
        return None
    return float(y.quantile(float(target_winsor_q)))


def _apply_target_cap(y, target_cap):
    y = pd.to_numeric(pd.Series(y), errors="coerce").clip(lower=0).fillna(0)
    if target_cap is not None and np.isfinite(target_cap):
        y = y.clip(upper=target_cap)
    return y.to_numpy(dtype="float64")


def dataframe_memory_gb(df):
    return float(df.memory_usage(index=True, deep=True).sum() / (1024**3))


def detect_hardware():
    total_ram_gb = np.nan
    available_ram_gb = np.nan

    try:
        import psutil

        mem = psutil.virtual_memory()
        total_ram_gb = float(mem.total / (1024**3))
        available_ram_gb = float(mem.available / (1024**3))
    except Exception:
        if sys.platform == "darwin":
            try:
                out = subprocess.check_output(
                    ["sysctl", "-n", "hw.memsize"], text=True
                ).strip()
                total_ram_gb = float(out) / (1024**3)
            except Exception:
                total_ram_gb = np.nan

    return {
        "platform": sys.platform,
        "cpu_count": os.cpu_count(),
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": available_ram_gb,
    }


def model_complexity_table():
    rows = []
    for level, profile in LEVEL_PROFILES.items():
        rows.append(
            {
                "level": level,
                "target_use": profile["target_use"],
                "local_sample_n": RUNTIME_SAMPLE_CAPS["local"][level],
                "colab_free_sample_n": RUNTIME_SAMPLE_CAPS["colab_free"][level],
                "relative_cost": profile["relative_cost"],
                "xgb_trees": PARAMS["xgboost"][level]["n_estimators"],
                "xgb_depth": PARAMS["xgboost"][level]["max_depth"],
                "lgb_trees": PARAMS["lightgbm"][level]["n_estimators"],
                "lgb_num_leaves": PARAMS["lightgbm"][level]["num_leaves"],
                "cat_iterations": PARAMS["catboost"][level]["iterations"],
                "cat_depth": PARAMS["catboost"][level]["depth"],
            }
        )
    return pd.DataFrame(rows)


def hardware_fit_table(
    df,
    available_ram_gb=None,
    total_ram_gb=None,
    runtime_profile="local",
):
    runtime_profile = normalize_runtime_profile(runtime_profile)
    hw = detect_hardware()
    if available_ram_gb is None:
        available_ram_gb = hw["available_ram_gb"]
    if total_ram_gb is None:
        total_ram_gb = hw["total_ram_gb"]

    rows = len(df)
    cols = len(df.columns)
    df_mem_gb = dataframe_memory_gb(df)
    per_row_gb = df_mem_gb / max(rows, 1)

    usable_ram_gb = np.nan
    if pd.notna(available_ram_gb):
        usable_ram_gb = float(available_ram_gb) * 0.75
    elif pd.notna(total_ram_gb):
        usable_ram_gb = float(total_ram_gb) * 0.45
    if runtime_profile == "colab_free" and pd.notna(usable_ram_gb):
        usable_ram_gb = min(usable_ram_gb, 8.0)

    output = []
    for level, profile in LEVEL_PROFILES.items():
        sample_n = RUNTIME_SAMPLE_CAPS[runtime_profile][level]
        effective_rows = rows if sample_n is None else min(rows, int(sample_n))
        sample_data_gb = per_row_gb * effective_rows
        estimated_peak_ram_gb = max(
            profile["min_peak_ram_gb"],
            sample_data_gb * profile["memory_multiplier"] + 1.5,
        )

        if pd.isna(usable_ram_gb):
            fit = "unknown"
        elif estimated_peak_ram_gb <= usable_ram_gb * 0.65:
            fit = "ok"
        elif estimated_peak_ram_gb <= usable_ram_gb:
            fit = "watch"
        else:
            fit = "risky"

        output.append(
            {
                "level": level,
                "fit": fit,
                "target_use": profile["target_use"],
                "sample_n": sample_n,
                "runtime_profile": runtime_profile,
                "effective_rows": effective_rows,
                "row_pct": effective_rows / max(rows, 1),
                "relative_cost": profile["relative_cost"],
                "estimated_peak_ram_gb": round(float(estimated_peak_ram_gb), 2),
                "usable_ram_gb": round(float(usable_ram_gb), 2)
                if pd.notna(usable_ram_gb)
                else np.nan,
                "df_rows": rows,
                "df_cols": cols,
                "df_memory_gb": round(float(df_mem_gb), 2),
                "cpu_count": hw["cpu_count"],
                "total_ram_gb": round(float(total_ram_gb), 2)
                if pd.notna(total_ram_gb)
                else np.nan,
                "available_ram_gb": round(float(available_ram_gb), 2)
                if pd.notna(available_ram_gb)
                else np.nan,
            }
        )

    return pd.DataFrame(output)


def recommend_hardware_plan(df, prefer="moderate", runtime_profile="local"):
    prefer = str(prefer).strip().lower()
    if prefer == "colab_free":
        runtime_profile = "colab_free"
        prefer = "moderate"

    runtime_profile = normalize_runtime_profile(runtime_profile)
    fit = hardware_fit_table(df, runtime_profile=runtime_profile)

    if prefer == "fast":
        priority = ["low", "medium", "high", "very_high"]
    elif prefer == "accuracy":
        priority = ["high", "medium", "very_high", "low"]
    else:
        priority = ["medium", "low", "high", "very_high"]

    ok_levels = set(fit.loc[fit["fit"].isin(["ok", "watch", "unknown"]), "level"])
    recommended_level = None
    for level in priority:
        if level in ok_levels:
            recommended_level = level
            break
    if recommended_level is None:
        recommended_level = "low"

    row = fit.loc[fit["level"] == recommended_level].iloc[0]
    plan = {
        "recommended_level": recommended_level,
        "recommended_sample_n": None
        if pd.isna(row["sample_n"])
        else int(row["sample_n"]),
        "fit": row["fit"],
        "estimated_peak_ram_gb": row["estimated_peak_ram_gb"],
        "usable_ram_gb": row["usable_ram_gb"],
        "reason": (
            "Use this as the first run. Increase one level only if validation improves "
            "and memory/time are still acceptable."
        ),
    }
    return fit, pd.DataFrame([plan])


def infer_language_from_campaign_name(df):
    if "campaign_name" not in df.columns:
        return pd.Series("Unknown", index=df.index, dtype="string")

    s = df["campaign_name"].fillna("").astype("string")
    conditions = [
        s.str.contains(pattern, regex=True, na=False)
        for pattern in LANG_PATTERNS.values()
    ]
    choices = list(LANG_PATTERNS.keys())
    return pd.Series(np.select(conditions, choices, default="Unknown"), index=df.index)


def language_distribution_report(df):
    lang = infer_language_from_campaign_name(df)
    out = lang.value_counts(dropna=False).rename_axis("language").reset_index(name="rows")
    out["row_pct"] = out["rows"] / max(len(df), 1)
    return out


def extract_release_date(name, release_year=DEFAULT_RELEASE_YEAR):
    pattern = r"(\d{1,2})[./](\d{1,2})|(\d{2})(\d{2})"
    matches = re.findall(pattern, str(name))
    if not matches:
        return None

    last_match = matches[-1]
    if last_match[0] and last_match[1]:
        day, month = last_match[0], last_match[1]
    else:
        day, month = last_match[2], last_match[3]

    try:
        return datetime(int(release_year), int(month), int(day))
    except Exception:
        return None


def infer_release_date_from_campaign_name(df, release_year=DEFAULT_RELEASE_YEAR):
    if "campaign_name" not in df.columns:
        return pd.Series(pd.NaT, index=df.index)
    return pd.to_datetime(
        df["campaign_name"].apply(lambda x: extract_release_date(x, release_year=release_year)),
        errors="coerce",
    )


def release_date_distribution_report(df):
    feat = build_features(df)
    cols = [
        c
        for c in ["campaign_name", "stat_date", DATE_COL, "release_date", "days_since_release"]
        if c in feat.columns
    ]
    valid = feat[cols].copy()
    return valid.dropna(subset=["days_since_release"]).head(100)


def _ordered_shift(df, value_col, periods, dt):
    if value_col not in df.columns:
        return pd.Series(np.nan, index=df.index)

    work = pd.DataFrame(
        {
            "__value": pd.to_numeric(df[value_col], errors="coerce"),
            "__dt": dt,
        },
        index=df.index,
    )
    if "campaign_id" in df.columns:
        work["__campaign_id"] = df["campaign_id"].astype("string").fillna("__MISSING__")
        sorted_idx = work.sort_values(["__campaign_id", "__dt"]).index
        shifted = work.loc[sorted_idx].groupby("__campaign_id")["__value"].shift(periods)
    else:
        sorted_idx = work.sort_values("__dt").index
        shifted = work.loc[sorted_idx, "__value"].shift(periods)

    out = pd.Series(np.nan, index=df.index, dtype="float64")
    out.loc[shifted.index] = shifted
    return out


def _ordered_shift_series(df, series, periods, dt):
    work = pd.DataFrame(
        {
            "__value": series,
            "__dt": dt,
        },
        index=df.index,
    )
    if "campaign_id" in df.columns:
        work["__campaign_id"] = df["campaign_id"].astype("string").fillna("__MISSING__")
        sorted_idx = work.sort_values(["__campaign_id", "__dt"]).index
        shifted = work.loc[sorted_idx].groupby("__campaign_id")["__value"].shift(periods)
    else:
        sorted_idx = work.sort_values("__dt").index
        shifted = work.loc[sorted_idx, "__value"].shift(periods)

    out = pd.Series(np.nan, index=df.index, dtype="object")
    out.loc[shifted.index] = shifted
    return out


def categorize_cost_spike(df, cost_threshold=10):
    cost = pd.to_numeric(df.get("cost", pd.Series(np.nan, index=df.index)), errors="coerce")
    base_mask = cost > cost_threshold

    conditions = []
    choices = []
    for label in ["Very High", "High", "Medium", "Low"]:
        threshold_map = COST_SPIKE_THRESHOLDS[label]
        label_mask = pd.Series(False, index=df.index)
        for col, threshold in threshold_map.items():
            values = pd.to_numeric(df.get(col, pd.Series(np.nan, index=df.index)), errors="coerce")
            label_mask = label_mask | (values >= threshold)
        conditions.append(base_mask & label_mask)
        choices.append(label)

    return pd.Series(np.select(conditions, choices, default="Normal"), index=df.index)


def cost_spike_distribution_report(df):
    feat = build_features(df)
    out = (
        feat["label_cost"]
        .value_counts(dropna=False)
        .rename_axis("label_cost")
        .reset_index(name="rows")
    )
    out["row_pct"] = out["rows"] / max(len(feat), 1)
    out["label_cost_code"] = out["label_cost"].map(LABEL_COST_CODE_MAP)
    return out.sort_values("label_cost_code").reset_index(drop=True)


def build_features(df):
    df = df.copy()
    df["language"] = infer_language_from_campaign_name(df)

    if DATE_COL in df.columns:
        dt = pd.to_datetime(df[DATE_COL], errors="coerce")
    elif "stat_date" in df.columns:
        dt = pd.to_datetime(df["stat_date"], errors="coerce")
    else:
        dt = pd.Series(pd.NaT, index=df.index)

    if "stat_date" in df.columns:
        stat_date_dt = pd.to_datetime(df["stat_date"], errors="coerce")
        dt = dt.fillna(stat_date_dt)

    df[DATE_COL] = dt

    if "stat_hour" in df.columns:
        hour = pd.to_numeric(df["stat_hour"], errors="coerce")
    else:
        hour = dt.dt.hour
        df["stat_hour"] = hour

    df["release_date"] = infer_release_date_from_campaign_name(df)
    stat_day = (
        pd.to_datetime(df["stat_date"], errors="coerce")
        if "stat_date" in df.columns
        else dt
    )
    df["days_since_release"] = (
        stat_day.dt.normalize() - pd.to_datetime(df["release_date"], errors="coerce").dt.normalize()
    ).dt.days
    df.loc[df["days_since_release"] < 0, "days_since_release"] = np.nan

    cost_for_kpi = (
        pd.to_numeric(df["cost"], errors="coerce")
        if "cost" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    impressions_for_kpi = (
        pd.to_numeric(df["impressions"], errors="coerce")
        if "impressions" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    clicks_for_kpi = (
        pd.to_numeric(df["clicks"], errors="coerce")
        if "clicks" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    df["CPI"] = np.where(
        impressions_for_kpi > 0,
        cost_for_kpi / (impressions_for_kpi / 1000.0),
        np.nan,
    )
    df["CTR"] = np.where(
        impressions_for_kpi > 0,
        clicks_for_kpi / impressions_for_kpi,
        np.nan,
    )
    df["prev_CPI_1row"] = np.nan
    df["prev_CTR_1row"] = np.nan
    if len(df) > 1:
        if "campaign_id" in df.columns:
            order_df = pd.DataFrame(
                {
                    "__campaign_id": df["campaign_id"].astype("string").fillna("__MISSING__"),
                    "__dt": dt,
                },
                index=df.index,
            )
            sorted_idx = order_df.sort_values(["__campaign_id", "__dt"]).index
            shifted = df.loc[sorted_idx].groupby(order_df.loc[sorted_idx, "__campaign_id"])[
                ["CPI", "CTR"]
            ].shift(1)
        else:
            sorted_idx = pd.Series(dt, index=df.index).sort_values().index
            shifted = df.loc[sorted_idx, ["CPI", "CTR"]].shift(1)
        df.loc[shifted.index, "prev_CPI_1row"] = shifted["CPI"]
        df.loc[shifted.index, "prev_CTR_1row"] = shifted["CTR"]

    if "cost" in df.columns:
        for h in range(1, 6):
            prev_col = f"prev_cost_{h}h"
            pct_col = f"percent_change_cost_{h}h"
            df[prev_col] = _ordered_shift(df, "cost", h, dt)
            prev_values = pd.to_numeric(df[prev_col], errors="coerce").replace(0, np.nan)
            df[pct_col] = (cost_for_kpi - prev_values) / prev_values

    df["label_cost"] = categorize_cost_spike(df)
    df["label_cost_code"] = df["label_cost"].map(LABEL_COST_CODE_MAP).astype("float32")
    df["prev_label_cost_1row"] = _ordered_shift_series(df, df["label_cost"], 1, dt).fillna(
        "Unknown"
    )
    df["prev_label_cost_code_1row"] = pd.to_numeric(
        _ordered_shift_series(df, df["label_cost_code"], 1, dt), errors="coerce"
    ).astype("float32")

    df["dow"] = dt.dt.dayofweek
    df["day"] = dt.dt.day
    df["month"] = dt.dt.month
    df["weekofyear"] = dt.dt.isocalendar().week.astype("float32")
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype("float32")
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    lag_cols = [c for c in [f"prev_cost_{i}h" for i in range(1, 6)] if c in df.columns]
    for c in lag_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if lag_cols:
        df["prev_cost_mean_5h"] = df[lag_cols].mean(axis=1)
        df["prev_cost_std_5h"] = df[lag_cols].std(axis=1)
        df["prev_cost_min_5h"] = df[lag_cols].min(axis=1)
        df["prev_cost_max_5h"] = df[lag_cols].max(axis=1)
    if {"prev_cost_1h", "prev_cost_5h"}.issubset(df.columns):
        df["prev_cost_trend_1_5h"] = df["prev_cost_1h"] - df["prev_cost_5h"]

    pct_cols = [
        c for c in [f"percent_change_cost_{i}h" for i in range(1, 6)] if c in df.columns
    ]
    for c in pct_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if pct_cols:
        df["pct_cost_mean_5h"] = df[pct_cols].mean(axis=1)
        df["pct_cost_abs_max_5h"] = df[pct_cols].abs().max(axis=1)

    if "budget" in df.columns:
        budget = pd.to_numeric(df["budget"], errors="coerce")
    else:
        budget = pd.Series(np.nan, index=df.index)
        df["budget"] = budget

    if "target_roas" in df.columns:
        target_roas = pd.to_numeric(df["target_roas"], errors="coerce")
    else:
        target_roas = pd.Series(np.nan, index=df.index)
        df["target_roas"] = target_roas

    df["log_budget"] = np.log1p(budget.clip(lower=0))
    df["log_target_roas"] = np.log1p(target_roas.clip(lower=0))
    df["budget_x_target_roas"] = budget * target_roas
    if "prev_cost_mean_5h" in df.columns:
        df["budget_to_prev_cost_mean"] = budget / (df["prev_cost_mean_5h"] + EPS)

    return df


def is_leakage_outcome_col(col):
    name = str(col).strip().lower()
    if name in SAFE_NON_OUTCOME_COLS:
        return False
    if name.startswith(SAFE_HISTORY_PREFIXES):
        return False
    if name in {c.lower() for c in OUTCOME_COLS}:
        return True
    if name in {"roas", "value", "revenue", "purchase_value"}:
        return True
    return name.startswith(LEAKAGE_OUTCOME_PREFIXES)


def excluded_feature_report(df):
    rows = []
    raw_date_set = {c.lower() for c in RAW_DATE_COLS}
    explicit_outcome_set = {c.lower() for c in OUTCOME_COLS}

    for col in df.columns:
        name = str(col).strip().lower()
        if name in raw_date_set:
            reason = "raw_date_column"
        elif name in explicit_outcome_set:
            reason = "explicit_outcome_or_target"
        elif is_leakage_outcome_col(col):
            reason = "outcome_like_leakage"
        else:
            continue

        rows.append(
            {
                "feature": col,
                "excluded": True,
                "reason": reason,
                "note": (
                    "Excluded because this value is not safely known before the forecast date."
                    if reason != "raw_date_column"
                    else "Raw date columns are transformed into calendar features instead."
                ),
            }
        )
    return pd.DataFrame(rows)


def infer_feature_columns(df_feat):
    drop_cols = set([c for c in OUTCOME_COLS + RAW_DATE_COLS if c in df_feat.columns])
    feature_cols = []
    for c in df_feat.columns:
        if c in drop_cols:
            continue
        if is_leakage_outcome_col(c):
            continue
        if pd.api.types.is_datetime64_any_dtype(df_feat[c]):
            continue
        feature_cols.append(c)

    cat_cols = []
    for c in feature_cols:
        dtype_str = str(df_feat[c].dtype)
        if (
            c in FORCE_CAT_COLS
            or dtype_str == "object"
            or dtype_str == "category"
            or dtype_str.startswith("string")
        ):
            cat_cols.append(c)

    num_cols = [c for c in feature_cols if c not in cat_cols]
    return feature_cols, cat_cols, num_cols


def sanitize_X(X, cat_cols, num_cols):
    X = X.copy()
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")
    for c in cat_cols:
        X[c] = X[c].astype("string").fillna("__MISSING__")
    return X


def time_split(df, valid_frac=0.2):
    if DATE_COL in df.columns and df[DATE_COL].notna().any():
        df = df.sort_values(DATE_COL)
    else:
        df = df.sample(frac=1.0, random_state=RANDOM_STATE)
    split_at = int(len(df) * (1.0 - valid_frac))
    return df.iloc[:split_at].copy(), df.iloc[split_at:].copy()


def make_preprocessor(cat_cols, num_cols):
    transformers = []
    if num_cols:
        transformers.append(("num", "passthrough", num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                    dtype=np.float32,
                ),
                cat_cols,
            )
        )
    if not transformers:
        raise ValueError("No feature columns were selected.")
    return ColumnTransformer(transformers=transformers, sparse_threshold=0.0)


def regression_metrics(y_true_log, y_pred_log):
    y_true = np.expm1(y_true_log)
    y_pred = np.maximum(np.expm1(y_pred_log), 0.0)
    denom = np.maximum(np.abs(y_true).sum(), EPS)
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "wape": float(np.abs(y_true - y_pred).sum() / denom),
        "bias_pct": float((y_pred.sum() - y_true.sum()) / denom),
        "actual_mean": float(np.mean(y_true)),
        "pred_mean": float(np.mean(y_pred)),
    }


def prefix_metrics(metrics, prefix):
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def fit_diagnostic(train_metrics, valid_metrics):
    train_rmse = float(train_metrics.get("rmse", np.nan))
    valid_rmse = float(valid_metrics.get("rmse", np.nan))
    train_wape = float(train_metrics.get("wape", np.nan))
    valid_wape = float(valid_metrics.get("wape", np.nan))

    rmse_gap_pct = (
        valid_rmse / max(train_rmse, EPS) - 1.0 if np.isfinite(train_rmse) else np.nan
    )
    wape_gap_pct = (
        valid_wape / max(train_wape, EPS) - 1.0 if np.isfinite(train_wape) else np.nan
    )

    if np.isfinite(rmse_gap_pct) and rmse_gap_pct > 0.35 and valid_wape > train_wape * 1.25:
        status = "overfit_risk"
        note = "Validation error is materially worse than train error."
    elif np.isfinite(train_wape) and np.isfinite(valid_wape) and train_wape > 0.60 and valid_wape > 0.60:
        status = "underfit_risk"
        note = "Both train and validation errors are high."
    else:
        status = "acceptable"
        note = "Train/validation gap is within the configured heuristic."

    return {
        "rmse_gap_pct": float(rmse_gap_pct) if np.isfinite(rmse_gap_pct) else np.nan,
        "wape_gap_pct": float(wape_gap_pct) if np.isfinite(wape_gap_pct) else np.nan,
        "fit_status": status,
        "fit_note": note,
    }


def _artifact_feature_names(artifact):
    if artifact["kind"] == "encoded":
        return list(artifact["num_cols"]) + list(artifact["cat_cols"])
    return list(artifact["feature_cols"])


def feature_importance_from_artifact(model_name, artifact):
    model = artifact["model"]
    names = _artifact_feature_names(artifact)

    if model_name == "catboost":
        try:
            importances = model.get_feature_importance()
        except Exception:
            importances = None
    else:
        importances = getattr(model, "feature_importances_", None)

    if importances is None:
        return pd.DataFrame()

    importances = np.asarray(importances, dtype="float64")
    if len(importances) != len(names):
        n = min(len(importances), len(names))
        importances = importances[:n]
        names = names[:n]

    total = np.abs(importances).sum()
    out = pd.DataFrame(
        {
            "target": artifact["target"],
            "model": model_name,
            "feature": names,
            "importance": importances,
            "importance_pct": np.abs(importances) / max(total, EPS),
        }
    )
    cat_set = set(artifact["cat_cols"])
    out["feature_type"] = np.where(out["feature"].isin(cat_set), "categorical", "numeric")
    out = out.sort_values("importance_pct", ascending=False).reset_index(drop=True)
    out["rank"] = out.index + 1
    return out


def make_model(model_name, level):
    level = normalize_level(level)
    params = PARAMS[model_name][level].copy()

    if model_name == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            eval_metric="rmse",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )
    if model_name == "lightgbm":
        return LGBMRegressor(
            objective="regression",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
            **params,
        )
    if model_name == "catboost":
        return CatBoostRegressor(
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            **params,
        )
    raise ValueError("Unknown model_name.")


def _fit_encoded_model(model_name, model, X_train, y_train, X_valid, y_valid):
    if model_name == "xgboost":
        try:
            model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
        except TypeError:
            try:
                model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
            except TypeError:
                model.fit(X_train, y_train)
        return model

    callbacks = [lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)]
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], callbacks=callbacks)
    return model


def train_models(
    df_stat,
    target_col=VALUE_TARGET,
    level="medium",
    model_names=("xgboost", "lightgbm", "catboost"),
    valid_frac=0.2,
    sample_n=None,
    target_winsor_q=DEFAULT_TARGET_WINSOR_Q,
    target_winsor_cols=SKEWED_OUTCOME_COLS,
):
    df_feat = build_features(df_stat)
    df_feat[target_col] = pd.to_numeric(df_feat[target_col], errors="coerce")
    df_feat = df_feat[df_feat[target_col].notna()].copy()
    df_feat[target_col] = df_feat[target_col].clip(lower=0)

    if sample_n is not None and len(df_feat) > sample_n:
        if DATE_COL in df_feat.columns and df_feat[DATE_COL].notna().any():
            df_feat = df_feat.sort_values(DATE_COL).tail(sample_n)
        else:
            df_feat = df_feat.sample(sample_n, random_state=RANDOM_STATE)

    feature_cols, cat_cols, num_cols = infer_feature_columns(df_feat)
    train_df, valid_df = time_split(df_feat, valid_frac=valid_frac)

    X_train = sanitize_X(train_df[feature_cols], cat_cols, num_cols)
    X_valid = sanitize_X(valid_df[feature_cols], cat_cols, num_cols)

    y_train_raw = train_df[target_col].to_numpy(dtype="float64")
    y_valid_raw = valid_df[target_col].to_numpy(dtype="float64")
    should_winsor = target_col in set(target_winsor_cols or [])
    target_cap = (
        _target_cap_from_train(y_train_raw, target_winsor_q) if should_winsor else None
    )
    y_train_model = np.log1p(_apply_target_cap(y_train_raw, target_cap))
    y_valid_model = np.log1p(_apply_target_cap(y_valid_raw, target_cap))
    y_train_eval = np.log1p(_apply_target_cap(y_train_raw, None))
    y_valid_eval = np.log1p(_apply_target_cap(y_valid_raw, None))

    results = []
    artifacts = {}
    importance_frames = []

    encoded_names = [m for m in model_names if m in {"xgboost", "lightgbm"}]
    if encoded_names:
        preprocessor = make_preprocessor(cat_cols, num_cols)
        X_train_enc = preprocessor.fit_transform(X_train).astype("float32")
        X_valid_enc = preprocessor.transform(X_valid).astype("float32")

        for model_name in encoded_names:
            model = make_model(model_name, level)
            model = _fit_encoded_model(
                model_name,
                model,
                X_train_enc,
                y_train_model,
                X_valid_enc,
                y_valid_model,
            )
            pred_train_log = model.predict(X_train_enc)
            pred_log = model.predict(X_valid_enc)
            train_metrics = regression_metrics(y_train_eval, pred_train_log)
            valid_metrics = regression_metrics(y_valid_eval, pred_log)
            row = {
                "target": target_col,
                "model": model_name,
                "level": normalize_level(level),
                "target_transform": "log1p+winsor"
                if target_cap is not None
                else "log1p",
                "target_winsor_q": target_winsor_q if target_cap is not None else None,
                "target_cap": target_cap,
                **valid_metrics,
                **prefix_metrics(train_metrics, "train"),
                **prefix_metrics(valid_metrics, "valid"),
                **fit_diagnostic(train_metrics, valid_metrics),
            }
            results.append(row)
            artifacts[model_name] = {
                "target": target_col,
                "kind": "encoded",
                "model": model,
                "preprocessor": preprocessor,
                "feature_cols": feature_cols,
                "cat_cols": cat_cols,
                "num_cols": num_cols,
                "target_transform": "log1p+winsor"
                if target_cap is not None
                else "log1p",
                "target_winsor_q": target_winsor_q if target_cap is not None else None,
                "target_cap": target_cap,
            }
            importance_frames.append(
                feature_importance_from_artifact(model_name, artifacts[model_name])
            )

    if "catboost" in model_names:
        model = make_model("catboost", level)
        model.fit(
            X_train,
            y_train_model,
            cat_features=cat_cols,
            eval_set=(X_valid, y_valid_model),
            use_best_model=True,
            early_stopping_rounds=80,
            verbose=False,
        )
        pred_train_log = model.predict(X_train)
        pred_log = model.predict(X_valid)
        train_metrics = regression_metrics(y_train_eval, pred_train_log)
        valid_metrics = regression_metrics(y_valid_eval, pred_log)
        row = {
            "target": target_col,
            "model": "catboost",
            "level": normalize_level(level),
            "target_transform": "log1p+winsor"
            if target_cap is not None
            else "log1p",
            "target_winsor_q": target_winsor_q if target_cap is not None else None,
            "target_cap": target_cap,
            **valid_metrics,
            **prefix_metrics(train_metrics, "train"),
            **prefix_metrics(valid_metrics, "valid"),
            **fit_diagnostic(train_metrics, valid_metrics),
        }
        results.append(row)
        artifacts["catboost"] = {
            "target": target_col,
            "kind": "catboost",
            "model": model,
            "preprocessor": None,
            "feature_cols": feature_cols,
            "cat_cols": cat_cols,
            "num_cols": num_cols,
            "target_transform": "log1p+winsor"
            if target_cap is not None
            else "log1p",
            "target_winsor_q": target_winsor_q if target_cap is not None else None,
            "target_cap": target_cap,
        }
        importance_frames.append(feature_importance_from_artifact("catboost", artifacts["catboost"]))

    leaderboard = pd.DataFrame(results).sort_values(["wape", "rmse"]).reset_index(drop=True)
    feature_importance = (
        pd.concat([x for x in importance_frames if not x.empty], ignore_index=True)
        if importance_frames
        else pd.DataFrame()
    )
    train_info = {
        "target": target_col,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "train_rows": len(train_df),
        "valid_rows": len(valid_df),
        "target_transform": "log1p+winsor" if target_cap is not None else "log1p",
        "target_winsor_q": target_winsor_q if target_cap is not None else None,
        "target_cap": target_cap,
        "feature_importance": feature_importance,
    }
    return leaderboard, artifacts, train_info


def run_training(
    df_stat,
    level="medium",
    sample_n=None,
    train_cost_model=True,
    model_names=("xgboost", "lightgbm", "catboost"),
    keep_all_value_artifacts=True,
    target_winsor_q=DEFAULT_TARGET_WINSOR_Q,
):
    value_board, value_artifacts, value_info = train_models(
        df_stat,
        target_col=VALUE_TARGET,
        level=level,
        model_names=model_names,
        sample_n=sample_n,
        target_winsor_q=target_winsor_q,
    )
    best_value_model = value_board.iloc[0]["model"]
    if not keep_all_value_artifacts:
        value_artifacts = {best_value_model: value_artifacts[best_value_model]}
        gc.collect()

    cost_board = None
    cost_artifacts = {}
    cost_info = None
    if train_cost_model and COST_TARGET in df_stat.columns:
        cost_board, cost_artifacts, cost_info = train_models(
            df_stat,
            target_col=COST_TARGET,
            level=level,
            model_names=(best_value_model,),
            sample_n=sample_n,
            target_winsor_q=target_winsor_q,
        )

    return {
        "value_leaderboard": value_board,
        "value_artifacts": value_artifacts,
        "value_info": value_info,
        "value_feature_importance": value_info.get("feature_importance", pd.DataFrame()),
        "best_value_model": best_value_model,
        "cost_leaderboard": cost_board,
        "cost_artifacts": cost_artifacts,
        "cost_info": cost_info,
        "cost_feature_importance": cost_info.get("feature_importance", pd.DataFrame())
        if cost_info
        else pd.DataFrame(),
    }


def feature_usage_report(bundle):
    rows = []
    for section in ["value_info", "cost_info"]:
        info = bundle.get(section)
        if not info:
            continue
        cat_set = set(info.get("cat_cols", []))
        target = info.get("target")
        for feature in info.get("feature_cols", []):
            rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "feature_type": "categorical" if feature in cat_set else "numeric",
                    "used_in_model": True,
                }
            )
    return pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)


def fit_diagnostics_report(bundle):
    frames = []
    for key in ["value_leaderboard", "cost_leaderboard"]:
        board = bundle.get(key)
        if board is not None and not board.empty:
            frames.append(board.copy())
    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    wanted = [
        "target",
        "model",
        "level",
        "target_transform",
        "target_winsor_q",
        "target_cap",
        "train_mse",
        "train_rmse",
        "train_mae",
        "train_wape",
        "valid_mse",
        "valid_rmse",
        "valid_mae",
        "valid_wape",
        "valid_bias_pct",
        "rmse_gap_pct",
        "wape_gap_pct",
        "fit_status",
        "fit_note",
    ]
    return out[[c for c in wanted if c in out.columns]].reset_index(drop=True)


def model_recommendation_report(value_leaderboard, cv_summary=None):
    if value_leaderboard is None or value_leaderboard.empty:
        return pd.DataFrame()

    report = value_leaderboard.copy()
    if cv_summary is not None and not cv_summary.empty:
        merge_cols = [
            c
            for c in [
                "target",
                "model",
                "cv_rmse_mean",
                "cv_rmse_std",
                "cv_wape_mean",
                "cv_wape_std",
                "cross_val_score_neg_rmse_mean",
            ]
            if c in cv_summary.columns
        ]
        if {"target", "model"}.issubset(merge_cols):
            report = report.merge(cv_summary[merge_cols], on=["target", "model"], how="left")

    report = report.sort_values(["valid_wape", "valid_rmse"], na_position="last").reset_index(
        drop=True
    )
    report["rank"] = report.index + 1

    recommendations = []
    for _, row in report.iterrows():
        if row["rank"] == 1 and row.get("fit_status") == "acceptable":
            recommendations.append("primary_model")
        elif row.get("fit_status") == "overfit_risk":
            recommendations.append("use_with_caution_reduce_complexity_or_add_regularization")
        elif row.get("fit_status") == "underfit_risk":
            recommendations.append("increase_complexity_or_add_predictive_features")
        elif row["rank"] <= 2:
            recommendations.append("backup_model")
        else:
            recommendations.append("not_preferred")
    report["model_recommendation"] = recommendations

    wanted = [
        "rank",
        "target",
        "model",
        "level",
        "model_recommendation",
        "valid_mse",
        "valid_rmse",
        "valid_mae",
        "valid_wape",
        "valid_bias_pct",
        "train_rmse",
        "train_wape",
        "rmse_gap_pct",
        "wape_gap_pct",
        "fit_status",
        "cv_rmse_mean",
        "cv_rmse_std",
        "cv_wape_mean",
        "cv_wape_std",
        "cross_val_score_neg_rmse_mean",
    ]
    return report[[c for c in wanted if c in report.columns]]


def model_report_tables(bundle, cv_summary=None):
    value_importance = bundle.get("value_feature_importance", pd.DataFrame())
    cost_importance = bundle.get("cost_feature_importance", pd.DataFrame())
    importance = pd.concat(
        [x for x in [value_importance, cost_importance] if x is not None and not x.empty],
        ignore_index=True,
    ) if not value_importance.empty or not cost_importance.empty else pd.DataFrame()

    return {
        "feature_usage": feature_usage_report(bundle),
        "feature_importance": importance,
        "fit_diagnostics": fit_diagnostics_report(bundle),
        "model_recommendations": model_recommendation_report(
            bundle.get("value_leaderboard"), cv_summary=cv_summary
        ),
    }


def _cv_fold_ranges(n_rows, n_splits):
    fold_size = n_rows // (n_splits + 1)
    ranges = []
    for fold in range(n_splits):
        train_end = fold_size * (fold + 1)
        valid_start = train_end
        valid_end = fold_size * (fold + 2) if fold < n_splits - 1 else n_rows
        if train_end > 0 and valid_end > valid_start:
            ranges.append((fold + 1, train_end, valid_start, valid_end))
    return ranges


def cross_validation_report(
    df_stat,
    target_col=VALUE_TARGET,
    level="low",
    model_names=("lightgbm",),
    n_splits=3,
    sample_n=60_000,
    target_winsor_q=DEFAULT_TARGET_WINSOR_Q,
    target_winsor_cols=SKEWED_OUTCOME_COLS,
):
    df_feat = build_features(df_stat)
    df_feat[target_col] = pd.to_numeric(df_feat[target_col], errors="coerce")
    df_feat = df_feat[df_feat[target_col].notna()].copy()
    df_feat[target_col] = df_feat[target_col].clip(lower=0)

    if sample_n is not None and len(df_feat) > sample_n:
        if DATE_COL in df_feat.columns and df_feat[DATE_COL].notna().any():
            df_feat = df_feat.sort_values(DATE_COL).tail(sample_n)
        else:
            df_feat = df_feat.sample(sample_n, random_state=RANDOM_STATE)

    if DATE_COL in df_feat.columns and df_feat[DATE_COL].notna().any():
        df_feat = df_feat.sort_values(DATE_COL).reset_index(drop=True)
    else:
        df_feat = df_feat.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    ranges = _cv_fold_ranges(len(df_feat), int(n_splits))
    if not ranges:
        return pd.DataFrame(), pd.DataFrame()

    feature_cols, cat_cols, num_cols = infer_feature_columns(df_feat)
    fold_rows = []
    model_names = tuple(model_names)

    for fold, train_end, valid_start, valid_end in ranges:
        train_df = df_feat.iloc[:train_end].copy()
        valid_df = df_feat.iloc[valid_start:valid_end].copy()

        X_train = sanitize_X(train_df[feature_cols], cat_cols, num_cols)
        X_valid = sanitize_X(valid_df[feature_cols], cat_cols, num_cols)

        y_train_raw = train_df[target_col].to_numpy(dtype="float64")
        y_valid_raw = valid_df[target_col].to_numpy(dtype="float64")
        should_winsor = target_col in set(target_winsor_cols or [])
        target_cap = (
            _target_cap_from_train(y_train_raw, target_winsor_q) if should_winsor else None
        )
        y_train_model = np.log1p(_apply_target_cap(y_train_raw, target_cap))
        y_valid_model = np.log1p(_apply_target_cap(y_valid_raw, target_cap))
        y_train_eval = np.log1p(_apply_target_cap(y_train_raw, None))
        y_valid_eval = np.log1p(_apply_target_cap(y_valid_raw, None))

        encoded_names = [m for m in model_names if m in {"xgboost", "lightgbm"}]
        if encoded_names:
            preprocessor = make_preprocessor(cat_cols, num_cols)
            X_train_enc = preprocessor.fit_transform(X_train).astype("float32")
            X_valid_enc = preprocessor.transform(X_valid).astype("float32")

            for model_name in encoded_names:
                model = make_model(model_name, level)
                model = _fit_encoded_model(
                    model_name,
                    model,
                    X_train_enc,
                    y_train_model,
                    X_valid_enc,
                    y_valid_model,
                )
                pred_train = model.predict(X_train_enc)
                pred_valid = model.predict(X_valid_enc)
                train_metrics = regression_metrics(y_train_eval, pred_train)
                valid_metrics = regression_metrics(y_valid_eval, pred_valid)
                fold_rows.append(
                    {
                        "target": target_col,
                        "model": model_name,
                        "level": normalize_level(level),
                        "fold": fold,
                        "train_rows": len(train_df),
                        "valid_rows": len(valid_df),
                        "cross_val_score_neg_rmse": -valid_metrics["rmse"],
                        "cross_val_score_neg_mse": -valid_metrics["mse"],
                        **prefix_metrics(train_metrics, "train"),
                        **prefix_metrics(valid_metrics, "valid"),
                        **fit_diagnostic(train_metrics, valid_metrics),
                    }
                )

        if "catboost" in model_names:
            model = make_model("catboost", level)
            model.fit(
                X_train,
                y_train_model,
                cat_features=cat_cols,
                eval_set=(X_valid, y_valid_model),
                use_best_model=True,
                early_stopping_rounds=80,
                verbose=False,
            )
            pred_train = model.predict(X_train)
            pred_valid = model.predict(X_valid)
            train_metrics = regression_metrics(y_train_eval, pred_train)
            valid_metrics = regression_metrics(y_valid_eval, pred_valid)
            fold_rows.append(
                {
                    "target": target_col,
                    "model": "catboost",
                    "level": normalize_level(level),
                    "fold": fold,
                    "train_rows": len(train_df),
                    "valid_rows": len(valid_df),
                    "cross_val_score_neg_rmse": -valid_metrics["rmse"],
                    "cross_val_score_neg_mse": -valid_metrics["mse"],
                    **prefix_metrics(train_metrics, "train"),
                    **prefix_metrics(valid_metrics, "valid"),
                    **fit_diagnostic(train_metrics, valid_metrics),
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    if fold_df.empty:
        return fold_df, pd.DataFrame()

    summary = (
        fold_df.groupby(["target", "model", "level"], as_index=False)
        .agg(
            cv_mse_mean=("valid_mse", "mean"),
            cv_mse_std=("valid_mse", "std"),
            cv_rmse_mean=("valid_rmse", "mean"),
            cv_rmse_std=("valid_rmse", "std"),
            cv_mae_mean=("valid_mae", "mean"),
            cv_mae_std=("valid_mae", "std"),
            cv_wape_mean=("valid_wape", "mean"),
            cv_wape_std=("valid_wape", "std"),
            cross_val_score_neg_rmse_mean=("cross_val_score_neg_rmse", "mean"),
            cross_val_score_neg_rmse_std=("cross_val_score_neg_rmse", "std"),
            folds=("fold", "nunique"),
        )
        .sort_values(["cv_wape_mean", "cv_rmse_mean"])
        .reset_index(drop=True)
    )
    return fold_df, summary


def predict_artifact(artifact, df_new):
    df_feat = build_features(df_new)
    for c in artifact["feature_cols"]:
        if c not in df_feat.columns:
            df_feat[c] = np.nan

    X = sanitize_X(
        df_feat[artifact["feature_cols"]],
        artifact["cat_cols"],
        artifact["num_cols"],
    )
    if artifact["kind"] == "encoded":
        X_enc = artifact["preprocessor"].transform(X).astype("float32")
        pred_log = artifact["model"].predict(X_enc)
    else:
        pred_log = artifact["model"].predict(X)
    return np.maximum(np.expm1(pred_log), 0.0)


def latest_context(df_stat, max_rows=None):
    df = df_stat.copy()
    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
        df = df.sort_values(DATE_COL)
    if "campaign_id" in df.columns:
        ctx = df.groupby("campaign_id", dropna=False).tail(1)
    else:
        ctx = df.tail(1)
    if max_rows is not None:
        ctx = ctx.head(max_rows)
    return ctx.reset_index(drop=True)


def candidate_values(history, col, current_value, multipliers, decimals=2):
    s = pd.to_numeric(history.get(col, pd.Series(dtype="float64")), errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    s = s[s > 0]

    cur = pd.to_numeric(pd.Series([current_value]), errors="coerce").iloc[0]
    vals = []

    if pd.notna(cur) and cur > 0:
        vals.extend((cur * multipliers).tolist())

    if not s.empty:
        lo, hi = s.quantile([0.05, 0.95]).to_numpy()
        q_vals = s.quantile([0.20, 0.35, 0.50, 0.65, 0.80]).to_numpy()
        vals.extend(q_vals.tolist())
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            vals = np.clip(vals, lo, hi).tolist()

    if not vals:
        return np.array([np.nan])

    vals = np.array(vals, dtype="float64")
    vals = vals[np.isfinite(vals)]
    vals = vals[vals > 0]
    if len(vals) == 0:
        return np.array([np.nan])
    return np.unique(np.round(vals, decimals))


def recommend_budget_roas(
    value_artifact,
    df_history,
    context_rows=None,
    cost_artifact=None,
    budget_grid=None,
    target_roas_grid=None,
    objective="balanced",
    top_n=3,
    min_expected_roas=None,
    target_roas_range_pct=DEFAULT_TARGET_ROAS_RANGE_PCT,
    target_roas_step_pct=DEFAULT_TARGET_ROAS_STEP_PCT,
):
    history_feat = build_features(df_history)
    if context_rows is None:
        context_rows = latest_context(df_history)

    base = context_rows.copy().reset_index(drop=True)
    base["__row_id"] = np.arange(len(base))

    parts = []
    for _, row in base.iterrows():
        current_budget = _last_positive_value(pd.DataFrame([row]), "budget")
        if not np.isfinite(current_budget):
            current_budget = _last_positive_value(history_feat, "budget")

        current_roas = _last_positive_value(pd.DataFrame([row]), "target_roas")
        if not np.isfinite(current_roas):
            current_roas = _last_positive_value(history_feat, "target_roas")

        budgets = (
            np.array(budget_grid, dtype="float64")
            if budget_grid is not None
            else np.array([current_budget], dtype="float64")
        )
        target_roases = (
            np.array(target_roas_grid, dtype="float64")
            if target_roas_grid is not None
            else target_roas_band_values(
                current_roas,
                range_pct=target_roas_range_pct,
                step_pct=target_roas_step_pct,
            )
        )
        budgets = _clean_candidate_grid(budgets, "budget")
        target_roases = _clean_candidate_grid(target_roases, "target_roas")

        combos = list(product(budgets, target_roases))
        tmp = pd.DataFrame([row.to_dict()] * len(combos))
        tmp["candidate_budget"] = [b for b, _ in combos]
        tmp["candidate_target_roas"] = [r for _, r in combos]
        tmp["budget"] = tmp["candidate_budget"]
        tmp["target_roas"] = tmp["candidate_target_roas"]
        parts.append(tmp)

    sim = pd.concat(parts, ignore_index=True)
    sim["pred_conv_value_6h"] = predict_artifact(value_artifact, sim)

    if cost_artifact is not None:
        sim["pred_cost"] = predict_artifact(cost_artifact, sim)
    else:
        sim["pred_cost"] = sim["candidate_budget"]

    sim["pred_cost"] = np.maximum(
        pd.to_numeric(sim["pred_cost"], errors="coerce").fillna(0).to_numpy(), EPS
    )
    sim["pred_expected_roas"] = sim["pred_conv_value_6h"] / sim["pred_cost"]
    sim["pred_value_per_budget"] = sim["pred_conv_value_6h"] / np.maximum(
        pd.to_numeric(sim["candidate_budget"], errors="coerce").fillna(0).to_numpy(), EPS
    )
    sim["budget"] = sim["candidate_budget"]
    sim["recommended_target_roas"] = sim["candidate_target_roas"]
    base_roas_by_row = (
        base.set_index("__row_id")["target_roas"].pipe(pd.to_numeric, errors="coerce")
        if "target_roas" in base.columns
        else pd.Series(dtype="float64")
    )
    sim["base_target_roas"] = sim["__row_id"].map(base_roas_by_row)
    sim["target_roas_change_pct"] = np.where(
        pd.to_numeric(sim["base_target_roas"], errors="coerce") > 0,
        sim["recommended_target_roas"]
        / pd.to_numeric(sim["base_target_roas"], errors="coerce")
        - 1.0,
        np.nan,
    )

    sim["value_rank"] = sim.groupby("__row_id")["pred_conv_value_6h"].rank(pct=True)
    sim["roas_rank"] = sim.groupby("__row_id")["pred_expected_roas"].rank(pct=True)
    sim["balanced_score"] = 0.65 * sim["value_rank"] + 0.35 * sim["roas_rank"]

    objective_col = {
        "max_value": "pred_conv_value_6h",
        "efficiency": "pred_expected_roas",
        "balanced": "balanced_score",
    }.get(objective)
    if objective_col is None:
        raise ValueError("objective must be: balanced, max_value, or efficiency")

    best_parts = []
    for row_id, g in sim.groupby("__row_id"):
        gg = g
        if min_expected_roas is not None:
            filtered = g[g["pred_expected_roas"] >= min_expected_roas]
            if not filtered.empty:
                gg = filtered
        best_parts.append(gg.nlargest(top_n, objective_col))

    best = pd.concat(best_parts, ignore_index=True)
    id_cols = [
        c
        for c in ["__row_id", "account_id", "campaign_id", "campaign_name", DATE_COL, "stat_hour"]
        if c in best.columns
    ]
    metric_cols = [
        "budget",
        "recommended_target_roas",
        "target_roas_change_pct",
        "pred_conv_value_6h",
        "pred_cost",
        "pred_expected_roas",
        "pred_value_per_budget",
        "balanced_score",
    ]
    return best[id_cols + metric_cols].reset_index(drop=True), sim


def _datetime_series(df):
    if DATE_COL in df.columns:
        dt = pd.to_datetime(df[DATE_COL], errors="coerce")
    elif "stat_date" in df.columns:
        dt = pd.to_datetime(df["stat_date"], errors="coerce")
        if "stat_hour" in df.columns:
            hour = pd.to_numeric(df["stat_hour"], errors="coerce").fillna(0)
            dt = dt + pd.to_timedelta(hour, unit="h")
    else:
        raise ValueError(f"df must contain {DATE_COL!r} or 'stat_date'.")
    return dt


def default_as_of_date(df):
    dt = _datetime_series(df)
    if not dt.notna().any():
        raise ValueError(f"No valid dates found in {DATE_COL!r} or 'stat_date'.")
    return dt.dt.date.max().isoformat()


def history_until(df_stat, as_of_date):
    """Return rows available up to the end of as_of_date."""
    as_of_start = pd.Timestamp(as_of_date).normalize()
    cutoff = as_of_start + pd.Timedelta(days=1)
    dt = _datetime_series(df_stat)
    return df_stat.loc[dt < cutoff].copy()


def history_before_date(df_stat, forecast_date):
    """Return rows strictly before the date being forecast."""
    forecast_start = pd.Timestamp(forecast_date).normalize()
    dt = _datetime_series(df_stat)
    return df_stat.loc[dt < forecast_start].copy()


def _campaign_mask(df, campaign_id):
    if "campaign_id" not in df.columns:
        raise ValueError("df must contain 'campaign_id'.")

    mask = df["campaign_id"].eq(campaign_id)
    mask = mask.fillna(False)

    str_mask = df["campaign_id"].astype("string").fillna("__MISSING__").eq(str(campaign_id))
    mask = mask | str_mask

    input_num = pd.to_numeric(pd.Series([campaign_id]), errors="coerce").iloc[0]
    if pd.notna(input_num):
        col_num = pd.to_numeric(df["campaign_id"], errors="coerce")
        mask = mask | col_num.eq(input_num).fillna(False)

    return mask


def make_campaign_date_context(df_history, campaign_id, forecast_date, hours=None):
    """Build rows for campaign_id on forecast_date using only prior history."""
    history = history_before_date(df_history, forecast_date)
    if history.empty:
        raise ValueError("No history is available before forecast_date.")

    dt = _datetime_series(history)
    work = history.copy()
    work["__dt"] = dt

    camp = work.loc[_campaign_mask(work, campaign_id)].copy()
    camp = camp[camp["__dt"].notna()].sort_values("__dt")
    if camp.empty:
        raise ValueError(f"No prior rows found for campaign_id={campaign_id!r}.")

    forecast_start = pd.Timestamp(forecast_date).normalize()
    prior = camp[camp["__dt"] < forecast_start].copy()
    if prior.empty:
        raise ValueError(f"No prior rows found before forecast_date={forecast_date!r}.")

    fallback_day = prior["__dt"].dt.normalize().max()
    base_rows = prior[prior["__dt"].dt.normalize() == fallback_day].copy()

    base_rows["__hour"] = (
        pd.to_numeric(base_rows["stat_hour"], errors="coerce")
        if "stat_hour" in base_rows.columns
        else base_rows["__dt"].dt.hour
    )
    base_rows["__hour"] = base_rows["__hour"].fillna(base_rows["__dt"].dt.hour).astype(int)

    if hours is not None:
        selected = []
        for hour in hours:
            hour = int(hour)
            same_hour = base_rows[base_rows["__hour"] == hour]
            row = same_hour.tail(1) if not same_hour.empty else base_rows.tail(1)
            record = row.iloc[0].copy()
            record["__hour"] = hour
            selected.append(record)
        base_rows = pd.DataFrame(selected)
    else:
        base_rows = base_rows.sort_values("__dt").groupby("__hour", as_index=False).tail(1)

    base_rows = base_rows.sort_values("__hour").reset_index(drop=True)
    base_dt = pd.to_datetime(base_rows["__dt"], errors="coerce")
    hours_series = pd.to_numeric(base_rows["__hour"], errors="coerce").fillna(0).astype(int)
    forecast_dt = forecast_start + pd.to_timedelta(hours_series, unit="h")

    ctx = base_rows.drop(columns=[c for c in ["__dt", "__hour"] if c in base_rows.columns])
    ctx[DATE_COL] = forecast_dt
    if "stat_date" in ctx.columns:
        ctx["stat_date"] = forecast_dt.dt.date
    if "stat_hour" in ctx.columns:
        ctx["stat_hour"] = hours_series.to_numpy()

    if "release_date" in ctx.columns:
        release_dt = pd.to_datetime(ctx["release_date"], errors="coerce")
        if "days_since_release" in ctx.columns:
            ctx["days_since_release"] = (
                forecast_dt.dt.normalize() - release_dt.dt.normalize()
            ).dt.days
    elif "days_since_release" in ctx.columns:
        delta_days = (forecast_dt.dt.normalize() - base_dt.dt.normalize()).dt.days
        ctx["days_since_release"] = pd.to_numeric(
            ctx["days_since_release"], errors="coerce"
        ) + delta_days

    return ctx.reset_index(drop=True)


def make_next_day_campaign_context(df_history, campaign_id, as_of_date, hours=None):
    """Build rows for campaign_id on as_of_date + 1 from the latest known pattern."""
    history = history_until(df_history, as_of_date)
    if history.empty:
        raise ValueError("No history is available up to as_of_date.")

    dt = _datetime_series(history)
    work = history.copy()
    work["__dt"] = dt

    camp = work.loc[_campaign_mask(work, campaign_id)].copy()
    camp = camp[camp["__dt"].notna()].sort_values("__dt")
    if camp.empty:
        raise ValueError(f"No rows found for campaign_id={campaign_id!r}.")

    as_of_start = pd.Timestamp(as_of_date).normalize()
    next_start = as_of_start + pd.Timedelta(days=1)
    day_rows = camp[(camp["__dt"] >= as_of_start) & (camp["__dt"] < next_start)]

    if day_rows.empty:
        fallback_day = camp["__dt"].dt.normalize().max()
        base_rows = camp[camp["__dt"].dt.normalize() == fallback_day].copy()
    else:
        base_rows = day_rows.copy()

    base_rows["__hour"] = (
        pd.to_numeric(base_rows["stat_hour"], errors="coerce")
        if "stat_hour" in base_rows.columns
        else base_rows["__dt"].dt.hour
    )
    base_rows["__hour"] = base_rows["__hour"].fillna(base_rows["__dt"].dt.hour).astype(int)

    if hours is not None:
        selected = []
        for hour in hours:
            hour = int(hour)
            same_hour = base_rows[base_rows["__hour"] == hour]
            row = same_hour.tail(1) if not same_hour.empty else base_rows.tail(1)
            record = row.iloc[0].copy()
            record["__hour"] = hour
            selected.append(record)
        base_rows = pd.DataFrame(selected)
    else:
        base_rows = base_rows.sort_values("__dt").groupby("__hour", as_index=False).tail(1)

    base_rows = base_rows.sort_values("__hour").reset_index(drop=True)
    base_dt = pd.to_datetime(base_rows["__dt"], errors="coerce")
    hours_series = pd.to_numeric(base_rows["__hour"], errors="coerce").fillna(0).astype(int)
    next_dt = next_start + pd.to_timedelta(hours_series, unit="h")

    ctx = base_rows.drop(columns=[c for c in ["__dt", "__hour"] if c in base_rows.columns])
    ctx[DATE_COL] = next_dt
    if "stat_date" in ctx.columns:
        ctx["stat_date"] = next_dt.dt.date
    if "stat_hour" in ctx.columns:
        ctx["stat_hour"] = hours_series.to_numpy()

    if "release_date" in ctx.columns:
        release_dt = pd.to_datetime(ctx["release_date"], errors="coerce")
        if "days_since_release" in ctx.columns:
            ctx["days_since_release"] = (next_dt.dt.normalize() - release_dt.dt.normalize()).dt.days
    elif "days_since_release" in ctx.columns:
        delta_days = (next_dt.dt.normalize() - base_dt.dt.normalize()).dt.days
        ctx["days_since_release"] = pd.to_numeric(
            ctx["days_since_release"], errors="coerce"
        ) + delta_days

    return ctx.reset_index(drop=True)


def _last_positive_value(df, col):
    if col not in df.columns:
        return np.nan
    work = df.copy()
    try:
        work["__dt_for_latest"] = _datetime_series(work)
        work = work.sort_values("__dt_for_latest")
    except Exception:
        pass

    s = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    s = s.dropna()
    s = s[s > 0]
    if s.empty:
        return np.nan
    return float(s.iloc[-1])


def target_roas_band_values(
    current_roas,
    range_pct=DEFAULT_TARGET_ROAS_RANGE_PCT,
    step_pct=DEFAULT_TARGET_ROAS_STEP_PCT,
    decimals=2,
):
    current = pd.to_numeric(pd.Series([current_roas]), errors="coerce").iloc[0]
    if pd.isna(current) or current <= 0:
        return np.array([np.nan])

    steps = np.arange(-float(range_pct), float(range_pct) + (float(step_pct) / 2.0), float(step_pct))
    values = current * (1.0 + steps)
    values = values[np.isfinite(values)]
    values = values[values > 0]
    return np.unique(np.round(values, decimals))


def _clean_candidate_grid(values, name):
    values = pd.to_numeric(pd.Series(values), errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    values = values.dropna()
    values = values[values > 0]
    values = np.unique(np.round(values.to_numpy(dtype="float64"), 2))
    if len(values) == 0:
        raise ValueError(f"No positive candidate values found for {name}.")
    return values


def campaign_candidate_grids(
    df_history,
    campaign_id,
    context_rows,
    budget_grid=None,
    target_roas_grid=None,
    target_roas_range_pct=DEFAULT_TARGET_ROAS_RANGE_PCT,
    target_roas_step_pct=DEFAULT_TARGET_ROAS_STEP_PCT,
):
    history_feat = build_features(df_history)
    camp_history = history_feat.loc[_campaign_mask(history_feat, campaign_id)].copy()

    if camp_history.empty:
        camp_history = history_feat

    current_budget = _last_positive_value(context_rows, "budget")
    if not np.isfinite(current_budget):
        current_budget = _last_positive_value(camp_history, "budget")

    current_roas = _last_positive_value(context_rows, "target_roas")
    if not np.isfinite(current_roas):
        current_roas = _last_positive_value(camp_history, "target_roas")

    budgets = (
        np.array(budget_grid, dtype="float64")
        if budget_grid is not None
        else np.array([current_budget], dtype="float64")
    )
    target_roases = (
        np.array(target_roas_grid, dtype="float64")
        if target_roas_grid is not None
        else target_roas_band_values(
            current_roas,
            range_pct=target_roas_range_pct,
            step_pct=target_roas_step_pct,
        )
    )

    return (
        _clean_candidate_grid(budgets, "budget"),
        _clean_candidate_grid(target_roases, "target_roas"),
    )


def simulate_campaign_candidates(
    value_artifact,
    df_history,
    context_rows,
    campaign_id=None,
    cost_artifact=None,
    budget_grid=None,
    target_roas_grid=None,
    objective="balanced",
    top_n=5,
    min_expected_roas=None,
    target_roas_range_pct=DEFAULT_TARGET_ROAS_RANGE_PCT,
    target_roas_step_pct=DEFAULT_TARGET_ROAS_STEP_PCT,
):
    ctx = context_rows.copy().reset_index(drop=True)
    if campaign_id is None:
        if "campaign_id" not in ctx.columns or ctx["campaign_id"].dropna().empty:
            raise ValueError("campaign_id is required when context has no campaign_id.")
        campaign_id = ctx["campaign_id"].dropna().iloc[0]

    budgets, target_roases = campaign_candidate_grids(
        df_history=df_history,
        campaign_id=campaign_id,
        context_rows=ctx,
        budget_grid=budget_grid,
        target_roas_grid=target_roas_grid,
        target_roas_range_pct=target_roas_range_pct,
        target_roas_step_pct=target_roas_step_pct,
    )
    base_target_roas = _last_positive_value(ctx, "target_roas")

    parts = []
    candidate_id = 0
    for budget, target_roas in product(budgets, target_roases):
        tmp = ctx.copy()
        tmp["__candidate_id"] = candidate_id
        tmp["candidate_budget"] = budget
        tmp["candidate_target_roas"] = target_roas
        tmp["budget"] = budget
        tmp["target_roas"] = target_roas
        parts.append(tmp)
        candidate_id += 1

    sim = pd.concat(parts, ignore_index=True)
    sim["pred_conv_value_6h"] = predict_artifact(value_artifact, sim)

    if cost_artifact is not None:
        sim["pred_cost"] = predict_artifact(cost_artifact, sim)
        cost_agg = ("pred_cost", "sum")
    else:
        sim["pred_cost"] = np.nan
        cost_agg = ("candidate_budget", "first")

    agg = sim.groupby(
        ["__candidate_id", "candidate_budget", "candidate_target_roas"],
        as_index=False,
    ).agg(
        pred_conv_value_6h=("pred_conv_value_6h", "sum"),
        pred_cost=cost_agg,
        n_context_rows=("pred_conv_value_6h", "size"),
    )
    agg["pred_cost"] = np.maximum(
        pd.to_numeric(agg["pred_cost"], errors="coerce").fillna(0).to_numpy(), EPS
    )
    agg["pred_expected_roas"] = agg["pred_conv_value_6h"] / agg["pred_cost"]
    agg["pred_value_per_budget"] = agg["pred_conv_value_6h"] / np.maximum(
        agg["candidate_budget"].to_numpy(dtype="float64"), EPS
    )
    agg["budget"] = agg["candidate_budget"]
    agg["recommended_target_roas"] = agg["candidate_target_roas"]
    if np.isfinite(base_target_roas) and base_target_roas > 0:
        agg["target_roas_change_pct"] = (
            agg["recommended_target_roas"] / base_target_roas - 1.0
        )
    else:
        agg["target_roas_change_pct"] = np.nan

    agg["value_rank"] = agg["pred_conv_value_6h"].rank(pct=True)
    agg["roas_rank"] = agg["pred_expected_roas"].rank(pct=True)
    agg["balanced_score"] = 0.65 * agg["value_rank"] + 0.35 * agg["roas_rank"]

    objective_col = {
        "max_value": "pred_conv_value_6h",
        "efficiency": "pred_expected_roas",
        "balanced": "balanced_score",
    }.get(objective)
    if objective_col is None:
        raise ValueError("objective must be: balanced, max_value, or efficiency")

    candidates = agg
    if min_expected_roas is not None:
        filtered = agg[agg["pred_expected_roas"] >= min_expected_roas]
        if not filtered.empty:
            candidates = filtered

    best = candidates.nlargest(top_n, objective_col).copy()
    best["__row_id"] = 0
    forecast_dt = pd.to_datetime(ctx[DATE_COL], errors="coerce") if DATE_COL in ctx else None
    if forecast_dt is not None and forecast_dt.notna().any():
        best["forecast_date"] = forecast_dt.dt.date.min()

    for col in ["account_id", "campaign_id", "campaign_name"]:
        if col in ctx.columns and not ctx[col].dropna().empty:
            best[col] = ctx[col].dropna().iloc[0]

    id_cols = [
        c
        for c in [
            "__row_id",
            "forecast_date",
            "account_id",
            "campaign_id",
            "campaign_name",
        ]
        if c in best.columns
    ]
    metric_cols = [
        "budget",
        "recommended_target_roas",
        "target_roas_change_pct",
        "pred_conv_value_6h",
        "pred_cost",
        "pred_expected_roas",
        "pred_value_per_budget",
        "balanced_score",
        "n_context_rows",
    ]
    return best[id_cols + metric_cols].reset_index(drop=True), sim


def recommend_campaign_next_day(
    value_artifact,
    df_history,
    campaign_id,
    as_of_date,
    cost_artifact=None,
    budget_grid=None,
    target_roas_grid=None,
    objective="balanced",
    top_n=5,
    min_expected_roas=None,
    hours=None,
    target_roas_range_pct=DEFAULT_TARGET_ROAS_RANGE_PCT,
    target_roas_step_pct=DEFAULT_TARGET_ROAS_STEP_PCT,
):
    history = history_until(df_history, as_of_date)
    ctx = make_next_day_campaign_context(
        df_history=history,
        campaign_id=campaign_id,
        as_of_date=as_of_date,
        hours=hours,
    )
    return simulate_campaign_candidates(
        value_artifact=value_artifact,
        df_history=history,
        context_rows=ctx,
        campaign_id=campaign_id,
        cost_artifact=cost_artifact,
        budget_grid=budget_grid,
        target_roas_grid=target_roas_grid,
        objective=objective,
        top_n=top_n,
        min_expected_roas=min_expected_roas,
        target_roas_range_pct=target_roas_range_pct,
        target_roas_step_pct=target_roas_step_pct,
    )


def recommend_campaign_for_date(
    value_artifact,
    df_history,
    campaign_id,
    forecast_date,
    cost_artifact=None,
    budget_grid=None,
    target_roas_grid=None,
    objective="balanced",
    top_n=5,
    min_expected_roas=None,
    hours=None,
    target_roas_range_pct=DEFAULT_TARGET_ROAS_RANGE_PCT,
    target_roas_step_pct=DEFAULT_TARGET_ROAS_STEP_PCT,
):
    history = history_before_date(df_history, forecast_date)
    ctx = make_campaign_date_context(
        df_history=history,
        campaign_id=campaign_id,
        forecast_date=forecast_date,
        hours=hours,
    )
    return simulate_campaign_candidates(
        value_artifact=value_artifact,
        df_history=history,
        context_rows=ctx,
        campaign_id=campaign_id,
        cost_artifact=cost_artifact,
        budget_grid=budget_grid,
        target_roas_grid=target_roas_grid,
        objective=objective,
        top_n=top_n,
        min_expected_roas=min_expected_roas,
        target_roas_range_pct=target_roas_range_pct,
        target_roas_step_pct=target_roas_step_pct,
    )


def apply_scenario(context_rows, cost_lag_mult=1.0, pct_shift=0.0):
    df = context_rows.copy()
    lag_cols = [c for c in [f"prev_cost_{i}h" for i in range(1, 6)] if c in df.columns]
    pct_cols = [
        c for c in [f"percent_change_cost_{i}h" for i in range(1, 6)] if c in df.columns
    ]
    for c in lag_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce") * cost_lag_mult
    for c in pct_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce") + pct_shift
    return df


SCENARIOS = {
    "baseline": dict(cost_lag_mult=1.0, pct_shift=0.0),
    "cost_pressure_up": dict(cost_lag_mult=1.20, pct_shift=20.0),
    "demand_soft": dict(cost_lag_mult=0.80, pct_shift=-20.0),
    "volatile_spend": dict(cost_lag_mult=1.00, pct_shift=50.0),
}


def _safe_float(value):
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]


def suggest_adjustment(row):
    scenario = row.get("scenario")
    eff = _safe_float(row.get("pred_expected_roas"))
    base_eff = _safe_float(row.get("baseline_pred_expected_roas"))

    if scenario == "baseline":
        return "Dung target_roas khuyen nghi, giu budget gan nhat, theo doi thuc te sau 1-3h."

    if not np.isfinite(base_eff) or base_eff <= 0:
        return "Khong co baseline ro rang, giu budget gan nhat va uu tien thay doi target_roas tung buoc nho."

    if scenario == "cost_pressure_up":
        if eff >= base_eff * 0.95:
            return "Cost tang nhung ROAS con giu duoc: giu target_roas khuyen nghi va theo doi them."
        return "Cost tang lam ROAS giam: uu tien tang target_roas 4-8% trong bien do cho phep."

    if scenario == "demand_soft":
        if eff >= base_eff:
            return "Nhu cau giam nhung hieu qua on: giu budget gan nhat, tang target_roas nhe de loc traffic."
        return "Nhu cau giam va hieu qua kem: tang target_roas 8-16% va theo doi volume."

    if scenario == "volatile_spend":
        if eff >= base_eff:
            return "Bien dong cao nhung hieu qua on: giu budget gan nhat, chi doi target_roas theo buoc 2%."
        return "Bien dong cao va hieu qua giam: tang target_roas trong bien do 2-16%, cho them du lieu."

    return "Theo doi them truoc khi dieu chinh lon."


def scenario_recommendations(
    value_artifact,
    df_history,
    context_rows,
    cost_artifact=None,
    objective="balanced",
    top_n=1,
):
    outputs = []
    for scenario, cfg in SCENARIOS.items():
        scenario_ctx = apply_scenario(context_rows, **cfg)
        rec, _ = recommend_budget_roas(
            value_artifact=value_artifact,
            df_history=df_history,
            context_rows=scenario_ctx,
            cost_artifact=cost_artifact,
            objective=objective,
            top_n=top_n,
        )
        rec.insert(0, "scenario", scenario)
        outputs.append(rec)

    out = pd.concat(outputs, ignore_index=True)
    baseline = out[out["scenario"] == "baseline"][
        ["__row_id", "pred_expected_roas", "pred_conv_value_6h"]
    ].rename(
        columns={
            "pred_expected_roas": "baseline_pred_expected_roas",
            "pred_conv_value_6h": "baseline_pred_conv_value_6h",
        }
    )
    out = out.merge(baseline, on="__row_id", how="left")
    out["suggestion"] = out.apply(suggest_adjustment, axis=1)
    return out


def campaign_next_day_scenarios(
    value_artifact,
    df_history,
    campaign_id,
    as_of_date,
    cost_artifact=None,
    budget_grid=None,
    target_roas_grid=None,
    objective="balanced",
    top_n=1,
    min_expected_roas=None,
    hours=None,
    target_roas_range_pct=DEFAULT_TARGET_ROAS_RANGE_PCT,
    target_roas_step_pct=DEFAULT_TARGET_ROAS_STEP_PCT,
):
    history = history_until(df_history, as_of_date)
    base_ctx = make_next_day_campaign_context(
        df_history=history,
        campaign_id=campaign_id,
        as_of_date=as_of_date,
        hours=hours,
    )

    outputs = []
    for scenario, cfg in SCENARIOS.items():
        scenario_ctx = apply_scenario(base_ctx, **cfg)
        rec, _ = simulate_campaign_candidates(
            value_artifact=value_artifact,
            df_history=history,
            context_rows=scenario_ctx,
            campaign_id=campaign_id,
            cost_artifact=cost_artifact,
            budget_grid=budget_grid,
            target_roas_grid=target_roas_grid,
            objective=objective,
            top_n=top_n,
            min_expected_roas=min_expected_roas,
            target_roas_range_pct=target_roas_range_pct,
            target_roas_step_pct=target_roas_step_pct,
        )
        rec.insert(0, "scenario", scenario)
        outputs.append(rec)

    out = pd.concat(outputs, ignore_index=True)
    baseline = out[out["scenario"] == "baseline"][
        ["__row_id", "pred_expected_roas", "pred_conv_value_6h"]
    ].rename(
        columns={
            "pred_expected_roas": "baseline_pred_expected_roas",
            "pred_conv_value_6h": "baseline_pred_conv_value_6h",
        }
    )
    out = out.merge(baseline, on="__row_id", how="left")
    out["suggestion"] = out.apply(suggest_adjustment, axis=1)
    return out


def campaign_date_scenarios(
    value_artifact,
    df_history,
    campaign_id,
    forecast_date,
    cost_artifact=None,
    budget_grid=None,
    target_roas_grid=None,
    objective="balanced",
    top_n=1,
    min_expected_roas=None,
    hours=None,
    target_roas_range_pct=DEFAULT_TARGET_ROAS_RANGE_PCT,
    target_roas_step_pct=DEFAULT_TARGET_ROAS_STEP_PCT,
):
    history = history_before_date(df_history, forecast_date)
    base_ctx = make_campaign_date_context(
        df_history=history,
        campaign_id=campaign_id,
        forecast_date=forecast_date,
        hours=hours,
    )

    outputs = []
    for scenario, cfg in SCENARIOS.items():
        scenario_ctx = apply_scenario(base_ctx, **cfg)
        rec, _ = simulate_campaign_candidates(
            value_artifact=value_artifact,
            df_history=history,
            context_rows=scenario_ctx,
            campaign_id=campaign_id,
            cost_artifact=cost_artifact,
            budget_grid=budget_grid,
            target_roas_grid=target_roas_grid,
            objective=objective,
            top_n=top_n,
            min_expected_roas=min_expected_roas,
            target_roas_range_pct=target_roas_range_pct,
            target_roas_step_pct=target_roas_step_pct,
        )
        rec.insert(0, "scenario", scenario)
        outputs.append(rec)

    out = pd.concat(outputs, ignore_index=True)
    baseline = out[out["scenario"] == "baseline"][
        ["__row_id", "pred_expected_roas", "pred_conv_value_6h"]
    ].rename(
        columns={
            "pred_expected_roas": "baseline_pred_expected_roas",
            "pred_conv_value_6h": "baseline_pred_conv_value_6h",
        }
    )
    out = out.merge(baseline, on="__row_id", how="left")
    out["suggestion"] = out.apply(suggest_adjustment, axis=1)
    return out
