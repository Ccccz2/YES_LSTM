import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def regression_metrics(y_true, y_pred):
    r2, rmse, mae = [], [], []

    for j in range(y_true.shape[1]):
        yt, yp = y_true[:, j], y_pred[:, j]
        r2.append(r2_score(yt, yp))
        rmse.append(np.sqrt(mean_squared_error(yt, yp)))
        mae.append(mean_absolute_error(yt, yp))

    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "r2_mean": float(np.mean(r2)),
        "rmse_mean": float(np.mean(rmse)),
        "mae_mean": float(np.mean(mae)),
    }

def summarize_cv_results(df, target_cols):
    """
    df: 每折结果 DataFrame（fold级）
    target_cols: 目标列名列表
    """
    row = {}

    for name in target_cols:
        row[f"R2_{name}"] = df[f"R2_{name}"].mean()
        row[f"RMSE_{name}"] = df[f"RMSE_{name}"].mean()
        row[f"MAE_{name}"] = df[f"MAE_{name}"].mean()

    if "R2_mean" in df.columns:
        row["R2_mean"] = df["R2_mean"].mean()
        row["RMSE_mean"] = df["RMSE_mean"].mean()
        row["MAE_mean"] = df["MAE_mean"].mean()

    return row

def summarize_fold_metrics(df_folds: pd.DataFrame, target_cols):
    """
    从每折指标表（fold级）汇总出 mean/std 两套结果，方便与 NOT_LSTM 表结构对齐。
    返回：summary_row(dict)
    """
    row = {}

    # 每个目标：mean / std
    for name in target_cols:
        for met in ["R2", "RMSE", "MAE"]:
            col = f"{met}_{name}"
            row[f"{col}_mean"] = float(df_folds[col].mean())
            row[f"{col}_std"] = float(df_folds[col].std(ddof=1)) if len(df_folds) > 1 else 0.0

    # 多目标平均列（如果存在）
    for met in ["R2_mean", "RMSE_mean", "MAE_mean"]:
        if met in df_folds.columns:
            row[f"{met}_mean"] = float(df_folds[met].mean())
            row[f"{met}_std"] = float(df_folds[met].std(ddof=1)) if len(df_folds) > 1 else 0.0

    return row
