import pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler

from .model import build_lstm
from .metrics import regression_metrics

def run_cv(X, y, groups, task_cfg, train_cfg, model_cfg):
    cv_type = task_cfg["cv"]["type"]
    n_splits = task_cfg["cv"]["n_splits"]

    if cv_type == "GroupKFold":
        splitter = GroupKFold(n_splits=n_splits).split(X, y, groups)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=42).split(X, y)

    seq_len = X.shape[1]
    n_features = X.shape[2]

    rows = []

    for fold, (tr, te) in enumerate(splitter, start=1):
        Xtr, Xte = X[tr], X[te]          # (n, seq_len, F)
        ytr, yte = y[tr], y[te]          # (n, out_dim)

        # X 标准化：按特征维度做（展开时间步）
        xs = StandardScaler().fit(Xtr.reshape(-1, n_features))    # (n*seq_len, F)
        Xtr_s = xs.transform(Xtr.reshape(-1, n_features)).reshape(Xtr.shape)
        Xte_s = xs.transform(Xte.reshape(-1, n_features)).reshape(Xte.shape)

        # y 标准化（和之前一样）
        ys = StandardScaler().fit(ytr)
        ytr_s = ys.transform(ytr)

        # 支持任意 seq_len 的模型
        model = build_lstm(
            seq_len=seq_len,
            n_features=n_features,
            out_dim=y.shape[1],
            hidden_size=model_cfg["hidden_size"],
            dropout=model_cfg["dropout"],
            lr=model_cfg["lr"],
        )

        model.fit(
            Xtr_s, ytr_s,
            epochs=train_cfg["epochs"],
            batch_size=train_cfg["batch_size"],
            verbose=0
        )

        ypred = ys.inverse_transform(model.predict(Xte_s, verbose=0))
        m = regression_metrics(yte, ypred)

        row = {"fold": fold}
        for i, name in enumerate(task_cfg["target_cols"]):
            row[f"R2_{name}"] = m["r2"][i]
            row[f"RMSE_{name}"] = m["rmse"][i]
            row[f"MAE_{name}"] = m["mae"][i]
        row["R2_mean"] = m["r2_mean"]
        row["RMSE_mean"] = m["rmse_mean"]
        row["MAE_mean"] = m["mae_mean"]
        rows.append(row)

    return pd.DataFrame(rows)
