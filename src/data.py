import yaml
import pandas as pd
import numpy as np


def load_task_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(data_path, task_cfg, seq_len=1):
    """
    主实验入口：仅用于 seq_len=1 的“逐行样本”任务（对齐 NOT_LSTM）
    """
    if seq_len != 1:
        raise ValueError(
            "load_data() 仅用于主实验 seq_len=1（对齐 NOT_LSTM）。"
            "时间窗口试验使用 make_windows_by_group()."
        )

    df = pd.read_excel(data_path)

    X = df[task_cfg["feature_cols"]].to_numpy(dtype=float)   # (N, F)
    y = df[task_cfg["target_cols"]].to_numpy(dtype=float)    # (N, out_dim)

    # 对齐 NOT_LSTM：单步序列（不改变样本定义）
    X = X.reshape(X.shape[0], 1, X.shape[1])                 # (N, 1, F)

    groups = None
    if task_cfg.get("group_col"):
        groups = df[task_cfg["group_col"]].to_numpy()

    return df, X, y, groups


def make_windows_by_group(df: pd.DataFrame,
                          feature_cols,
                          target_cols,
                          seq_len: int,
                          group_col: str | None,
                          order_col: str | None = None):
    """
    扩展实验入口：按 group_col 分组后在每组内部做滑动窗口（seq_len>1）
    这样不会跨 UCS 组拼接成假序列。
    """
    if seq_len <= 1:
        raise ValueError("seq_len 必须 > 1 才是时间窗口实验。")

    Xw_list, yw_list, gw_list = [], [], []

    if group_col is None:
        df_work = df.copy()
        if order_col is not None:
            df_work = df_work.sort_values(order_col).reset_index(drop=True)

        X = df_work[feature_cols].to_numpy(dtype=float)
        y = df_work[target_cols].to_numpy(dtype=float)

        for i in range(len(df_work) - seq_len + 1):
            Xw_list.append(X[i:i + seq_len])
            yw_list.append(y[i + seq_len - 1])

        groups_w = None

    else:
        for g, df_g in df.groupby(group_col, sort=False):
            df_g = df_g.copy()
            if order_col is not None:
                df_g = df_g.sort_values(order_col).reset_index(drop=True)

            Xg = df_g[feature_cols].to_numpy(dtype=float)
            yg = df_g[target_cols].to_numpy(dtype=float)

            if len(df_g) < seq_len:
                continue

            for i in range(len(df_g) - seq_len + 1):
                Xw_list.append(Xg[i:i + seq_len])
                yw_list.append(yg[i + seq_len - 1])
                gw_list.append(g)

        groups_w = np.array(gw_list) if len(gw_list) > 0 else None

    Xw = np.array(Xw_list, dtype=float)
    yw = np.array(yw_list, dtype=float)
    return Xw, yw, groups_w
