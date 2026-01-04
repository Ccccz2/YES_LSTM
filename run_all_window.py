from pathlib import Path
import yaml
import pandas as pd
from datetime import datetime

from src.utils import set_seed, get_project_root, make_run_dir
from src.data import load_task_config, make_windows_by_group
from src.cv import run_cv
from src.metrics import summarize_fold_metrics

def main():
    root = get_project_root()
    data_path = root / "data" / "raw" / "cz_drill.xlsx"

    # 输出放到单独子目录，和 run_all 区分开
    windows_root = root / "windows"
    windows_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    run_dir = windows_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    train_all = yaml.safe_load(open(root / "configs" / "train.yaml", encoding="utf-8"))
    set_seed(train_all["seed"])

    # ======= 这里设置要测试的时间窗口 =======
    SEQ_LENS = [2, 3]     # 先做 2/3；数据太小最好不要≥5
    # =========================================

    # 如果有“时间/深度/序号”列，填到这里，如 时间（t/s）、深度（l/cm）等，否则就写None
    ORDER_COL = None

    df = pd.read_excel(data_path)

    # 用于汇总所有窗口的总表（每个 task+seq_len 一行）
    all_summary_rows = []

    for task_file in ["task_A.yaml", "task_B.yaml"]:
        task_cfg = load_task_config(root / "configs" / task_file)

        feature_cols = task_cfg["feature_cols"]
        target_cols = task_cfg["target_cols"]

        # 关键：按 UCS 分组做窗口（避免跨组拼接成假序列）
        group_col = task_cfg.get("group_col")

        for seq_len in SEQ_LENS:
            Xw, yw, groups_w = make_windows_by_group(
                df=df,
                feature_cols=feature_cols,
                target_cols=target_cols,
                seq_len=seq_len,
                group_col=group_col,
                order_col=ORDER_COL
            )

            # 样本数提示（不是错误）
            print(f"[{task_cfg['name']}] seq_len={seq_len} -> samples={Xw.shape[0]}")

            # 复用CV & scaler & 模型训练逻辑
            # 如果选择 GroupKFold，确保 task_cfg["cv"]["type"]="GroupKFold"
            # 且 n_splits <= 组数（UCS 只有 4 组）
            res_folds = run_cv(
                Xw, yw, groups_w,
                task_cfg=task_cfg,
                train_cfg=train_all["train"],
                model_cfg=train_all["model"]
            )

            # 1) 保存每折结果
            metrics_path = run_dir / f"{task_cfg['name']}_LSTM_seq{seq_len}_metrics.csv"
            res_folds.to_csv(metrics_path, index=False, encoding="utf-8-sig")

            # 2) 自动生成 summary（mean/std）
            summary = summarize_fold_metrics(res_folds, target_cols)
            summary.update({
                "Task": task_cfg["name"],
                "Model": "LSTM",
                "seq_len": seq_len,
                "n_samples": int(Xw.shape[0]),
                "cv_type": task_cfg["cv"]["type"],
                "n_splits": int(task_cfg["cv"]["n_splits"]),
            })
            summary_df = pd.DataFrame([summary])

            summary_path = run_dir / f"{task_cfg['name']}_LSTM_seq{seq_len}_summary.csv"
            summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

            all_summary_rows.append(summary)

    # 3) 保存一个总汇总表，方便画趋势图
    all_summary_df = pd.DataFrame(all_summary_rows)
    all_summary_df.to_csv(run_dir / "ALL_LSTM_window_summary.csv", index=False, encoding="utf-8-sig")

    print("YES_LSTM window experiments finished. Results in:", run_dir)

if __name__ == "__main__":
    main()
