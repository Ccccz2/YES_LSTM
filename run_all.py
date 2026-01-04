from pathlib import Path
import yaml
import pandas as pd

from src.utils import set_seed, get_project_root, make_run_dir
from src.data import load_task_config, load_data
from src.cv import run_cv
from src.metrics import summarize_cv_results


def main():
    root = get_project_root()
    data_path = root / "data" / "raw" / "cz_drill.xlsx"

    run_dir = make_run_dir(root)

    # 读取训练配置
    train_cfg = yaml.safe_load(open(root / "configs" / "train.yaml", encoding="utf-8"))
    set_seed(train_cfg["seed"])

    for task_file in ["task_A.yaml", "task_B.yaml"]:
        task_cfg = load_task_config(root / "configs" / task_file)

        df,X, y, groups = load_data(
            data_path,
            task_cfg,
            seq_len=train_cfg["seq_len"]
        )

        res = run_cv(
            X, y, groups,
            task_cfg=task_cfg,
            train_cfg=train_cfg["train"],
            model_cfg=train_cfg["model"]
        )

        out = run_dir / f"{task_cfg['name']}_LSTM_metrics.csv"
        res.to_csv(out, index=False, encoding="utf-8-sig")
        # 新增NOT_LSTM 对齐的汇总结果
        summary = summarize_cv_results(res, task_cfg["target_cols"])
        summary["Model"] = "LSTM"
        summary_df = pd.DataFrame([summary])
        summary_path = run_dir / f"{task_cfg['name']}_LSTM_summary.csv"
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")  #生成的两张summary表可以直接对齐NOT_LSTM里all_table的表格

    print("YES_LSTM finished. Results in:", run_dir)

if __name__ == "__main__":
    main()
