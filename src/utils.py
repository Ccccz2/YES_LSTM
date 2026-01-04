from pathlib import Path
from datetime import datetime
import random
import numpy as np
import tensorflow as tf

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def get_project_root():
    return Path(__file__).resolve().parents[1]

def make_run_dir(root: Path):
    tag = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    out = root / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    return out
