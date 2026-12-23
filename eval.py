"""Closed-loop CEM on paired simulator cases."""
import os
from pathlib import Path
from types import SimpleNamespace

import hydra
from hydra.core.hydra_config import HydraConfig

from evaluation.eval_cem import evaluate


@hydra.main(version_base=None, config_path="config/eval", config_name="tworoom")
def run(cfg):
    if not 1 <= cfg.eval.num_eval <= 200:
        raise ValueError("eval.num_eval must be between 1 and 200")
    if not 2 <= cfg.solver.topk <= cfg.solver.num_samples or cfg.solver.n_steps < 1:
        raise ValueError("CEM needs positive iterations and at least two elites")
    if cfg.eval.dataset_path:
        data = Path(cfg.eval.dataset_path)
    else:
        from stable_worldmodel.data.utils import get_cache_dir
        root = Path(os.environ.get("LOCAL_DATASET_DIR") or get_cache_dir())
        data = root / "datasets" / (cfg.eval.dataset_name + ".h5")
    if not data.is_file():
        raise FileNotFoundError(data)
    output = Path(HydraConfig.get().runtime.output_dir) / f"{cfg.task}_{cfg.seed}.npz"
    evaluate(SimpleNamespace(
        task=cfg.task, data=data, model=Path(cfg.eval.ckpt_path or cfg.policy),
        cases=cfg.eval.num_eval, seed=cfg.seed, device=cfg.solver.device,
        solver={k: cfg.solver[k] for k in ("num_samples", "topk", "n_steps")},
        output=output,
    ))


if __name__ == "__main__":
    run()
