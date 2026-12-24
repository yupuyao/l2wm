# The Geometry of Action-Induced Change in World Models

[Yupu Yao](https://yupuyao.github.io/), [Lu Cheng](https://lcheng.org/)

Official implementation for **L²WM**

[![Project Page](assets/project.svg)](https://yupuyao.github.io/l2wm.github.io/) [![Hugging Face Models](assets/weights.svg)](https://huggingface.co/collections/greycat111/l2wm-6b2c0234d4088ad35e103a13) [![Paper on arXiv](assets/arxiv.svg)](https://arxiv.org/abs/2612.39633)

## Setup

Use a CUDA-enabled PyTorch installation for training. Install the dependencies in a dedicated environment and point `LOCAL_DATASET_DIR` to the **parent** of the `datasets` folder.

```powershell
python -m pip install -r requirements.txt
$env:LOCAL_DATASET_DIR = "D:/data"
```

## Train

```bash
python train.py data=tworoom hydra.run.dir=outputs/tworoom
```

For a quick check on a single GPU, run

```bash
python train.py data=tworoom num_workers=0 loader.batch_size=4 trainer.max_epochs=1 +trainer.limit_train_batches=2 +trainer.limit_val_batches=1
```

## Plan with CEM

```bash
python eval.py --config-name=tworoom policy=outputs/tworoom/L2WM_epoch_10_object.ckpt
python eval.py --config-name=pusht policy=weights/pusht seed=42
python eval.py --config-name=reacher policy=weights/reacher seed=42
python eval.py --config-name=cube policy=weights/cube seed=42
```

Use a trusted training checkpoint or a local model directory containing `config.json` and `weights.pt` or `weights_epoch_10.pt`. For another epoch, pass the specific `.pt` file alongside its configuration. Set `eval.num_eval=2` for a smoke test or `eval.dataset_path=/path/to/file.h5` to select a file directly.

Hydra saves case indices, action sequences, per-step errors and hits in `<task>_<seed>.npz` under the run directory. Run `python -m unittest discover -s tests -v` to check causality, rollout consistency and gradients.

## Acknowledgments

We thank the authors of [LeWM](https://github.com/lucas-maes/le-wm) for releasing their code.

## Citation

```bibtex
@misc{yao2026geometryactioninducedchangeworld,
      title={The Geometry of Action-Induced Change in World Models}, 
      author={Yupu Yao and Lu Cheng},
      year={2026},
      eprint={2612.39633},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.39633}, 
}
```
