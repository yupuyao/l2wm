"""Paired closed-loop evaluation for MuLO checkpoints."""
import json
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import h5py
import hdf5plugin  # Register HDF5 filters.
import numpy as np
import torch
from hydra.utils import instantiate
from jepa import JEPA
from mulo import MuLO


def load_model(folder, device):
    from stable_worldmodel import wm  # Register backbone utilities.
    if folder.suffix == ".ckpt":
        # Only load trusted full-object checkpoints from this training script.
        model = torch.load(folder, map_location="cpu", weights_only=False)
        if not isinstance(model, JEPA):
            raise TypeError("Expected an L2WM_epoch_*_object.ckpt")
        return model.eval().float().to(device)

    config = folder if folder.is_dir() else folder.parent
    cfg = json.loads((config / "config.json").read_text())
    spec = cfg["predictor"]
    for name, expected in {"gate_mode":"rank", "readout_normalization":"none",
                           "gate_scaling":"factor", "aux_dim":0}.items():
        if spec.get(name, expected) != expected:
            raise ValueError(f"Unsupported MuLO setting: {name}")
    keys = ("input_dim", "action_dim", "num_frames", "rank", "heads",
            "state_hidden_dim", "action_hidden_dim")
    model = JEPA(instantiate(cfg["encoder"]), MuLO(**{k: spec[k] for k in keys}),
                 instantiate(cfg["projector"]))
    if folder.is_dir():
        folder = folder / ("weights.pt" if (folder/"weights.pt").exists() else "weights_epoch_10.pt")
    weights = torch.load(folder, map_location="cpu", weights_only=True)
    # Legacy metadata for zero actions, unused by the dynamic-only operator.
    weights.pop("stationary_action", None)
    # Transformers 4 uses nested attention modules for ViT.
    if any(k.startswith("encoder.encoder.layer.") for k in model.state_dict()):
        mapped = {}
        for key, value in weights.items():
            if key.startswith("encoder.layers."):
                key = key.replace("encoder.layers.", "encoder.encoder.layer.", 1)
                for src, dst in [("q_proj", "attention.query"), ("k_proj", "attention.key"),
                                 ("v_proj", "attention.value"), ("o_proj", "output.dense")]:
                    key = key.replace("attention." + src + ".", "attention." + dst + ".")
                key = key.replace("mlp.fc1.", "intermediate.dense.").replace("mlp.fc2.", "output.dense.")
            mapped[key] = value
        weights = mapped
    model.load_state_dict(weights, strict=True)
    return model.eval().float().to(device)


def reacher_offset(env, data, rows):
    differences = []
    for i, row in enumerate(rows):
        env.reset(seed=14325 + i)
        env.set_state(qpos=data["qpos"][row], qvel=data["qvel"][row])
        env.env.task.target_qpos = None
        differences.append(data["pixels"][row].astype(np.int16) - env.render())
    median = np.rint(np.median(differences, axis=0)).astype(np.int16)
    return np.where(np.mean(np.stack(differences) == median, axis=0) >= .75, median, 0)


def solve(model, live, goal, mean, std, seed, *, num_samples=300, n_steps=30, topk=30):
    device = mean.device
    x = torch.as_tensor(np.stack([live, goal]), device=device).permute(0, 3, 1, 2).float() / 255
    x = (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor(
        [.229, .224, .225])[None, :, None, None]
    z, target = model.encode({"pixels": x[:, None]})["emb"][:, 0].contiguous()
    rng = torch.Generator(device=device).manual_seed(seed)
    mu = torch.zeros(5, mean.numel(), device=device)
    scale = torch.ones_like(std)
    for _ in range(n_steps):
        noise = torch.randn(num_samples, *mu.shape, generator=rng, device=device)
        noise[0] = 0
        actions = noise * scale + mu
        pred = model.predictor.rollout_features(z.expand(num_samples, -1), actions, terminal_only=True)
        costs = (pred - target).square().sum(-1)
        elite = actions.index_select(0, torch.topk(costs, topk, largest=False).indices)
        mu, scale = elite.mean(0), elite.std(0)
    return (mu * std + mean).cpu().numpy().reshape(25, -1)


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    push = args.task == "pusht"
    model = load_model(args.model, args.device)
    if push:
        from stable_worldmodel.envs.pusht.env import PushT
        env = PushT(with_target=False)
        env.with_target = True
    elif args.task == "tworoom":
        from stable_worldmodel.envs.two_room.env import TwoRoomEnv
        env = TwoRoomEnv()
    elif args.task == "cube":
        from stable_worldmodel.envs.ogbench.cube_env import CubeEnv
        env = CubeEnv(env_type="single", ob_type="states", multiview=False, width=224,
                      height=224, visualize_info=False, terminate_at_goal=False)
    else:
        from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
        env = ReacherDMControlWrapper(task="qpos_match", seed=42)
        env.env.task.qpos_threshold = .075
    indices = json.loads(Path(__file__).with_name("cem_rows.json").read_text())
    rows = indices[args.task][:args.cases]
    traces, plans = [], []
    try:
        with h5py.File(args.data, "r") as data:
            actions = data["action"][:].astype(float)
            actions = actions[np.isfinite(actions).all(1)]
            mean, std = [torch.tensor(np.tile(v, 5), device=args.device, dtype=torch.float32)
                         for v in (actions.mean(0), actions.std(0))]
            if args.task == "reacher":
                offset = reacher_offset(env, data, indices["calibration"])
            for i, row in enumerate(rows):
                if int(data["step_idx"][row + 25].item()) != int(data["step_idx"][row].item()) + 25:
                    raise ValueError("Dataset ordering differs from the evaluation set")
                env.reset(seed=3074000 + i)
                key = {"pusht": "state", "tworoom": "proprio", "cube": "privileged_block_0_pos",
                       "reacher": "qpos"}[args.task]
                goal = data[key][row + 25].astype(float)
                if push:
                    env._set_state(data["state"][row])
                    env._set_goal_state(data["state"][row + 25])
                elif args.task == "tworoom":
                    env._set_state(data["proprio"][row])
                    env._set_goal_state(data["proprio"][row + 25])
                elif args.task == "cube":
                    env.set_state(qpos=data["qpos"][row], qvel=data["qvel"][row])
                    env.set_target_pos(0, goal, data["privileged_block_0_quat"][row + 25])
                else:
                    env.set_state(qpos=data["qpos"][row], qvel=data["qvel"][row])
                    env.set_target_qpos(data["qpos"][row + 25])
                    env.env.task.target_qpos = None
                errors = []
                for k in range(2):
                    image = env.render().copy()
                    if args.task == "reacher":
                        image = (image.astype(np.int16) + offset).clip(0, 255).astype(np.uint8)
                    plan = solve(model, image, data["pixels"][row + 25], mean, std,
                                 args.seed + i + 100000 * k, **args.solver)
                    plans.append(plan)
                    for action in plan:
                        env.step(action.copy())
                        if push:
                            state = env._get_obs()
                            angle = abs(state[4] - goal[4]) % (2 * np.pi)
                            errors.append([np.linalg.norm(state[:4] - goal[:4]), min(angle, 2*np.pi-angle)])
                        elif args.task == "tworoom":
                            errors.append([np.linalg.norm(env.agent_position.detach().numpy() - goal)])
                        elif args.task == "cube":
                            errors.append([np.linalg.norm(env._data.joint("object_joint_0").qpos[:3] - goal)])
                        else:
                            errors.append(np.abs(env.env.physics.data.qpos - goal))
                traces.append(errors)
                if (i+1) % 20 == 0:
                    print(f"{i+1}/{len(rows)}", flush=True)
    finally:
        env.close()
    err = np.array(traces)
    if push:
        hits = (err[..., 0] < 40) & (err[..., 1] < np.pi/9)
    elif args.task == "tworoom":
        hits = err[..., 0] < 16
    elif args.task == "cube":
        hits = err[..., 0] <= .04
    else:
        hits = err.max(-1) < .075
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, rows=rows, seed=args.seed, err=err, hits=hits,
                        plans=np.array(plans).reshape(len(rows), 2, 25, -1))
    for n in (25, 50):
        success = hits[:, :n].any(1)
        print(f"{args.task} seed={args.seed} step={n}: {success.sum()}/{len(rows)} ({success.mean():.2%})")
