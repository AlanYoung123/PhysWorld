import json
from pathlib import Path
import torch

N_HIS = 3
N_FUTURE = 5

def load_ckpt_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt


def infer_model_config(state, n_his=N_HIS):
    w = state["particle_encoder.model.0.weight"]
    nf = int(w.shape[0])
    in_dim = int(w.shape[1])
    psteps = [
        int(k.split(".")[1])
        for k in state
        if k.startswith("particle_propagators.") and k.endswith(".linear.weight")
    ]
    if not psteps:
        raise KeyError("checkpoint 里没有 particle_propagators，不是 DynamicsPredictorMyMultiLayer")
    pstep = max(psteps) + 1
    e_dim = in_dim - 7
    if e_dim not in (1, 3):
        raise ValueError(f"无法从 particle encoder in_dim={in_dim} 推断 E_dim")
    return {
        "verbose": False,
        "nf_particle": nf,
        "nf_relation": nf,
        "nf_effect": nf,
        "state_dim": 0,
        "action_dim": 3,
        "attr_dim": 2,
        "pstep": pstep,
        "motion_dim": 0,
        "rel_attr_dim": 2,
        "rel_group_dim": 1,
        "rel_distance_dim": 3,
        "collider_distance_dim": 1,
        "E_dim": int(e_dim),
        "friction_dim": 1,
        "elas_dim": 0,
        "n_his": int(n_his),
    }


def config_from_bundled(scene: str, bundled_root: Path):
    scene_dir = bundled_root / scene
    ckpt = scene_dir / "checkpoints" / "latest.pth"
    pre = scene_dir / "preprocess"
    cfg_path = pre / "config.json"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    if not cfg_path.exists():
        raise FileNotFoundError(cfg_path)
    pcfg = json.loads(cfg_path.read_text())
    state = load_ckpt_state(str(ckpt))
    model_config = infer_model_config(state, n_his=N_HIS)
    return {
        "train_config": {"n_his": N_HIS, "n_future": N_FUTURE},
        "model_config": model_config,
        "dataset_config": {
            "preprocess_dir": str(pre),
            "max_nobj": int(pcfg.get("max_nobj", 200)),
            "max_tool": int(pcfg.get("max_tool") or pcfg.get("tool_num") or 2),
            "max_nR": int(pcfg.get("max_nR", 1000)),
            "adj_thresh": float(pcfg.get("adj_thresh", 0.06)),
            "topk": int(pcfg.get("topk", 5)),
            "rebuild_tool_edges": pcfg.get("rebuild_tool_edges", "once"),
        },
        "predict_config": {
            "checkpoint": str(ckpt),
            "preprocess_dir": str(pre),
            "n_his": N_HIS,
            "n_future": N_FUTURE,
        },
    }, str(ckpt), str(pre)
