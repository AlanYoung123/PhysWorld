"""Fixed-graph GNN rollout and rendering for real captures."""
import json
import os
import pickle as pkl
import numpy as np
import torch
from data.utils import load_preprocessed_episode
from paths import phystwin_scene_dir, real_scene_dir, test_pkl
from gnn.model import DynamicsPredictorMyMultiLayer
from render.phystwin_LBS import get_topk_indices, interpolate_motions, knn_weights_new, my_get_camera_view_phystwin
from render.renderer import Renderer
from gaussian_io import load_3dgs_model


def collider_from_state(state_last, adj_thresh):
    return -torch.clamp(state_last[..., -1], min=-float(adj_thresh)).unsqueeze(-1)


def pad_relations(Rr, Rs, obj_kp_num, tool_num, max_nobj, max_tool, max_nR):
    n_rel = int(Rr.shape[0])
    if n_rel > max_nR:
        max_nR = int(n_rel)
    Rr_p = np.zeros((max_nR, max_nobj + max_tool), dtype=np.float32)
    Rs_p = np.zeros((max_nR, max_nobj + max_tool), dtype=np.float32)
    if n_rel == 0:
        return Rr_p, Rs_p
    Rr_p[:n_rel, :obj_kp_num] = Rr[:, :obj_kp_num]
    Rs_p[:n_rel, :obj_kp_num] = Rs[:, :obj_kp_num]
    Rr_p[:n_rel, max_nobj:max_nobj + tool_num] = Rr[:, obj_kp_num:obj_kp_num + tool_num]
    Rs_p[:n_rel, max_nobj:max_nobj + tool_num] = Rs[:, obj_kp_num:obj_kp_num + tool_num]
    return Rr_p, Rs_p


class EpisodeGraph:

    def __init__(self, ep, max_nobj, max_tool, max_nR, adj_thresh, device):
        pos = ep["pos_sampled"].astype(np.float32)  # (T, N, 3)
        eef = ep["eef_pos"].astype(np.float32)
        if eef.ndim == 2:
            eef = eef[:, None, :]
        elif eef.shape[0] < eef.shape[1]:
            eef = np.transpose(eef, (1, 0, 2))

        logE_s = ep["logE_smoothed"].astype(np.float32)
        friction = ep["friction"]
        Rr, Rs = ep["Rr"].astype(np.float32), ep["Rs"].astype(np.float32)

        self.pos = pos
        self.eef = eef
        self.fps_idx = ep["fps_idx"]
        self.T, self.n_obj = pos.shape[0], pos.shape[1]
        self.tool_num = eef.shape[1]
        self.max_nobj = max_nobj
        self.max_tool = max_tool
        self.adj_thresh = adj_thresh
        self.device = device
        self.n_nodes = max_nobj + max_tool

        if self.n_obj > max_nobj:
            raise ValueError(f"n_obj={self.n_obj} > max_nobj={max_nobj}")
        if self.tool_num > max_tool:
            raise ValueError(f"tool_num={self.tool_num} > max_tool={max_tool}")

        Rr_p, Rs_p = pad_relations(Rr, Rs, self.n_obj, self.tool_num, max_nobj, max_tool, max_nR)

        attrs = np.zeros((self.n_nodes, 2), dtype=np.float32)
        attrs[:self.n_obj, 0] = 1.0
        attrs[max_nobj:max_nobj + self.tool_num, 1] = 1.0

        p_instance = np.zeros((max_nobj, 1), dtype=np.float32)
        p_instance[:self.n_obj, 0] = 1.0

        obj_mask = np.zeros((max_nobj,), dtype=bool)
        obj_mask[:self.n_obj] = True
        state_mask = np.zeros((self.n_nodes,), dtype=bool)
        state_mask[:self.n_obj] = True
        state_mask[max_nobj:max_nobj + self.tool_num] = True
        tool_mask = np.zeros((self.n_nodes,), dtype=bool)
        tool_mask[max_nobj:max_nobj + self.tool_num] = True

        e_dim = 1 if logE_s.ndim == 1 else logE_s.shape[1]
        logE = np.zeros((self.n_nodes, e_dim), dtype=np.float32)
        if e_dim == 1:
            logE[:self.n_obj, 0] = logE_s
        else:
            logE[:self.n_obj] = logE_s

        friction_val = friction if np.isscalar(friction) else np.asarray(friction).reshape(-1)[0]
        frictions = np.zeros((self.n_nodes, 1), dtype=np.float32)
        frictions[:self.n_obj, 0] = float(friction_val)

        self.const = {
            "attrs": torch.from_numpy(attrs).float().to(device),
            "p_instance": torch.from_numpy(p_instance).float().to(device),
            "obj_mask": torch.from_numpy(obj_mask).to(device),
            "state_mask": torch.from_numpy(state_mask).to(device),
            "tool_mask": torch.from_numpy(tool_mask).to(device),
            "Rr": torch.from_numpy(Rr_p).float().to(device),
            "Rs": torch.from_numpy(Rs_p).float().to(device),
            "logE": torch.from_numpy(logE).float().to(device),
            "friction": torch.from_numpy(frictions).float().to(device),
        }
        self.max_nR = int(Rr_p.shape[0])
        self.Rr_np = Rr
        self.Rs_np = Rs
        tool_hit = (Rr[:, self.n_obj :].sum(axis=1) > 0) | (Rs[:, self.n_obj :].sum(axis=1) > 0)
        self.Rr_obj = np.asarray(Rr[~tool_hit], dtype=np.float32).copy()
        self.Rs_obj = np.asarray(Rs[~tool_hit], dtype=np.float32).copy()

    def set_relations(self, Rr, Rs):
        Rr = np.asarray(Rr, dtype=np.float32)
        Rs = np.asarray(Rs, dtype=np.float32)
        self.Rr_np, self.Rs_np = Rr, Rs
        n_rel = int(Rr.shape[0])
        if n_rel > self.max_nR:
            self.max_nR = int(n_rel)
        Rr_p, Rs_p = pad_relations(
            Rr, Rs, self.n_obj, self.tool_num, self.max_nobj, self.max_tool, self.max_nR
        )
        self.max_nR = int(Rr_p.shape[0])
        self.const["Rr"] = torch.from_numpy(Rr_p).float().to(self.device)
        self.const["Rs"] = torch.from_numpy(Rs_p).float().to(self.device)

    def fill_state(self, obj_xyz, eef_xyz):
        state = torch.zeros(self.n_nodes, 3, device=self.device)
        obj_xyz = torch.as_tensor(obj_xyz, dtype=torch.float32, device=self.device)
        eef_xyz = torch.as_tensor(eef_xyz, dtype=torch.float32, device=self.device)
        state[: obj_xyz.shape[0]] = obj_xyz
        state[self.max_nobj:self.max_nobj + self.tool_num] = eef_xyz
        return state

    def action_from_eef(self, eef_curr, eef_next):
        action = torch.zeros(self.n_nodes, 3, device=self.device)
        delta = torch.as_tensor(eef_next, dtype=torch.float32, device=self.device) - torch.as_tensor(
            eef_curr, dtype=torch.float32, device=self.device
        )
        action[self.max_nobj:self.max_nobj + self.tool_num] = delta
        return action

    def build_batch(self, state_history, action):
        graph = {k: v.unsqueeze(0) for k, v in self.const.items()}
        graph["state"] = state_history.unsqueeze(0)
        graph["action"] = action.unsqueeze(0)
        graph["collider_distance"] = collider_from_state(state_history[-1], self.adj_thresh).unsqueeze(0)
        return graph


def predict_step(model, graph):
    pred_state, _ = model(**graph)
    max_nobj = graph["p_instance"].shape[1]
    return pred_state[0, :max_nobj, :3]


def advance_history(graph_ep, state_history, pred_obj, eef_next):
    next_state = graph_ep.fill_state(pred_obj, eef_next)
    if pred_obj.shape[0] == graph_ep.max_nobj:
        next_state[:graph_ep.max_nobj] = pred_obj
    return torch.cat([state_history[1:], next_state.unsqueeze(0)], dim=0)


def l2_metrics(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    err = np.linalg.norm(pred - gt, axis=-1)  # (T, N)
    mse = np.mean((pred - gt) ** 2)
    return {
        "mse": float(mse),
        "mean_l2": float(err.mean()),
        "final_l2": float(err[-1].mean()) if err.shape[0] else float("nan"),
        "per_frame_l2": err.mean(axis=1).astype(np.float32),
    }


def load_model(config, device, checkpoint_path, n_his):
    model_config = dict(config["model_config"])
    model_config["n_his"] = n_his
    model = DynamicsPredictorMyMultiLayer(model_config, device)
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval().to(device)
    return model


def load_split(scene_dir):
    with open(os.path.join(scene_dir, "split.json")) as f:
        split = json.load(f)
    return int(split["frame_len"]), int(split["train"][1]), int(split["test"][1])


def resolve_real_scene_dir(scene):
    """Prefer the GNN data copy, then fall back to the original PhysTwin capture."""
    gnn_dir = real_scene_dir(scene)
    if os.path.exists(os.path.join(gnn_dir, "final_data.pkl")):
        return gnn_dir
    phystwin_dir = phystwin_scene_dir(scene)
    if os.path.exists(os.path.join(phystwin_dir, "final_data.pkl")):
        return phystwin_dir
    return gnn_dir


def load_real_eef(td):
    eef = td["eef_pos"].astype(np.float32)
    if eef.ndim == 2:
        eef = eef[:, None, :]
    elif eef.shape[0] < eef.shape[1]:
        eef = np.transpose(eef, (1, 0, 2))
    return eef


def align_eef_count(eef, n_tool):
    eef = np.asarray(eef, dtype=np.float32)
    if eef.shape[1] == n_tool:
        return eef
    out = np.zeros((eef.shape[0], n_tool, 3), dtype=np.float32)
    n = min(eef.shape[1], n_tool)
    out[:, :n] = eef[:, :n]
    if eef.shape[1] < n_tool and eef.shape[1] > 0:
        out[:, n:] = eef[:, -1:]
    return out


def merge_tool_edges(Rr_obj, Rs_obj, obj_xyz, eef_xyz, adj_thresh, topk):
    from graph import construct_edges

    eef_xyz = np.asarray(eef_xyz, dtype=np.float32)
    if eef_xyz.ndim == 1:
        eef_xyz = eef_xyz[None, :]
    positions = np.concatenate([np.asarray(obj_xyz, dtype=np.float32), eef_xyz], axis=0)
    Rr_all, Rs_all, _ = construct_edges(positions, adj_thresh, topk, tool_num=len(eef_xyz))
    n_obj = int(np.asarray(obj_xyz).shape[0])
    Rr_obj = np.asarray(Rr_obj, dtype=np.float32)
    Rs_obj = np.asarray(Rs_obj, dtype=np.float32)
    if Rr_obj.shape[0] > 0 and Rr_obj.shape[1] > n_obj:
        obj_only = ~((Rr_obj[:, n_obj:].sum(axis=1) > 0) | (Rs_obj[:, n_obj:].sum(axis=1) > 0))
        Rr_obj, Rs_obj = Rr_obj[obj_only], Rs_obj[obj_only]
    if Rr_all.shape[0] == 0:
        return Rr_obj, Rs_obj
    tool_edge = (Rr_all[:, n_obj:].sum(axis=1) > 0) | (Rs_all[:, n_obj:].sum(axis=1) > 0)
    if not np.any(tool_edge):
        return Rr_obj, Rs_obj
    if Rr_obj.shape[0] == 0:
        return Rr_all[tool_edge], Rs_all[tool_edge]
    return (
        np.concatenate([Rr_obj, Rr_all[tool_edge]], axis=0),
        np.concatenate([Rs_obj, Rs_all[tool_edge]], axis=0),
    )


def build_real_episode(scene, preprocess_dir, source_episode=0):
    scene_dir = resolve_real_scene_dir(scene)
    with open(os.path.join(scene_dir, "final_data.pkl"), "rb") as f:
        fd = pkl.load(f)
    if os.path.exists(test_pkl(scene)):
        with open(test_pkl(scene), "rb") as f:
            td = pkl.load(f)
    else:
        # New real-robot captures already contain everything needed for rollout.
        # Keep the same structure order used by PhysWorld MPM:
        # [tracked object | extra surface | interior].
        structure = np.concatenate([
            np.asarray(fd["object_points"][0]),
            np.asarray(fd["surface_points"]),
            np.asarray(fd["interior_points"]),
        ], axis=0).astype(np.float32)
        td = {
            "eef_pos": np.asarray(fd["controller_points"], dtype=np.float32),
            "structure_points": structure,
            "xyz_gt": [x.astype(np.float32) for x in fd["object_points"]],
        }
        print(f"test_data.pkl not found; using raw real capture from {scene_dir}")
    with open(os.path.join(preprocess_dir, "config.json")) as f:
        pcfg = json.load(f)

    train_ep = load_preprocessed_episode(os.path.join(preprocess_dir, str(source_episode)))
    fps_idx_down = train_ep["fps_idx_down"]
    fps_idx = train_ep["fps_idx"]
    ctrl_idx = fps_idx_down[fps_idx]

    pos_rest = train_ep["pos_sampled"][0].astype(np.float32)
    icp_info = None
    eef_train = train_ep["eef_pos"].astype(np.float32)
    if eef_train.ndim == 2:
        eef_train = eef_train[:, None, :]
    elif eef_train.shape[0] < eef_train.shape[1]:
        eef_train = np.transpose(eef_train, (1, 0, 2))

    n_tool = int(pcfg.get("tool_num", eef_train.shape[1]))
    eef_real = align_eef_count(load_real_eef(td), n_tool)
    eef_driven = eef_real.copy()

    structure = td["structure_points"].astype(np.float32)
    T = min(eef_driven.shape[0], int(fd["object_points"].shape[0]))
    if "xyz_mpm" in td:
        xyz_mpm = np.stack([x.astype(np.float32) for x in td["xyz_mpm"]], axis=0)
        T = min(T, xyz_mpm.shape[0])
        has_xyz_mpm = True
    else:
        xyz_mpm = np.repeat(structure[None], T, axis=0).astype(np.float32)
        has_xyz_mpm = False
    eef_driven = eef_driven[:T]
    eef_real = eef_real[:T]
    xyz_mpm = xyz_mpm[:T]
    pos_init_traj = np.repeat(pos_rest[None], T, axis=0)

    ep = {
        "pos_sampled": pos_init_traj,
        "eef_pos": eef_driven,
        "logE_smoothed": train_ep["logE_smoothed"].astype(np.float32),
        "friction": np.atleast_1d(np.asarray(train_ep["friction"], dtype=np.float32)),
        "Rr": train_ep["Rr"].astype(np.float32),
        "Rs": train_ep["Rs"].astype(np.float32),
        "fps_idx": fps_idx,
    }
    meta = {
        "ctrl_idx": ctrl_idx,
        "structure": structure,
        "xyz_mpm": xyz_mpm,
        "mpm_kp": xyz_mpm[:, ctrl_idx] if int(np.max(ctrl_idx)) < xyz_mpm.shape[1] else None,
        "xyz_gt": [x.astype(np.float32) for x in td["xyz_gt"]],
        "object_points": fd["object_points"].astype(np.float32),
        "object_visibilities": fd["object_visibilities"],
        "num_surface_points": fd["object_points"].shape[1] + fd["surface_points"].shape[0],
        "pcfg": pcfg,
        "eef_driven": eef_driven,
        "eef_real": eef_real,
        "eef_train0": eef_train[0],
        "source_episode": int(source_episode),
        "pos_rest": pos_rest,
        "logE": train_ep["logE_smoothed"].astype(np.float32),
        "friction": float(np.asarray(train_ep["friction"]).reshape(-1)[0]),
        "has_xyz_mpm": has_xyz_mpm,
        "icp": icp_info,
    }
    return ep, meta


@torch.no_grad()
def rollout_from_rest(model, graph_ep, n_his, rebuild_tool="once", topk=5, verbose=True):
    Rr_obj = getattr(graph_ep, "Rr_obj", graph_ep.Rr_np)
    Rs_obj = getattr(graph_ep, "Rs_obj", graph_ep.Rs_np)
    adj = graph_ep.adj_thresh

    def apply_tool_edges(obj_xyz, eef_xyz):
        if not rebuild_tool or rebuild_tool == "fixed":
            return
        Rr, Rs = merge_tool_edges(Rr_obj, Rs_obj, obj_xyz, eef_xyz, adj, topk)
        graph_ep.set_relations(Rr, Rs)

    obj0 = graph_ep.pos[0]
    apply_tool_edges(obj0, graph_ep.eef[0])
    s0 = graph_ep.fill_state(obj0, graph_ep.eef[0])
    state_history = s0.unsqueeze(0).repeat(n_his, 1, 1)
    preds = [torch.as_tensor(obj0, device=graph_ep.device, dtype=torch.float32)]
    n_tool_rel0 = int(graph_ep.Rr_np.shape[0] - np.asarray(Rr_obj).shape[0])
    if verbose:
        print(f"tool-edge rebuild={rebuild_tool} rest_tool_rel={n_tool_rel0}")
    for t_next in range(1, graph_ep.T):
        if rebuild_tool == "every":
            apply_tool_edges(preds[-1].detach().cpu().numpy(), graph_ep.eef[t_next - 1])
        action = graph_ep.action_from_eef(graph_ep.eef[t_next - 1], graph_ep.eef[t_next])
        graph = graph_ep.build_batch(state_history, action)
        pred_all = predict_step(model, graph)
        preds.append(pred_all[: graph_ep.n_obj].clone())
        state_history = advance_history(graph_ep, state_history, pred_all, graph_ep.eef[t_next])
    return torch.stack(preds, dim=0)


@torch.no_grad()
def lbs_from_bones(bones_np, rest_xyz, device, k=5, rest_quat=None):
    bones = torch.as_tensor(bones_np, dtype=torch.float32, device=device)
    all_pos = torch.as_tensor(rest_xyz, dtype=torch.float32, device=device).clone()
    quat = None if rest_quat is None else torch.as_tensor(rest_quat, dtype=torch.float32, device=device).clone()
    relation = get_topk_indices(bones[0], K=k)
    weights = knn_weights_new(bones[0], all_pos, K=k)
    out_xyz = torch.zeros(bones.shape[0], all_pos.shape[0], 3, device=device)
    out_xyz[0] = all_pos
    out_quat = None
    if quat is not None:
        out_quat = torch.zeros(bones.shape[0], quat.shape[0], quat.shape[1], device=device)
        out_quat[0] = quat
    for i in range(bones.shape[0] - 1):
        all_pos, quat, _ = interpolate_motions(
            bones=bones[i],
            motions=bones[i + 1] - bones[i],
            relations=relation,
            xyz=all_pos,
            quat=quat,
            weights=weights,
            device=str(device),
        )
        out_xyz[i + 1] = all_pos
        if out_quat is not None:
            out_quat[i + 1] = quat
    return out_xyz if out_quat is None else (out_xyz, out_quat)


@torch.no_grad()
def render_gs_eval_frames(bones_np, gs_params, w2c, k_int, save_dir, device, image_wh):
    from PIL import Image

    view_dir = os.path.join(save_dir, "0")
    os.makedirs(view_dir, exist_ok=True)
    renderer = Renderer(device)
    renderer.w, renderer.h = int(image_wh[0]), int(image_wh[1])
    bones = torch.as_tensor(bones_np, dtype=torch.float32, device=device)
    all_pos = gs_params["xyz_ply"].to(device).clone()
    all_rot = gs_params["rots_ply"].to(device).clone()
    rendervar = {
        "means3D": all_pos,
        "colors_precomp": gs_params["precomp_colors"].to(device),
        "rotations": all_rot,
        "opacities": gs_params["opacities_ply"].to(device),
        "scales": gs_params["scales_ply"].to(device),
        "means2D": torch.zeros_like(all_pos),
    }
    relation = get_topk_indices(bones[0], K=5)
    weights = knn_weights_new(bones[0], all_pos, K=5)

    def write_rgba(t, pos, rot):
        rendervar["means3D"] = pos
        rendervar["rotations"] = rot
        im, _ = renderer.render(w2c, k_int, rendervar, bg=[0.0, 0.0, 0.0])
        rgb = (im.detach().clamp(0, 1).cpu().numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
        alpha = (rgb.max(axis=-1) > 1).astype(np.uint8) * 255
        Image.fromarray(np.dstack([rgb, alpha])).save(os.path.join(view_dir, f"{t:05d}.png"))

    write_rgba(0, all_pos, all_rot)
    for i in range(bones.shape[0] - 1):
        all_pos, all_rot, _ = interpolate_motions(
            bones=bones[i],
            motions=bones[i + 1] - bones[i],
            relations=relation,
            xyz=all_pos,
            quat=all_rot,
            weights=weights,
            device=str(device),
        )
        write_rgba(i + 1, all_pos, all_rot)
    return view_dir


def dump_inference_pkl(path, vertices):
    import pickle as pkl

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pkl.dump(np.asarray(vertices, dtype=np.float32), f)
    return path


def chamfer_l1_one_way(src, dst):
    d = torch.cdist(src.unsqueeze(0), dst.unsqueeze(0), p=1)[0]
    return d.min(dim=1).values.mean().item()


def eval_chamfer_vs_gt(vertices, meta, start, end, device):
    obj = torch.from_numpy(meta["object_points"]).float().to(device)
    vis = torch.from_numpy(meta["object_visibilities"]).to(device)
    n_surf = meta["num_surface_points"]
    errs = []
    for t in range(max(start, 1), end):
        src = obj[t][vis[t]]
        dst = vertices[t, :n_surf]
        if src.shape[0] == 0:
            continue
        errs.append(chamfer_l1_one_way(src, dst))
    return float(np.mean(errs)) if errs else float("nan")


def split_metrics(pred, gt, train_end, test_end, n_his):
    out = {}
    for name, lo, hi in (("all", n_his, pred.shape[0]), ("train", n_his, train_end), ("test", train_end, test_end)):
        lo = min(max(lo, 0), pred.shape[0])
        hi = min(max(hi, lo), pred.shape[0])
        if hi <= lo:
            out[name] = None
            continue
        out[name] = l2_metrics(pred[lo:hi], gt[lo:hi])
    return out


def visible_l2_metrics(pred_surf, obj_pts, vis, start, end):
    errs = []
    per_frame = []
    lo = max(start, 1)
    hi = min(end, pred_surf.shape[0], obj_pts.shape[0], vis.shape[0])
    for t in range(lo, hi):
        mask = vis[t].astype(bool)
        if mask.sum() == 0:
            continue
        d = np.linalg.norm(pred_surf[t, mask] - obj_pts[t, mask], axis=-1)
        per_frame.append(float(d.mean()))
        errs.append(d)
    if not errs:
        return None
    all_err = np.concatenate(errs)
    return {
        "mean_l2": float(all_err.mean()),
        "mse": float(np.mean(all_err ** 2)),
        "final_l2": per_frame[-1],
        "n_frames": len(per_frame),
    }


def predict_real(config, args):
    scene = args.scene
    dataset_config = config["dataset_config"]
    train_config = config.get("train_config", {})
    predict_config = config.get("predict_config", {})
    preprocess_path = args.preprocess_dir or dataset_config["preprocess_dir"]
    checkpoint = args.checkpoint or predict_config.get("checkpoint")
    n_his = int(args.n_his or predict_config.get("n_his") or train_config.get("n_his", 3))
    out_dir = args.out_dir or os.path.join(
        predict_config.get("out_dir", "/hdd/physworld/gnn/outputs/predict"), "real_episode"
    )
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"scene: {scene}")
    print(f"preprocess: {preprocess_path}")
    print(f"test_data: {test_pkl(scene)}")
    resolved_scene_dir = resolve_real_scene_dir(scene)
    print(f"real_scene: {resolved_scene_dir}")

    frame_len, train_end, test_end = load_split(resolved_scene_dir)
    print(f"split: frame_len={frame_len}, train=[0,{train_end}), test=[{train_end},{test_end})")

    ep, meta = build_real_episode(scene, preprocess_path, source_episode=args.source_episode)
    max_nobj = dataset_config["max_nobj"]
    max_tool = dataset_config["max_tool"]
    max_nR = dataset_config["max_nR"]
    adj_thresh = dataset_config.get("adj_thresh", meta["pcfg"]["adj_thresh"])

    graph_ep = EpisodeGraph(ep, max_nobj, max_tool, max_nR, adj_thresh, device)
    if args.physics_ckpt:
        from physics import apply_physics_ckpt

        apply_physics_ckpt(graph_ep, args.physics_ckpt)
        meta["logE"] = graph_ep.const["logE"][: graph_ep.n_obj].detach().cpu().numpy()
        meta["friction"] = float(graph_ep.const["friction"][: graph_ep.n_obj].reshape(-1)[0])
    model = load_model(config, device, checkpoint, n_his)
    rebuild_tool = dataset_config.get("rebuild_tool_edges") or meta["pcfg"].get("rebuild_tool_edges", "once")
    topk = int(dataset_config.get("topk") or meta["pcfg"].get("topk", 5))

    eef0_delta = np.linalg.norm(meta["eef_driven"][0] - meta["eef_real"][0], axis=-1)
    print(
        f"GNN from train episode {meta['source_episode']}: "
        f"n_obj={graph_ep.n_obj}, n_rel_obj={int(ep['Rr'].shape[0])}, "
        f"n_tool={graph_ep.tool_num}, "
        f"logE mean={meta['logE'].mean():.4f}, friction={meta['friction']:.4f}"
    )
    print(
        f"control: absolute real eef | "
        f"|eef0_dummy - eef0_real|={eef0_delta} | rebuild_tool={rebuild_tool}"
    )
    print(f"n_his={n_his}, T={graph_ep.T}, adj_thresh={adj_thresh}")

    pred = rollout_from_rest(
        model, graph_ep, n_his, rebuild_tool=rebuild_tool, topk=topk
    ).cpu().numpy()
    struct_gt = meta["xyz_mpm"]
    n_track = int(meta["object_points"].shape[1])

    print("LBS: GNN keypoints -> all structure points (physworld_mpm gen_data pos 同源) ...")
    verts = lbs_from_bones(pred, meta["structure"], device)
    verts_np = verts.cpu().numpy()
    if meta["has_xyz_mpm"]:
        vs_struct = split_metrics(verts_np, struct_gt, train_end, test_end, n_his=1)
        print(f"\n--- GNN-LBS structure vs structure GT (n={struct_gt.shape[1]}) ---")
        for k, m in vs_struct.items():
            if m is None:
                continue
            print(f"  {k:5s}  mse={m['mse']:.6f}  mean_l2={m['mean_l2']:.6f}  final_l2={m['final_l2']:.6f}")
    else:
        vs_struct = {"train": None, "test": None, "all": None}
        print("\n--- structure GT unavailable; skip structure-vs-MPM metrics ---")

    vis_np = np.asarray(meta["object_visibilities"]).astype(bool)
    obj_np = meta["object_points"][: graph_ep.T]
    vs_vis = {
        "train": visible_l2_metrics(verts_np[:, :n_track], obj_np, vis_np, 1, train_end),
        "test": visible_l2_metrics(verts_np[:, :n_track], obj_np, vis_np, train_end, test_end),
        "all": visible_l2_metrics(verts_np[:, :n_track], obj_np, vis_np, 1, test_end),
    }
    print("\n--- Visible 1-1 L2 (LBS structure[:n_track] vs real object_points) ---")
    for k, m in vs_vis.items():
        if m is None:
            continue
        print(f"  {k:5s}  mse={m['mse']:.6f}  mean_l2={m['mean_l2']:.6f}  final_l2={m['final_l2']:.6f}")

    cd_train = eval_chamfer_vs_gt(verts, meta, 1, train_end, device)
    cd_test = eval_chamfer_vs_gt(verts, meta, train_end, test_end, device)
    cd_all = eval_chamfer_vs_gt(verts, meta, 1, test_end, device)
    print("\n--- Chamfer L1 (visible GT → GNN-LBS structure surface) ---")
    print(f"  train frames [1,{train_end}): {cd_train:.6f}")
    print(f"  test  frames [{train_end},{test_end}): {cd_test:.6f}")
    print(f"  all          [1,{test_end}): {cd_all:.6f}")

    metrics = {
        "scene": scene,
        "n_his": n_his,
        "n_obj": int(graph_ep.n_obj),
        "n_structure": int(meta["structure"].shape[0]),
        "n_track": n_track,
        "T": int(graph_ep.T),
        "source_episode": meta["source_episode"],
        "friction": meta["friction"],
        "logE_mean": float(meta["logE"].mean()),
        "eef0_train_vs_real": eef0_delta.tolist(),
        "control": "absolute_real_eef",
        "rebuild_tool_edges": rebuild_tool,
        "split": {"train_end": train_end, "test_end": test_end},
        "vs_structure_gt": {
            k: ({kk: vv for kk, vv in m.items() if kk != "per_frame_l2"} if m else None)
            for k, m in vs_struct.items()
        },
        "vs_visible_object_points": vs_vis,
        "chamfer_gnn": {"train": cd_train, "test": cd_test, "all": cd_all},
        "preprocess_dir": preprocess_path,
        "checkpoint": checkpoint,
        "physics_ckpt": args.physics_ckpt,
        "icp": None if meta["icp"] is None else {
            k: v for k, v in meta["icp"].items() if k not in ("source_rest", "target", "aligned")
        },
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    npz_path = os.path.join(out_dir, "real_rollout.npz")
    payload = dict(
        pred_kp=pred,
        structure_pred=verts_np,
        eef=meta["eef_driven"],
        eef_real=meta["eef_real"],
        ctrl_idx=meta["ctrl_idx"],
    )
    if meta["has_xyz_mpm"]:
        payload["structure_gt"] = struct_gt
    if vs_struct.get("all") is not None:
        payload["per_frame_l2_structure"] = vs_struct["all"]["per_frame_l2"]
    np.savez_compressed(npz_path, **payload)
    dump_inference_pkl(os.path.join(out_dir, "inference.pkl"), verts_np)

    return metrics
