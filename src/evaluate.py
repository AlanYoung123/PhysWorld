
from __future__ import annotations

import csv
import json
import os
import pickle
import sys

import numpy as np
import torch
from PIL import Image
from pytorch3d.loss import chamfer_distance
from scipy.spatial import KDTree

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from paths import PHYSTWIN_ROOT, real_scene_dir
from image_metrics import load_lpips, ssim


def _scene_dir(scene):
    gnn_dir = real_scene_dir(scene)
    if os.path.exists(os.path.join(gnn_dir, "final_data.pkl")):
        return gnn_dir
    phystwin_dir = os.path.join(PHYSTWIN_ROOT, scene)
    if os.path.exists(os.path.join(phystwin_dir, "final_data.pkl")):
        return phystwin_dir
    return gnn_dir

HUMAN_MASK_ROOT = os.environ.get(
    "PHYSTWIN_HUMAN_MASK",
    "/hdd/PhysTwin/data/different_types_human_mask",
)

def _load_split(scene):
    with open(os.path.join(_scene_dir(scene), "split.json")) as f:
        split = json.load(f)
    return int(split["train"][1]), int(split["test"][1])


def _load_vertices(path):
    with open(path, "rb") as f:
        verts = pickle.load(f)
    if isinstance(verts, dict):
        verts = verts.get("vertices") or verts.get("structure_pred")
    return np.asarray(verts, dtype=np.float32)


def evaluate_chamfer(scene, vertices):
    with open(os.path.join(_scene_dir(scene), "final_data.pkl"), "rb") as f:
        data = pickle.load(f)
    object_points = torch.as_tensor(data["object_points"], dtype=torch.float32)
    object_visibilities = torch.as_tensor(data["object_visibilities"], dtype=torch.bool)
    num_surface = int(data["object_points"].shape[1] + data["surface_points"].shape[0])
    verts = torch.as_tensor(vertices, dtype=torch.float32)
    train_end, test_end = _load_split(scene)
    test_end = min(test_end, int(verts.shape[0]))

    def run(start, end):
        errs = []
        for t in range(start, end):
            src = object_points[t][object_visibilities[t]]
            dst = verts[t, :num_surface]
            if src.shape[0] == 0:
                continue
            err = chamfer_distance(
                src.unsqueeze(0),
                dst.unsqueeze(0),
                single_directional=True,
                norm=1,
            )[0]
            errs.append(float(err.item()))
        return {
            "frame_len": len(errs),
            "chamfer_error": float(np.mean(errs)) if errs else float("nan"),
        }

    return {
        "train": run(1, train_end),
        "test": run(train_end, test_end),
    }


def evaluate_track(scene, vertices):
    track_path = os.path.join(_scene_dir(scene), "gt_track_3d.pkl")
    if not os.path.exists(track_path):
        print(f"  skip track: {track_path} not found")
        return {"train": None, "test": None}
    with open(track_path, "rb") as f:
        gt_track_3d = pickle.load(f)
    train_end, test_end = _load_split(scene)
    test_end = min(test_end, int(vertices.shape[0]), int(gt_track_3d.shape[0]))
    mask = ~np.isnan(gt_track_3d[0]).any(axis=1)
    _, idx = KDTree(vertices[0]).query(gt_track_3d[0][mask])

    def run(start, end):
        errs = []
        for t in range(start, end):
            new_mask = ~np.isnan(gt_track_3d[t][mask]).any(axis=1)
            gt_pts = gt_track_3d[t][mask][new_mask]
            pred_x = vertices[t][idx][new_mask]
            if len(pred_x) == 0:
                errs.append(0.0)
            else:
                errs.append(float(np.mean(np.linalg.norm(pred_x - gt_pts, axis=1))))
        return float(np.mean(errs)) if errs else float("nan")

    return {"train": run(1, train_end), "test": run(train_end, test_end)}


def _img2tensor(img, device):
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    arr = arr[:, :, :3].transpose(2, 0, 1)
    return torch.from_numpy(arr).unsqueeze(0).to(device)


def _psnr(a, b):
    mse = ((a - b) ** 2).reshape(a.shape[0], -1).mean(dim=1, keepdim=True)
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse.clamp(min=1e-12)))


def _read_png(path):
    if not os.path.exists(path):
        return None
    return np.array(Image.open(path))


def _gt_color_dir(scene, view=0):
    cands = [
        os.path.join(PHYSTWIN_ROOT, scene, "color", str(view)),
        os.path.join(real_scene_dir(scene), "color", str(view)),
    ]
    for p in cands:
        if os.path.isdir(p):
            return p
    return cands[0]


def _gt_mask_dir(scene, view=0):
    info_path = os.path.join(PHYSTWIN_ROOT, scene, "mask", f"mask_info_{view}.json")
    obj_idx = None
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        for key, value in info.items():
            if str(value).lower() != "hand":
                obj_idx = int(key)
                break
    cands = []
    if obj_idx is not None:
        cands.append(os.path.join(PHYSTWIN_ROOT, scene, "mask", str(view), str(obj_idx)))
    cands.extend([
        os.path.join(PHYSTWIN_ROOT, scene, "mask", str(view), "0"),
        os.path.join(PHYSTWIN_ROOT, scene, "mask", str(view)),
        os.path.join(real_scene_dir(scene), "mask", str(view), "0"),
        os.path.join(real_scene_dir(scene), "mask", str(view)),
    ])
    for p in cands:
        if os.path.isdir(p) and any(n.endswith(".png") for n in os.listdir(p)):
            return p
    return cands[0]


def _human_mask_path(scene, view, frame):
    return os.path.join(HUMAN_MASK_ROOT, scene, "mask", str(view), "0", f"{frame}.png")


def _render_path(render_dir, frame):
    view_dir = os.path.join(render_dir, "0")
    for name in (f"{frame:05d}.png", f"{frame:04d}.png", f"{frame}.png"):
        p = os.path.join(view_dir, name)
        if os.path.exists(p):
            return p
    return None


def evaluate_render(scene, render_dir, device=None, view=0):
    if render_dir is None or not os.path.isdir(os.path.join(render_dir, "0")):
        return None
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = load_lpips(device)

    train_end, test_end = _load_split(scene)
    color_dir = _gt_color_dir(scene, view)
    mask_dir = _gt_mask_dir(scene, view)

    def score_range(frames, split_name):
        psnrs, ssims, lpipss, ious = [], [], [], []
        missing = 0
        for t in frames:
            gt = _read_png(os.path.join(color_dir, f"{t}.png"))
            gt_mask = _read_png(os.path.join(mask_dir, f"{t}.png"))
            rend_p = _render_path(render_dir, t)
            human = _read_png(_human_mask_path(scene, view, t))
            if gt is None or gt_mask is None or rend_p is None:
                missing += 1
                continue
            render = np.array(Image.open(rend_p))
            render_mask = render[:, :, 3] if render.shape[-1] == 4 else np.ones_like(render[:, :, 0])
            gt_mask_f = gt_mask.astype(np.float32)
            if gt_mask_f.max() > 1.0:
                gt_mask_f = gt_mask_f / 255.0
            inv_human = np.ones(gt.shape[:2], dtype=np.float32)
            if human is not None:
                inv_human = (1.0 - human.astype(np.float32) / 255.0)
                if inv_human.ndim == 3:
                    inv_human = inv_human[..., 0]

            gt_rgb = gt.astype(np.float32) * gt_mask_f[..., None]
            gt_rgb[gt_mask_f == 0] = 0
            rend_rgb = render[:, :, :3].astype(np.float32)
            if rend_rgb.shape[:2] != gt_rgb.shape[:2]:
                rend_rgb = np.array(Image.fromarray(rend_rgb.astype(np.uint8)).resize(
                    (gt_rgb.shape[1], gt_rgb.shape[0]), Image.BILINEAR
                )).astype(np.float32)
                render_mask = np.array(Image.fromarray(render_mask).resize(
                    (gt_rgb.shape[1], gt_rgb.shape[0]), Image.NEAREST
                ))
                if inv_human.shape[:2] != gt_rgb.shape[:2]:
                    inv_human = np.array(Image.fromarray((inv_human * 255).astype(np.uint8)).resize(
                        (gt_rgb.shape[1], gt_rgb.shape[0]), Image.NEAREST
                    )).astype(np.float32) / 255.0

            gt_rgb = gt_rgb * inv_human[..., None]
            rend_rgb = rend_rgb * inv_human[..., None]
            render_mask = render_mask * inv_human

            gt_t = _img2tensor(gt_rgb, device)
            rd_t = _img2tensor(rend_rgb, device)
            psnrs.append(float(_psnr(rd_t, gt_t).item()))
            ssims.append(float(ssim(rd_t, gt_t).item()))
            with torch.no_grad():
                lpipss.append(float(lpips_fn(rd_t, gt_t).item()))
            inter = np.logical_and(gt_mask_f > 0, render_mask > 0).sum()
            union = np.logical_or(gt_mask_f > 0, render_mask > 0).sum()
            ious.append(float(inter / union) if union > 0 else 1.0)
        out = {
            "n_frames": len(psnrs),
            "n_missing": missing,
            "psnr": float(np.mean(psnrs)) if psnrs else float("nan"),
            "ssim": float(np.mean(ssims)) if ssims else float("nan"),
            "lpips": float(np.mean(lpipss)) if lpipss else float("nan"),
            "iou": float(np.mean(ious)) if ious else float("nan"),
        }
        print(
            f"  render {split_name}: PSNR={out['psnr']:.4f} SSIM={out['ssim']:.4f} "
            f"LPIPS={out['lpips']:.4f} IoU={out['iou']:.4f} n={out['n_frames']}"
        )
        return out

    print(f"===== PhysTwin render {scene} =====")
    return {
        "train": score_range(range(1, train_end), "train"),
        "test": score_range(range(train_end, test_end), "test"),
    }


def evaluate_scene(scene, inference_pkl, render_dir=None, out_json=None):
    vertices = _load_vertices(inference_pkl)
    train_end, test_end = _load_split(scene)
    print(f"===== PhysTwin metrics {scene} verts={vertices.shape} split={train_end}/{test_end} =====")
    chamfer = evaluate_chamfer(scene, vertices)
    track = evaluate_track(scene, vertices)
    print(
        f"  chamfer train/test = {chamfer['train']['chamfer_error']:.6f} / "
        f"{chamfer['test']['chamfer_error']:.6f}"
    )
    if track.get("train") is None:
        print("  track   skipped (no gt_track_3d.pkl)")
    else:
        print(f"  track   train/test = {track['train']:.6f} / {track['test']:.6f}")
    render = evaluate_render(scene, render_dir)
    result = {
        "scene": scene,
        "vertices_shape": list(vertices.shape),
        "split": {"train_end": train_end, "test_end": test_end},
        "chamfer": chamfer,
        "track": track,
        "render": render,
    }
    if out_json:
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)
    return result


def write_summary_csv(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    chamfer_path = os.path.join(out_dir, "final_results.csv")
    track_path = os.path.join(out_dir, "final_track.csv")
    render_path = os.path.join(out_dir, "output_dynamic.txt")
    with open(chamfer_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Case Name", "Train Frame Num", "Train Chamfer Error", "Test Frame Num", "Test Chamfer Error"])
        for r in results:
            ch = r["chamfer"]
            w.writerow([
                r["scene"],
                ch["train"]["frame_len"],
                ch["train"]["chamfer_error"],
                ch["test"]["frame_len"],
                ch["test"]["chamfer_error"],
            ])
    with open(track_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Case Name", "Train Track Error", "Test Track Error"])
        for r in results:
            w.writerow([r["scene"], r["track"]["train"], r["track"]["test"]])
    with open(render_path, "w", encoding="utf-8") as f:
        f.write(f"{'Scene':<28} | {'PSNR-tr':<10} | {'SSIM-tr':<10} | {'LPIPS-tr':<10} | {'IoU-tr':<10} | ")
        f.write(f"{'PSNR-te':<10} | {'SSIM-te':<10} | {'LPIPS-te':<10} | {'IoU-te':<10}\n")
        f.write("-" * 140 + "\n")
        for r in results:
            rd = r.get("render") or {}
            tr, te = rd.get("train") or {}, rd.get("test") or {}
            def v(d, k):
                x = d.get(k)
                return float("nan") if x is None else float(x)
            f.write(f"{r['scene']:<28} | {v(tr,'psnr'):<10.4f} | {v(tr,'ssim'):<10.4f} | {v(tr,'lpips'):<10.4f} | {v(tr,'iou'):<10.4f} | ")
            f.write(f"{v(te,'psnr'):<10.4f} | {v(te,'ssim'):<10.4f} | {v(te,'lpips'):<10.4f} | {v(te,'iou'):<10.4f}\n")
    return {"chamfer_csv": chamfer_path, "track_csv": track_path, "render_log": render_path}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--inference_pkl", required=True)
    parser.add_argument("--render_dir", default=None)
    parser.add_argument("--out_json", default=None)
    args = parser.parse_args()
    evaluate_scene(args.scene, args.inference_pkl, args.render_dir, args.out_json)
