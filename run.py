"""Replay, render and evaluate one scene or the complete release."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(PHYSWORLD_GNN_DATA=str(ROOT/'data'), PHYSTWIN_DATA=str(ROOT/'data/real_scenes'),
                  PHYSTWIN_HUMAN_MASK=str(ROOT/'data/human_masks'))
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch
import predict as real
from bundle import config_from_bundled
from evaluate import evaluate_scene

def predict(scene, output):
    assets = ROOT/'scenes'/scene
    out = output/scene
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for 3DGS rendering')
    cfg, ckpt, graph = config_from_bundled(scene, ROOT/'scenes')
    args = SimpleNamespace(scene=scene, checkpoint=ckpt, preprocess_dir=graph,
        physics_ckpt=str(assets/'physics_best.pth'), n_his=None, out_dir=str(out),
        source_episode=0)
    real.predict_real(cfg,args)
    with np.load(out/'real_rollout.npz') as data:
        bones = data['pred_kp']
    capture = ROOT/'data/real_scenes'/scene
    metadata = capture/'metadata.json'
    pose, intrinsics = real.my_get_camera_view_phystwin(str(capture/'calibrate.pkl'), str(metadata), cam_id=0)
    ply = capture/'gaussian_output/point_cloud/iteration_10000/point_cloud.ply'
    real.render_gs_eval_frames(bones, real.load_3dgs_model(str(ply)), pose, intrinsics,
                               str(out/'gs_eval'), torch.device('cuda'), json.loads(metadata.read_text())['WH'])

def evaluate(scene, output):
    out = output / scene
    evaluate_scene(scene, str(out/'inference.pkl'), str(out/'gs_eval'), str(out/'metrics.json'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', default='all', help='A scene directory name or all.')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs')
    parser.add_argument('--stage', choices=['all', 'infer', 'evaluate'], default='all')
    args = parser.parse_args()
    scenes_dir = ROOT / 'scenes'
    if not scenes_dir.is_dir() or not (ROOT / 'data').is_dir():
        parser.error('Missing data/ or scenes/. Download both directories as described in README.md.')
    scenes = sorted(p.name for p in scenes_dir.iterdir() if p.is_dir())
    if not scenes:
        parser.error('No scenes found. Download the dataset as described in README.md.')
    if args.scene != 'all' and args.scene not in scenes:
        parser.error(f'Unknown scene {args.scene!r}. Available scenes: {", ".join(scenes)}')
    for scene in scenes if args.scene == 'all' else [args.scene]:
        if args.stage in ('all', 'infer'):
            predict(scene, args.output.resolve())
        if args.stage in ('all', 'evaluate'):
            evaluate(scene, args.output.resolve())
