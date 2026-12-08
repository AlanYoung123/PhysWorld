# PhysWorld
Official repository for "PhysWorld: From Real Videos to World Models of Deformable Objects via Physics-Aware Demonstration Synthesis"

[![arXiv](https://img.shields.io/badge/arXiv-2510.21447-b10.svg)](https://arxiv.org/abs/2510.21447)
[![Project](https://img.shields.io/badge/Project-Website-orange)](https://physworld.github.io/)

## Abstract
Interactive world models that simulate object dynamics are crucial for robotics, VR, and AR. However, it remains a significant challenge to learn physics-consistent dynamics models from limited real-world video data, especially for deformable objects with spatially-varying physical properties. To overcome the challenge of data scarcity, we propose PhysWorld, a novel framework that utilizes a simulator to synthesize physically plausible and diverse demonstrations to learn efficient world models. Specifically, we first construct a physics-consistent digital twin within MPM simulator via constitutive model selection and global-to-local optimization of physical properties. Subsequently, we apply part-aware perturbations to the physical properties and generate various motion patterns for the digital twin, synthesizing extensive and diverse demonstrations. Finally, using these demonstrations, we train a lightweight GNN-based world model that is embedded with physical properties. The real video can be used to further refine the physical properties. PhysWorld achieves accurate and fast future predictions for various deformable objects, and also generalizes well to novel interactions. Experiments show that PhysWorld has competitive performance while enabling inference speeds 47 times faster than the recent state-of-the-art method, ie., PhysTwin. The sections below describe how to run the released GNN checkpoints.

<p align="center"><img src="./figures/overview.png" width="95%"></p>
Overview of PhysWorld. The framework first constructs a physics-consistent digital twin from videos, then uses it to generate diverse 4D demonstrations, and finally trains a GNN-based world model for real-time future state prediction.


## 📢 News

-  [Project Page](https://physworld.github.io/) is now available!
-  [arXiv preprint](https://arxiv.org/abs/2510.21447) is now available!
-  GNN Inference code and model checkpoints released!

## Create the Conda environment

```bash
#Setup conda environment.
conda create -n physworld-gnn python=3.10 pip setuptools=75.1.0 wheel -y
conda activate physworld-gnn
conda install -c nvidia/label/cuda-11.8.0 cuda-toolkit=11.8.0 -y
export CUDA_HOME="$CONDA_PREFIX"
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@V0.7.8"

#Install Gaussian Rasterization module.
mkdir -p third-party
cd third-party
git clone --recurse-submodules https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth.git
cd diff-gaussian-rasterization-w-depth
git checkout cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110
git submodule update --init --recursive
python -m pip install --no-build-isolation .
cd ../..
```

## GNN Inference and Evaluation

Before running inference, download the scene data and checkpoints from  [here](https://huggingface.co/datasets/AlanYoung123/physworld-gnn-data).

From the repository root, run the following commands.

```bash
python -m pip install huggingface_hub
hf download AlanYoung123/physworld-gnn-data --repo-type dataset --include "data/**" --include "scenes/**" --local-dir .
```

After downloading, `data/` (from [PhysTwin](https://github.com/jianghanxiao/phystwin)) and `scenes/` should both be next to `run.py`.

```bash
python run.py --stage infer --scene all --output ./outputs
```

Replace `all` with a scene directory name to run one scene. The command loads each scene's checkpoint and `physics_best.pth`, then writes the dense trajectory to `outputs/<scene>/inference.pkl` and the rendered frames to `outputs/<scene>/gs_eval/0/`.

### Compute evaluation metrics

```bash
python run.py --stage evaluate --scene all --output ./outputs
```

Use the same output directory as inference. The first image evaluation downloads AlexNet and LPIPS weights into the PyTorch cache and requires internet access. Later evaluations reuse the cached weights. Set `TORCH_HOME` to choose the cache location. Each `outputs/<scene>/metrics.json` reports Chamfer, Track, PSNR, SSIM, LPIPS, and IoU for the train and test splits. Use `--stage all` to run inference, rendering, and evaluation in one command.

## Acknowledgements

We thank the authors of the following projects for making their code and data open source:

- [GS-Dynamics](https://github.com/robo-alex/gs-dynamics)
- [PhysTwin](https://github.com/jianghanxiao/phystwin)
- [PhysGaussian](https://github.com/XPandora/PhysGaussian)


## Citation
If you make use of our work, please cite our paper.
```bibtex
@misc{yang2025physworldrealvideosworld,
      title={PhysWorld: From Real Videos to World Models of Deformable Objects via Physics-Aware Demonstration Synthesis},
      author={Yu Yang and Zhilu Zhang and Xiang Zhang and Yihan Zeng and Hui Li and Wangmeng Zuo},
      year={2025},
      eprint={2510.21447},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2510.21447},
}
```


