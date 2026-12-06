import os

DATA_ROOT = os.environ.get("PHYSWORLD_GNN_DATA", "/hdd/physworld/gnn")


def data_path(*parts: str) -> str:
    return os.path.join(DATA_ROOT, *parts)


def mpm_dir(scene: str) -> str:
    return data_path("mpm_data", scene)


def gen_dir(scene: str) -> str:
    return data_path("gen_data", scene)


def preprocessed_dir(scene: str) -> str:
    return data_path("preprocessed", scene)


def checkpoint_dir(scene: str) -> str:
    return data_path("checkpoints", scene)


def test_pkl(scene: str) -> str:
    return data_path("test_data", scene, "test_data.pkl")


def real_scene_dir(scene: str) -> str:
    return data_path("real_scenes", scene)


def optim_params_path(scene: str) -> str:
    return data_path("optim_params", scene, "best_params.pkl")


PHYSTWIN_ROOT = os.environ.get("PHYSTWIN_DATA", "/hdd/PhysTwin/data/different_types")


def phystwin_scene_dir(scene: str) -> str:
    return os.path.join(PHYSTWIN_ROOT, scene)


def phystwin_gs_ply(scene: str, iteration: int = 10000) -> str:
    return os.path.join(
        phystwin_scene_dir(scene),
        "gaussian_output",
        "point_cloud",
        f"iteration_{iteration}",
        "point_cloud.ply",
    )
