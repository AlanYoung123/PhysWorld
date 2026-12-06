import numpy as np
import torch
from plyfile import PlyData

def load_3dgs_model(ply_path):
    plydata = PlyData.read(ply_path)
    max_sh_degree = 3

    xyz_ply = np.stack((
        np.asarray(plydata.elements[0]["x"]),
        np.asarray(plydata.elements[0]["y"]),
        np.asarray(plydata.elements[0]["z"]),
    ), axis=1)
    print(f"original 3dgs num: {xyz_ply.shape[0]}")
    opacities_ply = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

    features_dc_ply = np.zeros((xyz_ply.shape[0], 3, 1))
    features_dc_ply[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
    features_dc_ply[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
    features_dc_ply[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

    extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
    extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
    assert len(extra_f_names) == 3 * (max_sh_degree + 1) ** 2 - 3
    features_extra_ply = np.zeros((xyz_ply.shape[0], len(extra_f_names)))
    for idx, attr_name in enumerate(extra_f_names):
        features_extra_ply[:, idx] = np.asarray(plydata.elements[0][attr_name])
    features_extra_ply = features_extra_ply.reshape(
        (features_extra_ply.shape[0], 3, (max_sh_degree + 1) ** 2 - 1)
    )

    scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
    scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
    scales_ply = np.zeros((xyz_ply.shape[0], len(scale_names)))
    for idx, attr_name in enumerate(scale_names):
        scales_ply[:, idx] = np.asarray(plydata.elements[0][attr_name])
    if scales_ply.shape[1] == 1:
        scales_ply = np.tile(scales_ply, (1, 3))

    rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
    rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
    rots_ply = np.zeros((xyz_ply.shape[0], len(rot_names)))
    for idx, attr_name in enumerate(rot_names):
        rots_ply[:, idx] = np.asarray(plydata.elements[0][attr_name])

    xyz_ply = torch.tensor(xyz_ply, dtype=torch.float, device="cuda")
    features_dc_ply = torch.tensor(features_dc_ply, dtype=torch.float, device="cuda")
    normalization = 1.0 / np.sqrt(4 * np.pi)
    precomp_colors = features_dc_ply[:, :, 0] * normalization + 0.5
    features_extra_ply = torch.tensor(features_extra_ply, dtype=torch.float, device="cuda")
    opacities_ply = torch.sigmoid(torch.tensor(opacities_ply, dtype=torch.float, device="cuda"))
    scales_ply = torch.exp(torch.tensor(scales_ply, dtype=torch.float, device="cuda"))
    rots_ply = torch.tensor(rots_ply, dtype=torch.float, device="cuda")
    return {
        "xyz_ply": xyz_ply,
        "features_dc_ply": features_dc_ply,
        "features_extra_ply": features_extra_ply,
        "opacities_ply": opacities_ply,
        "scales_ply": scales_ply,
        "rots_ply": rots_ply,
        "precomp_colors": precomp_colors,
    }
