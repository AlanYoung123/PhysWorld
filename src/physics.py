import torch

def _pack_physics(graph_ep, logE, friction):
    e_dim = 1 if logE.ndim == 1 else logE.shape[-1]
    logE_full = logE.new_zeros((graph_ep.n_nodes, e_dim))
    if e_dim == 1:
        logE_full[: graph_ep.n_obj, 0] = logE.reshape(-1)[: graph_ep.n_obj]
    else:
        logE_full[: graph_ep.n_obj] = logE[: graph_ep.n_obj]
    fr_full = friction.new_zeros((graph_ep.n_nodes, 1))
    fr_full[: graph_ep.n_obj, 0] = friction.reshape(-1)[0]
    graph_ep.const["logE"] = logE_full
    graph_ep.const["friction"] = fr_full


def apply_physics_ckpt(graph_ep, path):
    ckpt = torch.load(path, map_location=graph_ep.device, weights_only=False)
    logE = ckpt["logE"].to(graph_ep.device).float()
    friction = ckpt["friction"].to(graph_ep.device).float()
    if logE.dim() == 2 and logE.shape[0] == graph_ep.n_nodes:
        graph_ep.const["logE"] = logE
        if friction.dim() == 1:
            friction = friction.view(-1, 1)
        if friction.shape[0] == graph_ep.n_nodes:
            graph_ep.const["friction"] = friction
        else:
            _pack_physics(graph_ep, logE[: graph_ep.n_obj], friction)
    else:
        if logE.dim() > 1 and logE.shape[0] == graph_ep.n_obj:
            logE = logE.reshape(graph_ep.n_obj, -1)
            if logE.shape[1] == 1:
                logE = logE.reshape(-1)
        _pack_physics(graph_ep, logE, friction)
    print(
        f"Loaded physics: {path}  logE_mean={float(graph_ep.const['logE'][:graph_ep.n_obj].mean()):.4f}  "
        f"friction={float(graph_ep.const['friction'][:graph_ep.n_obj].reshape(-1)[0]):.4f}"
    )
