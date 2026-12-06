import numpy as np
from scipy.spatial import cKDTree

def construct_edges(positions, adj_thresh, topk, tool_num=0):
    N = len(positions)
    obj_num = N - tool_num

    diff = positions[:, None, :] - positions[None, :, :]
    dis = np.sum(diff ** 2, axis=-1)

    threshold = adj_thresh ** 2

    adj_matrix = ((dis - threshold) < 0).astype(float)

    np.fill_diagonal(adj_matrix, 0)

    if tool_num > 0:
        adj_matrix[-tool_num:, -tool_num:] = 0

    if tool_num > 0:
        dis_obj = dis[:obj_num, :obj_num].copy()
        np.fill_diagonal(dis_obj, np.inf)
        for i in range(obj_num):
            if adj_matrix[i, :obj_num].sum() > topk:
                idx = np.argsort(dis_obj[i])[:topk]
                new_row = np.zeros(obj_num)
                new_row[idx] = 1
                adj_matrix[i, :obj_num] = adj_matrix[i, :obj_num] * new_row
    else:
        dis_obj = dis.copy()
        np.fill_diagonal(dis_obj, np.inf)
        for i in range(N):
            if adj_matrix[i].sum() > topk:
                idx = np.argsort(dis_obj[i])[:topk]
                new_row = np.zeros(N)
                new_row[idx] = 1
                adj_matrix[i] = adj_matrix[i] * new_row

    rels = np.array(np.where(adj_matrix > 0)).T
    n_rel = len(rels)

    Rr = np.zeros((n_rel, N), dtype=np.float32)
    Rs = np.zeros((n_rel, N), dtype=np.float32)

    for idx, (i, j) in enumerate(rels):
        Rr[idx, i] = 1
        Rs[idx, j] = 1

    return Rr, Rs, rels
