import os
import numpy as np

def load_preprocessed_episode(episode_path):
    data = np.load(os.path.join(episode_path, 'data.npz'))
    indices = np.load(os.path.join(episode_path, 'indices.npz'))
    return {
        'pos_sampled': data['pos_sampled'],
        'eef_pos': data['eef_pos'],
        'logE_smoothed': data['logE_smoothed'],
        'friction': data['friction'],
        'Rr': data['Rr'],
        'Rs': data['Rs'],
        'fps_idx_down': indices['fps_idx_down'],
        'fps_idx_1': indices['fps_idx_1'],
        'fps_idx_2': indices['fps_idx_2'],
        'fps_idx': indices['fps_idx'],
    }
