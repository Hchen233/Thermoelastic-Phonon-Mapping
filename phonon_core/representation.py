import numpy as np
from sklearn.decomposition import PCA

from .pretraining import infer


def sample_q_segments(data, count, seed):
    rng = np.random.default_rng(seed + 303)
    eligible = np.flatnonzero(data['split'] == 0)
    materials = np.unique(data['material'][eligible])
    chosen = rng.choice(materials, count)
    lookup = {int(m): eligible[data['material'][eligible] == m] for m in materials}
    indices = np.asarray([rng.choice(lookup[int(m)]) for m in chosen])
    return data['curves'][indices]


def reconstruct_segments(model, curves, device, scale):
    shape = curves.shape
    flat = curves.reshape(-1, shape[-1])
    centered = (flat-flat.mean(1, keepdims=True))/scale
    keep = np.ones_like(centered, dtype=np.float32)
    position = np.broadcast_to(np.linspace(-1, 1, shape[-1]), centered.shape)
    x = np.stack([centered, keep, position], axis=1).astype(np.float32)
    return (infer(model, x, device, size=1024)*scale).reshape(shape).astype(np.float32)


def build_representation(model, data, target_curves, seed, device='cpu', scale=50.):
    sampled = sample_q_segments(data, 4096, seed)
    recon = reconstruct_segments(model, sampled, device, scale)
    pca = PCA(n_components=8, svd_solver='randomized', random_state=seed)
    pca.fit(recon.reshape(len(recon), -1))
    target_recon = reconstruct_segments(model, target_curves.reshape(-1, 32, 49), device, scale)
    phi = pca.transform(target_recon.reshape(len(target_recon), -1)).reshape(13, 3, 8).mean(1)
    return phi.astype(np.float64), pca
