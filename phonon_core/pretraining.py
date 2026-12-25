"""Original q reconstruction objective and material-disjoint evaluation."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .models import QResidualNet


def load_arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def batch_from_curves(curves, rng, cfg, all_visible_probability=0.2):
    n, q = curves.shape
    low, high = cfg['training']['gap_range']
    widths = rng.integers(max(1, int(q*low)), int(q*high)+1, size=n)
    widths[rng.random(n) < all_visible_probability] = 0
    start = (rng.random(n)*(q-widths+1)).astype(int)
    keep = ~((np.arange(q)[None] >= start[:, None]) &
             (np.arange(q)[None] < (start+widths)[:, None]))
    lo, hi = cfg['training']['noise_range_cm1']
    sigma = rng.uniform(lo, hi, (n, 1))
    noisy = curves + rng.normal(size=curves.shape)*sigma
    anchor = (noisy*keep).sum(1)/keep.sum(1)
    scale = cfg['frequency_scale_cm1']
    visible = ((noisy-anchor[:, None])/scale)*keep
    position = np.broadcast_to(np.linspace(-1, 1, q), curves.shape)
    x = np.stack([visible, keep, position], axis=1).astype(np.float32)
    target = ((curves-anchor[:, None])/scale).astype(np.float32)
    return x, target, keep, anchor


def select_curves(data, split, count, rng):
    eligible = np.flatnonzero(data['split'] == split)
    materials = np.unique(data['material'][eligible])
    chosen_materials = rng.choice(materials, count)
    lookup = {int(m): eligible[data['material'][eligible] == m] for m in materials}
    segment = np.asarray([rng.choice(lookup[int(m)]) for m in chosen_materials])
    rank = rng.integers(0, data['curves'].shape[1], count)
    return data['curves'][segment, rank], chosen_materials, segment, rank


def infer(model, x, device='cpu', size=512):
    model.eval()
    with torch.no_grad():
        return np.concatenate([
            model(torch.from_numpy(x[i:i+size]).to(device)).cpu().numpy()
            for i in range(0, len(x), size)])


def interpolate_input(x):
    result = np.empty((len(x), x.shape[-1]), np.float32)
    grid = np.arange(x.shape[-1])
    for i in range(len(x)):
        keep = x[i, 1] > 0.5
        result[i] = np.interp(grid, grid[keep], x[i, 0, keep])
    return result


def rmse(pred, target, mask, scale):
    return float(np.sqrt(np.sum((pred-target)**2*mask)/np.sum(mask))*scale)


def evaluate_q(model, cfg, data, device='cpu'):
    result = {}
    for split, name in enumerate(['train', 'validation', 'test']):
        rng = np.random.default_rng(71913 if split == 1 else 91123)
        count = cfg['training']['validation_curves'] if split == 1 else cfg['training']['test_curves']
        curves, mats, _, _ = select_curves(data, split, count, rng)
        x, y, keep, _ = batch_from_curves(curves, rng, cfg, all_visible_probability=0)
        scale = cfg['frequency_scale_cm1']
        result[name] = {'n_curves': count, 'sampled_materials': len(np.unique(mats)),
                        'network_rmse_cm1': rmse(infer(model, x, device), y, ~keep, scale),
                        'interpolation_rmse_cm1': rmse(interpolate_input(x), y, ~keep, scale)}
    return result


def train_q(cfg, data, seed, device, out):
    """Same AdamW, loss, sampler and validation selection as the saved q models."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = QResidualNet(cfg['training']['hidden']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['training']['learning_rate'], weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    val_rng = np.random.default_rng(71913)
    vcurves, _, _, _ = select_curves(data, 1, cfg['training']['validation_curves'], val_rng)
    vx, vy, vkeep, _ = batch_from_curves(vcurves, val_rng, cfg, all_visible_probability=0)
    scale = cfg['frequency_scale_cm1']
    material_set = np.unique(data['material'][data['split'] == 0])
    lookup = {int(m): np.flatnonzero((data['material'] == m) & (data['split'] == 0)) for m in material_set}
    best, best_step, history = float('inf'), None, []
    for step in range(1, cfg['training']['steps']+1):
        count = cfg['training']['batch_size']
        mat = rng.choice(material_set, count)
        seg = np.asarray([rng.choice(lookup[int(m)]) for m in mat])
        rank = rng.integers(0, data['curves'].shape[1], count)
        x, y, keep, _ = batch_from_curves(data['curves'][seg, rank], rng, cfg)
        tx, ty = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
        weights = torch.from_numpy(np.where(keep, .2, 1.).astype(np.float32)).to(device)
        model.train()
        pred = model(tx)
        value = ((pred-ty).square()*weights).sum()/weights.sum()
        slope = ((pred[:, 1:]-pred[:, :-1])-(ty[:, 1:]-ty[:, :-1])).square().mean()
        loss = value + cfg['training']['slope_loss']*slope
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        if step == 1 or step % cfg['training']['validation_every'] == 0:
            val = rmse(infer(model, vx, device), vy, ~vkeep, scale)
            entry = {'step': step, 'training_loss': float(loss.detach()), 'validation_masked_rmse_cm1': val}
            history.append(entry)
            print(json.dumps({'seed': seed, **entry}), flush=True)
            if val < best:
                best, best_step = val, step
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': {k: v.cpu() for k, v in best_state.items()}, 'config': cfg,
                'seed': seed, 'best_step': best_step, 'history': history}, out/f'q_seed_{seed}.pt')
    report = evaluate_q(model, cfg, data, device)
    (out/f'q_metrics_{seed}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return model
