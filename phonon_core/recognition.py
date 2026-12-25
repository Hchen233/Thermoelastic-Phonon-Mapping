import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .models import mlp_mapper


def trajectory_descriptor(curves, design_pinv):
    coeff = np.einsum('kp,npc->nkc', design_pinv, np.log(np.maximum(curves, 1e-8)))
    return coeff.transpose(0, 2, 1).reshape(len(curves), -1)


def training_samples(data, seed):
    rng = np.random.default_rng(seed)
    clean = data['clean_curves']
    rows = []
    for _ in range(100):
        common = rng.normal(0., .012, (13, 1, 3))
        point = rng.normal(0., .003, clean.shape)
        rows.append(clean*np.maximum(1.+common+point, .2))
    return np.concatenate(rows), np.tile(np.arange(13), 100)


def nt_xent(emb, group, temperature=.2):
    emb = torch.nn.functional.normalize(emb, dim=1)
    sim = emb @ emb.t()/temperature
    eye = torch.eye(len(emb), dtype=torch.bool, device=emb.device)
    pos = (group[:, None] == group[None, :]) & ~eye
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim-torch.logsumexp(sim, dim=1, keepdim=True)
    denom = pos.sum(1)
    valid = denom > 0
    return -(log_prob*pos).sum(1)[valid].div(denom[valid]).mean()


def fit_mapper(x, labels, targets, seed, epochs=1200):
    torch.manual_seed(seed)
    model = mlp_mapper()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(targets[labels], dtype=torch.float32)
    gt = torch.tensor(labels, dtype=torch.long)
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(xt)
        (torch.nn.functional.mse_loss(pred, yt)+nt_xent(pred, gt)).backward()
        opt.step()
    model.eval()
    return model


def derangement(seed):
    rng = np.random.default_rng(seed+5000)
    while True:
        perm = rng.permutation(13)
        if np.all(perm != np.arange(13)):
            return perm


def scaler_parameters(data, x, phi):
    clean_x = trajectory_descriptor(data['clean_curves'], data['design_pinv'])
    sx = StandardScaler().fit(np.concatenate([clean_x, x]))
    sy = StandardScaler().fit(phi)
    return sx, sy


def to_numpy(value):
    return value.cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def predict(model, x):
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).numpy()


def pt_distance(data, x, dynamic_weight):
    clean_x = trajectory_descriptor(data['clean_curves'], data['design_pinv'])
    mean, scale = data['trajectory_mean'], data['trajectory_scale']
    query, reference = (x-mean)/scale, (clean_x-mean)/scale
    weights = np.tile([1., dynamic_weight, dynamic_weight, dynamic_weight], 3)
    return (((query[:, None]-reference[None])**2)*weights).sum(2)/weights.sum()


def phonon_distance(model, saved, x):
    query = (x-to_numpy(saved['sx_mean']))/to_numpy(saved['sx_scale'])
    phi = (to_numpy(saved['phi'])-to_numpy(saved['sy_mean']))/to_numpy(saved['sy_scale'])
    z = predict(model, query)
    return ((z[:, None]-phi[None])**2).mean(2)


def accuracy(labels, score):
    return float((score.argmin(1) == labels).mean()*100)


def evaluate_mapper(model, saved, data):
    curves, labels = training_samples(data, saved['seed'])
    train_x = trajectory_descriptor(curves, data['design_pinv'])
    section_x = trajectory_descriptor(data['section_curves'], data['design_pinv'])
    result, predictions = {}, {}
    for name, x, truth, mask in [
        ('optimization_train', train_x, labels, np.ones(1300, bool)),
        ('calibration', section_x, data['section_labels'], data['calibration_mask']),
        ('test', section_x, data['section_labels'], data['test_mask'])]:
        dx = pt_distance(data, x, saved['dynamic_weight'])
        dp = phonon_distance(model, saved, x)
        fused = dx+saved['output_weight']*dp
        pred = fused.argmin(1)
        result[name] = {'n_samples': int(mask.sum()),
                        'no_phonon_accuracy_percent': accuracy(truth[mask], dx[mask]),
                        'phonon_accuracy_percent': accuracy(truth[mask], fused[mask]),
                        'phonon_branch_accuracy_percent': accuracy(truth[mask], dp[mask]),
                        'n_correct': int((pred[mask] == truth[mask]).sum()),
                        'per_class_accuracy_percent': {str(c): float((pred[mask & (truth == i)] == i).mean()*100) for i, c in enumerate(data['classes'])}}
        result[name]['gain_pp'] = result[name]['phonon_accuracy_percent']-result[name]['no_phonon_accuracy_percent']
        predictions[name+'_labels'] = truth[mask]
        predictions[name+'_predictions'] = pred[mask]
    return result, predictions


def mapper_checkpoint(model, sx, sy, phi, seed, dw, ow):
    return {'state_dict': model.state_dict(), 'seed': seed, 'epochs': 1200,
            'sx_mean': torch.from_numpy(sx.mean_), 'sx_scale': torch.from_numpy(sx.scale_),
            'sy_mean': torch.from_numpy(sy.mean_), 'sy_scale': torch.from_numpy(sy.scale_),
            'phi': torch.from_numpy(phi), 'dynamic_weight': dw, 'output_weight': ow}
