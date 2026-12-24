"""SelectLAT: the reading of Ribeiro et al. (ICSE 2026).

For every layer, the direction is the first principal component of the hidden-state differences of the fitting pairs,
with the sign chosen so that the correct implementation scores higher in most pairs. The layer whose scores pick the
correct candidate most often on the validation tasks is selected.

The PCA reader below reproduces the PCARepReader of the `repe` library (Zou et al., 2023) that code-repe uses, with
the same float32 torch operations on the CPU, so that directions, signs, and the selected layer match code-repe.
"""
import numpy as np
import torch
from sklearn.decomposition import PCA

from common import aligned_shuffle


def _recenter(x, mean):
    return torch.Tensor(x).cpu() - torch.Tensor(mean).cpu()


def _project(H, direction):
    if not isinstance(H, torch.Tensor):
        H = torch.Tensor(H).cpu()
    direction = torch.Tensor(direction).to(H.device)
    return H.matmul(direction) / torch.norm(direction)


class PCAReader:
    """First principal component per layer, as in repe's PCARepReader(n_components=1)."""

    def fit(self, relative, hidden_layers):
        self.means, self.directions = {}, {}
        for layer in hidden_layers:
            H = relative[layer]
            mean = H.mean(axis=0, keepdims=True)
            self.means[layer] = mean
            X = np.vstack(_recenter(H, mean).cpu())
            self.directions[layer] = PCA(n_components=1, whiten=False).fit(X).components_.astype(np.float32)

    def fit_signs(self, hidden, labels, hidden_layers):
        """+1 if the correct candidate has the highest score in more tasks than it has the lowest, else -1."""
        self.signs = {}
        for layer in hidden_layers:
            proj = _project(_recenter(hidden[layer], self.means[layer]), self.directions[layer][0]).cpu()
            out, start = [], 0
            for ls in labels:
                out.append(list(proj[start:start + len(ls)]))
                start += len(ls)
            frac_min = np.mean([o[ls.index(1)] == min(o) for o, ls in zip(out, labels)])
            frac_max = np.mean([o[ls.index(1)] == max(o) for o, ls in zip(out, labels)])
            sign = np.sign(np.mean(frac_max) - np.mean(frac_min))
            self.signs[layer] = np.array([1.0 if sign == 0 else sign])

    def transform(self, H, layer):
        return _project(_recenter(H, self.means[layer]), self.directions[layer][0]).cpu().numpy()


def _as_lists(recs):
    return ([r["task"] for r in recs], [list(r["implementations"]) for r in recs], [list(r["labels"]) for r in recs])


def _shuffled(targets_list, labels_list):
    """Same per-task shuffle of the candidates as code-repe (seed = task index)."""
    out_t, out_l = [], []
    for i, (t, l) in enumerate(zip(targets_list, labels_list)):
        t, l = aligned_shuffle(t, l, seed=i)
        out_t.append(list(t))
        out_l.append(list(l))
    return out_t, out_l


def fit_reader(cache, fit_recs, tags, hidden_layers):
    tasks, targets, labels = _as_lists(fit_recs)
    targets, labels = _shuffled(targets, labels)
    H = np.concatenate([cache.get_many("raw", task, ts, tags) for task, ts in zip(tasks, targets)])
    H_fit = {layer: H[:, layer, :] for layer in hidden_layers}
    relative = {layer: H_fit[layer][::2] - H_fit[layer][1::2] for layer in hidden_layers}
    reader = PCAReader()
    reader.fit(relative, hidden_layers)
    reader.fit_signs(H_fit, labels, hidden_layers)
    return reader


def _validation_scores(cache, reader, recs, tags, hidden_layers):
    """Per layer: list over tasks of (scores, labels), with candidates in code-repe's shuffled order."""
    tasks, targets, labels = _as_lists(recs)
    targets, labels = _shuffled(targets, labels)
    out = {layer: [] for layer in hidden_layers}
    for task, ts, ls in zip(tasks, targets, labels):
        H = cache.get_many("meta", task, ts, tags)
        for layer in hidden_layers:
            out[layer].append((np.asarray(reader.transform(H[:, layer, :], layer), dtype=np.float64), ls))
    return out


def train_selectlat(cache, tags, fit_recs, val_recs, hidden_layers):
    """Returns the validation-selected layer and the unit signed direction of every layer."""
    reader = fit_reader(cache, fit_recs, tags, hidden_layers)
    val_scored = _validation_scores(cache, reader, val_recs, tags, hidden_layers)

    def val_acc(layer):
        sign = reader.signs[layer]
        return np.mean([ls[int(np.argmin(s) if sign == -1 else np.argmax(s))] == 1 for s, ls in val_scored[layer]])
    layer = max(hidden_layers, key=val_acc)  # first maximum, as in code-repe
    dirs = {}
    for l in hidden_layers:
        d = reader.directions[l][0].astype(np.float64)
        dirs[l] = float(reader.signs[l][0]) * d / np.linalg.norm(d)
    return layer, dirs


def layer_scores(groups, layer, direction):
    """Score of every candidate at one layer. Centering within a task does not change the ranking."""
    return [S[:, layer, :].astype(np.float64) @ direction for S in groups.states]
