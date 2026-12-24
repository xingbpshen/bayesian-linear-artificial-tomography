"""Top-1 accuracy, NLL, and the selective-prediction metrics of RQ4 (AURC and coverage at 30% risk)."""
import numpy as np


def confidences(outputs, probabilistic):
    """Top-1 probability, or for score-based readings (SelectLAT) the margin between the two highest scores."""
    top = [int(np.argmax(o)) for o in outputs]
    if probabilistic:
        return np.array([o[i] for o, i in zip(outputs, top)])
    return np.array([np.sort(o)[-1] - np.sort(o)[-2] for o in outputs])


def risk_curve(outputs, labels_list, probabilistic):
    """Error rate among the m most confident tasks, for m = 1, ..., |T|."""
    top = [int(np.argmax(o)) for o in outputs]
    correct = np.array([ls[i] == 1 for i, ls in zip(top, labels_list)], dtype=float)
    order = np.argsort(-confidences(outputs, probabilistic), kind="stable")
    errors = 1.0 - correct[order]
    return np.cumsum(errors) / np.arange(1, len(errors) + 1)


def metrics(outputs, labels_list, probabilistic):
    top = [int(np.argmax(o)) for o in outputs]
    correct = np.array([ls[i] == 1 for i, ls in zip(top, labels_list)], dtype=float)
    m = {"acc": float(correct.mean())}
    risk = risk_curve(outputs, labels_list, probabilistic)
    m["aurc"] = float(np.mean(risk))
    # Largest coverage whose kept tasks have an error rate of at most 30%, read off the test curve.
    ok = np.nonzero(risk <= 0.30)[0]
    m["cov30"] = float((ok.max() + 1) / len(risk)) if len(ok) else 0.0
    if probabilistic:
        m["nll"] = float(np.mean([-np.log(max(o[ls.index(1)], 1e-12)) for o, ls in zip(outputs, labels_list)]))
    return m
