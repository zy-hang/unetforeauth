"""Per-subject operating points, cross-fitted thresholds and paired statistics."""

import numpy as np
from scipy.stats import wilcoxon


def scores(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("scores must be a non-empty, finite 1-D array")
    return x


def decisions(genuine, impostor, tau):
    # Paper Eq. 10: a score equal to the threshold is rejected, not accepted.
    g, i = scores(genuine), scores(impostor)
    tp = int((g < tau).sum())
    fp = int((i < tau).sum())
    fn = len(g) - tp
    tn = len(i) - fp
    return {
        "far": fp / len(i),
        "frr": fn / len(g),
        "accuracy": (tp + tn) / (len(g) + len(i)),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def operating_point(genuine, impostor):
    """Enumerate achievable thresholds with tied scores moved as one group.

    For finite data exact equality can be impossible. Select the smallest
    |FAR-FRR|, breaking ties toward lower FAR. EER is the mean of the two
    rates there (discrete approximation, no interpolation). Return tau as
    well as EER: the two quantities do not even have the same units.
    """
    g, i = np.sort(scores(genuine)), np.sort(scores(impostor))
    unique = np.union1d(g, i)
    cut = np.r_[unique[0], np.nextafter(unique, np.inf)]
    far = np.searchsorted(i, cut) / len(i)
    frr = 1 - np.searchsorted(g, cut) / len(g)
    j = np.lexsort((far, np.round(abs(far - frr), 14)))[0]
    return float(cut[j]), float(0.5 * (far[j] + frr[j]))


def evaluate(genuine, impostor, heldout_legit, folds=5, seed=42, quantile=0.95):
    """Report offline operating points and held-out calibration separately.

    1) Fold-specific EER operating points are *descriptive/offline*.
    2) Fit tau on K-1 folds; apply to the remaining fold, then join decisions.
    3) A separate enrollment-only quantile has never seen an impostor score.
    Threshold sensitivity is descriptive around the mean of within-fold taus.
    """
    g, i, v = map(scores, (genuine, impostor, heldout_legit))
    if folds < 2 or min(len(g), len(i)) < folds or not 0 < quantile < 1:
        raise ValueError("invalid folds or genuine calibration quantile")
    rng = np.random.default_rng(seed)
    gs = np.array_split(rng.permutation(len(g)), folds)
    ins = np.array_split(rng.permutation(len(i)), folds)
    fold_results = []
    cross = []
    for k, (a, b) in enumerate(zip(gs, ins)):
        tau, eer = operating_point(g[a], i[b])
        d = decisions(g[a], i[b], tau)
        left_g = np.concatenate([x for j, x in enumerate(gs) if j != k])
        left_i = np.concatenate([x for j, x in enumerate(ins) if j != k])
        tau_other, _ = operating_point(g[left_g], i[left_i])
        cross.append(decisions(g[a], i[b], tau_other))
        fold_results.append(dict(fold=k, tau=tau, eer=eer, crossfit_tau=tau_other, **d))
    base = float(np.mean([row["tau"] for row in fold_results]))
    legit = float(np.quantile(v, quantile))
    totals = {key: sum(row[key] for row in cross) for key in ("tp", "tn", "fp", "fn")}
    tp, tn, fp, fn = (totals[key] for key in ("tp", "tn", "fp", "fn"))
    return {
        "offline_folds": fold_results,
        "offline": {
            key: float(np.mean([r[key] for r in fold_results]))
            for key in ("eer", "frr", "far", "accuracy", "f1")
        },
        "tau_base": base,
        "crossfit": dict(
            totals,
            far=fp / (fp + tn),
            frr=fn / (tp + fn),
            accuracy=(tp + tn) / (len(g) + len(i)),
            f1=2 * tp / (2 * tp + fp + fn),
        ),
        "sensitivity": {
            str(s): decisions(g, i, s * base) for s in (0.9, 0.95, 1.0, 1.05, 1.1)
        },
        "legitimate_only": dict(tau=legit, quantile=quantile, **decisions(g, i, legit)),
        "legitimate_mean": dict(
            tau=float(v.mean()), **decisions(g, i, float(v.mean()))
        ),
    }


def compare_paired(reference, alternatives):
    """Maps {subject: EER fraction}; same subjects and a declared family only.
    CALL is descriptive in Sec. VI-F; exclude it from the family at the caller.
    """
    if len(reference) < 2 or not alternatives:
        raise ValueError(
            "need matched results for at least two users and one alternative"
        )
    ids = sorted(reference)
    result = {}
    for name, vals in alternatives.items():
        if name.lower() == "call" or set(vals) != set(ids):
            raise ValueError(
                "CALL is descriptive only; paired methods require identical IDs"
            )
        delta = scores([reference[k] for k in ids]) - scores([vals[k] for k in ids])
        delta = np.round(delta, 12)
        p = (
            1.0
            if np.all(delta == 0)
            else float(wilcoxon(delta, alternative="two-sided").pvalue)
        )
        result[name] = {
            "p_raw": p,
            "n_users": len(ids),
            "mean_delta_eer": float(delta.mean()),
        }
    ordered = sorted(result, key=lambda n: result[n]["p_raw"])
    prev = 0.0
    for j, name in enumerate(ordered):
        prev = min(1.0, max(prev, (len(ordered) - j) * result[name]["p_raw"]))
        result[name]["p_holm"] = prev
    return result
