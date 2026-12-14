"""Evaluate one checkpoint per held-out subject on chronologically ordered trials."""
import argparse
from pathlib import Path

import numpy as np
import torch

from adabn import DEPTHS, OnlineAdaBN, frozen_state, offline_session
from model import make_model
from prepare import DATASETS, load_subject


def prefix_zscore(x):
    """BCIC only. Standardize trial t using the scalar moments of trials 1..t."""
    out = np.empty_like(x, dtype=np.float32)
    mean = var = 0.0
    for t, trial in enumerate(x, 1):
        a = trial.astype(np.float64, copy=False)
        delta = a.mean() - mean
        var += (a.var() - var) / t + ((t - 1) / (t * t)) * delta**2
        mean += delta / t
        if not np.isfinite(var) or var <= 0:
            raise ValueError("Invalid running input variance")
        out[t - 1] = (a - mean) / np.sqrt(var)
    return out


def inputs(x, session, dataset, protocol):
    if dataset == "OpenBMI":
        return x
    if protocol == "offline":
        # Offline only. Use the original participant-level BCIC normalization.
        ref = x[session < (1 if dataset == "2a" else 3)].astype(np.float64)
        return ((x.astype(np.float64) - ref.mean()) / ref.std()).astype(np.float32)
    out = np.empty_like(x)
    for s in np.unique(session):
        mask = session == s
        out[mask] = prefix_zscore(x[mask])
    return out


@torch.inference_mode()
def predict(net, x, session, depth="l3", prior=16, protocol="online", cuda_graph=False):
    """No labels. Both readouts use the same features on each forward pass."""
    net.eval().requires_grad_(False)
    if protocol not in ("online", "offline") or len(x) != len(session) or np.any(np.diff(session) < 0):
        raise ValueError("Expected a valid protocol and chronological sessions")
    device = next(net.parameters()).device
    rows = []
    with frozen_state(net, depth):
        if protocol == "online":
            decoder = OnlineAdaBN(net, depth=depth, prior=prior, cuda_graph=cuda_graph)
        for s in np.unique(session):
            seq = torch.as_tensor(x[session == s], device=device, dtype=torch.float32)
            if protocol == "online":
                decoder.reset()
                rows.extend(torch.stack(decoder.step(trial), dim=1) for trial in seq.split(1))
            else:
                rows.append(torch.stack(offline_session(net, seq, depth), dim=1))
    probs = torch.cat(rows).cpu().numpy()
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=-1), 1.0):
        raise ValueError("Invalid predicted probabilities")
    return {"main": probs[:, 0], "five": probs[:, 1]}


def score(y, p):
    """Accuracy (%), Cohen's kappa and mean negative log-likelihood (nats)."""
    decision = p.argmax(axis=1)
    acc = np.mean(decision == y)
    k = p.shape[1]
    chance = np.bincount(y, minlength=k) @ np.bincount(decision, minlength=k) / len(y)**2
    nll = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-32)).mean()
    return np.array([100 * acc, (acc - chance) / (1 - chance), nll])


def summarize(dataset, scores):
    for name, values in scores.items():
        acc, kappa, nll = np.mean(values, axis=0)
        print(f"Mean {name:14s} ACC {acc:7.3f}%   kappa {kappa:.4f}   NLL {nll:.4f}")
    # Use the study's dataset order and participant bootstrap draws.
    rng = np.random.default_rng(24121)
    for ds, (n, _, _) in DATASETS.items():
        draws = rng.integers(n, size=(50000, n))
        if ds == dataset:
            break
    for ref in ("frozen/main", "frozen/five", "l3/main", "all/five"):
        if "l3/five" in scores and ref in scores:
            diff = np.asarray(scores["l3/five"])[:, 0] - np.asarray(scores[ref])[:, 0]
            lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
            print(f"L3/five vs {ref:12s} {diff.mean():+.3f} pp   paired 95% CI [{lo:+.3f}, {hi:+.3f}]")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--subject", type=int, help="One held-out subject (default: all)")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--protocol", choices=("online", "offline"), default="online")
    p.add_argument("--prior", type=int, choices=(16, 64), help="Online only (default: 16)")
    p.add_argument("--depths", choices=DEPTHS, nargs="+", help="Default: frozen l3 all")
    p.add_argument("--cuda-graph", action="store_true", help="Capture online updates on CUDA")
    args = p.parse_args()
    if args.protocol == "offline" and (args.prior is not None or args.cuda_graph):
        p.error("Offline uses full-session statistics without a prior or CUDA graph")
    if args.cuda_graph and torch.device(args.device).type != "cuda":
        p.error("--cuda-graph requires CUDA")
    depths = list(dict.fromkeys(args.depths or ["frozen", "l3", "all"]))
    if args.protocol == "online" and set(depths) - {"frozen", "l3", "all"}:
        p.error("l1, l2 and l12 belong to the offline localization analysis")
    subjects = range(1, DATASETS[args.dataset][0] + 1)
    if args.subject is not None:
        if args.subject not in subjects:
            p.error("Subject outside the dataset's range")
        subjects = [args.subject]

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    net = make_model(args.dataset).to(args.device).eval().requires_grad_(False)
    scores = {}
    prior = args.prior or 16
    print(args.dataset, args.protocol, "prior", prior if args.protocol == "online" else 0)
    for s in subjects:
        path = args.checkpoint_dir / args.dataset / f"S{s:02d}" / "stage2_final.pt"
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        raw, y, sessions = load_subject(args.data_dir, args.dataset, s)
        x = inputs(raw, sessions, args.dataset, args.protocol)
        for depth in depths:
            probs = predict(net, x, sessions, depth, prior, args.protocol, args.cuda_graph)
            for head, prob in probs.items():
                name = f"{depth}/{head}"
                result = score(y, prob)
                scores.setdefault(name, []).append(result)
                acc, kappa, nll = result
                print(f"S{s:02d}  {name:14s} ACC {acc:7.3f}%   kappa {kappa:.4f}   NLL {nll:.4f}")
    if args.subject is None:
        summarize(args.dataset, scores)


if __name__ == "__main__":
    main()
