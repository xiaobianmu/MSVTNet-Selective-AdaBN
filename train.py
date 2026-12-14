"""Optional two-stage MSVTNet source training for leave-one-subject-out replay."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from model import JointCrossEntoryLoss, make_model
from prepare import DATASETS, load_subject


# Public trial counts let us reproduce the original merge permutations without
# opening the held-out participant's EEG or labels.
COUNTS = {"2a": (576,) * 9, "2b": (720, 680, 720, 740, 740, 720, 720, 760, 720),
          "OpenBMI": (400,) * 54}


def source_split(dataset, subject, labels):
    """Match dpeeg 0.3.6 LOSO-HO even when running just one fold."""
    counts = COUNTS[dataset]
    rng = np.random.RandomState(42)
    # The original experiment used one NumPy stream across all outer folds.
    for held in range(subject):
        rng.permutation(counts[held])  # Discard the target permutation.
        offset = 0
        blocks = []
        for j, size in enumerate(counts):
            if j != held:
                blocks.append(offset + rng.permutation(size))
                offset += size
        order = rng.permutation(np.concatenate(blocks))
    return train_test_split(order, test_size=0.25, random_state=42, stratify=labels[order])


def source_data(directory, dataset, subject):
    """Keep a single copy of the source pool in RAM, ordered by participant."""
    counts = COUNTS[dataset]
    size = sum(counts) - counts[subject - 1]
    x = np.empty((size, 1, DATASETS[dataset][1], 1000), dtype=np.float32)
    y = np.empty(size, dtype=np.int64)
    offset = 0
    for person, count in enumerate(counts, 1):
        if person == subject:
            continue
        trials, labels, sessions = load_subject(directory, dataset, person)
        if len(labels) != count:
            raise ValueError(f"Unexpected trial count for {dataset} S{person:02d}")
        if dataset != "OpenBMI":
            # A single scalar per participant, estimated on session 1 (2a)
            # or sessions 1–3 (2b), then applied to all their sessions.
            ref = trials[sessions < (1 if dataset == "2a" else 3)].astype(np.float64)
            sd = ref.std()
            if sd <= 0:
                raise ValueError(f"Constant source input for S{person:02d}")
            trials = (trials - ref.mean()) / sd
        x[offset:offset + count] = trials
        y[offset:offset + count] = labels
        offset += count
    train, val = source_split(dataset, subject, y)
    return torch.from_numpy(x), torch.from_numpy(y), train, val


def train_fold(dataset, subject, data_dir, device):
    x, y, train, val = source_data(data_dir, dataset, subject)
    # The two BCIC runs shared the original initialization. OpenBMI fold 1
    # began with the original seed and later folds used fold-specific seeds.
    initial = 42 if dataset != "OpenBMI" or subject == 1 else 4200 + subject
    torch.manual_seed(initial)
    model = make_model(dataset).to(device)
    torch.manual_seed(42 if dataset == "OpenBMI" and subject == 1 else 4200 + subject)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    criterion = JointCrossEntoryLoss()
    stage1, validation, stage2 = [
        DataLoader(torch.from_numpy(ids), batch_size=512, shuffle=True)
        for ids in (train, val, np.concatenate([train, val]))
    ]

    @torch.no_grad()
    def monitor(order, size):
        model.eval()
        correct = torch.zeros((), device=device, dtype=torch.long)
        loss = torch.zeros((), device=device)
        for ids in order:
            outputs = model(x[ids].to(device))
            target = y[ids].to(device)
            correct += (outputs[0].argmax(1) == target).sum()
            loss += criterion(outputs, target) * len(ids)
        return correct.item() / size, (loss / size).item()

    best_acc, minimum_error, patience = -1.0, float("inf"), 0
    for stage, batches, limit in [(1, stage1, 500), (2, stage2, 200)]:
        for epoch in range(1, limit + 1):
            model.train()
            for ids in batches:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x[ids].to(device)), y[ids].to(device))
                loss.backward()
                optimizer.step()
            # Preserve the original shuffled monitoring order, including the
            # sampler draws on epochs that do not require a training loss.
            train_order = list(batches)
            acc, val_loss = monitor(validation, len(val))
            if not np.isfinite(val_loss):
                raise FloatingPointError("Non-finite source validation loss")
            if epoch == 1 or epoch % 10 == 0:
                print(f"S{subject:02d} stage {stage} epoch {epoch} monitor loss {val_loss:.5f}")
            if stage == 2:
                # Former validation trials now also contribute gradients.
                if val_loss < threshold:
                    break
                continue
            if acc >= best_acc:  # Keep the later checkpoint on ties.
                best_acc = acc
                _, threshold = monitor(train_order, len(train))
                best = deepcopy((model.state_dict(), optimizer.state_dict()))
            # dpeeg NoDecrease(40) counts an improvement as epoch one.
            error = 1 - acc
            if 0 < error <= (1 - 1e-6) * minimum_error:
                minimum_error, patience = error, 1
            else:
                patience += 1
            if patience >= 40:
                break
        if stage == 1:
            model.load_state_dict(best[0])
            optimizer.load_state_dict(best[1])
    return model.state_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--subject", type=int, help="Held-out participant, one-based (default: all)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    subjects = range(1, DATASETS[args.dataset][0] + 1)
    if args.subject is not None:
        if args.subject not in subjects:
            parser.error("Subject outside the dataset's range")
        subjects = [args.subject]
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for subject in subjects:
        path = args.checkpoint_dir / args.dataset / f"S{subject:02d}" / "stage2_final.pt"
        if path.exists():
            print(f"Skipping existing checkpoint {path}")
            continue
        state = train_fold(args.dataset, subject, args.data_dir, args.device)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp.pt")
        torch.save(state, temp)
        temp.replace(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
