"""Prepare chronological, cue-locked MI trials from local BNCI or OpenBMI MAT files.

The BCIC recordings remain in microvolts. Source scaling and streaming
prefix scaling belong to their respective training and evaluation paths.
OpenBMI replay starts after run-level resampling and epoch-level filtering.
"""
import argparse
from pathlib import Path

import numpy as np

# Participants, EEG channels, classes.
DATASETS = {"2a": (9, 22, 4), "2b": (9, 3, 2), "OpenBMI": (54, 20, 2)}
OPENBMI_CHANNELS = (
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz",
    "C2", "C4", "C6", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
)


def _locate(directory, filename):
    matches = list(Path(directory).rglob(filename))
    if len(matches) != 1:
        raise ValueError(f"Expected one {filename} under {directory}, found {len(matches)}")
    return matches[0]


def _epochs(signal, starts):
    """Cut [0, 4 s) windows at 250 Hz from a channels-by-time signal."""
    if (not len(starts) or np.any(np.diff(starts) <= 0)
            or starts[0] < 0 or starts[-1] + 1000 > signal.shape[1]):
        raise ValueError("Invalid cue offsets or incomplete epochs")
    return np.stack([signal[:, i:i + 1000] for i in starts])


def _bcic(raw_dir, dataset, subject):
    from scipy.io import loadmat

    # BNCI 001-2014 and 004-2014 store one-based trial starts, before the cue.
    prefix, cue = ("A", 500) if dataset == "2a" else ("B", 750)
    channels = DATASETS[dataset][1]
    session = 0
    for split in ("T", "E"):
        path = _locate(raw_dir, f"{prefix}{subject:02d}{split}.mat")
        runs = loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
        for run in np.atleast_1d(runs):
            starts = np.asarray(run.trial, dtype=np.int64).reshape(-1)
            if not len(starts):  # Skip resting/calibration runs.
                continue
            if run.fs != 250 or run.X.shape[1] != channels + 3:
                raise ValueError(f"Unexpected sampling rate or channels in {path}")
            # Exclude the final three EOG channels. Retain artifact-marked trials.
            x = _epochs(run.X[:, :channels].T, starts - 1 + cue)
            y = np.asarray(run.y, dtype=np.int64).reshape(-1) - 1
            yield x.astype(np.float32), y, session
            if dataset == "2b":  # Each labeled record is a separate session.
                session += 1
        if dataset == "2a":
            session += 1


def _openbmi_run(path, key):
    import mne
    from scipy.io import loadmat
    from scipy.signal import butter, filtfilt

    run = loadmat(path, variable_names=[key], simplify_cells=True)[key]
    if run["fs"] != 1000 or dict(run["class"]) != {"1": "right", "2": "left"}:
        raise ValueError(f"Unexpected OpenBMI recording or class order in {path}")
    picks = [list(run["chan"]).index(name) for name in OPENBMI_CHANNELS]
    # Use the original Lee2019_MI trigger convention. Preserve the discrete
    # trigger channel through MNE resampling instead of rounding cue indices.
    samples = np.empty((len(picks) + 1, len(run["x"])), dtype=np.float64)
    samples[:-1] = run["x"][:, picks].T * 1e-6
    samples[-1] = 0
    samples[-1, run["t"]] = run["y_dec"]
    y = np.asarray(run["y_dec"], dtype=np.int64) - 1  # right=0, left=1
    del run
    info = mne.create_info([*OPENBMI_CHANNELS, "STI 014"], 1000, ["eeg"] * len(picks) + ["stim"])
    raw = mne.io.RawArray(samples, info, verbose=False)
    raw.resample(250, npad="auto", window="boxcar", pad="reflect_limited", verbose=False)
    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    if len(y) != 100 or not np.array_equal(events[:, 2] - 1, y):
        raise ValueError(f"Lost or reordered MI cues in {path}")
    x = _epochs(raw.get_data(picks="eeg"), events[:, 0]) * 1e6
    b, a = butter(5, [4, 30], fs=250, btype="bandpass")
    return filtfilt(b, a, x, axis=-1).astype(np.float32), y


def _openbmi(raw_dir, subject):
    for session in range(2):
        path = _locate(raw_dir, f"sess{session + 1:02d}_subj{subject:02d}_EEG_MI.mat")
        for key in ("EEG_MI_train", "EEG_MI_test"):
            x, y = _openbmi_run(path, key)
            yield x, y, session


def _validate(dataset, x, y, session):
    _, channels, classes = DATASETS[dataset]
    if (x.dtype != np.float32 or x.shape != (len(y), 1, channels, 1000)
            or y.shape != (len(y),) or session.shape != y.shape
            or session.dtype != np.int64 or y.dtype != np.int64
            or not np.isfinite(x).all() or not np.array_equal(np.unique(y), np.arange(classes))):
        raise ValueError(f"Invalid trial arrays for {dataset}")
    count = {"2a": 2, "2b": 5, "OpenBMI": 2}[dataset]
    if np.any(np.diff(session) < 0) or not np.array_equal(np.unique(session), np.arange(count)):
        raise ValueError(f"Invalid sessions for {dataset}")
    allowed = {"2a": [288], "2b": [120, 140, 160], "OpenBMI": [200]}
    if not np.isin(np.bincount(session), allowed[dataset]).all():
        raise ValueError(f"Unexpected trial counts for {dataset}")
    return x, y, session


def prepare_subject(raw_dir, dataset, subject):
    records = _openbmi(raw_dir, subject) if dataset == "OpenBMI" else _bcic(raw_dir, dataset, subject)
    blocks, labels, sessions = zip(*records)
    x = np.concatenate(blocks)[:, None, :, :]
    y = np.concatenate(labels)
    session = np.repeat(np.asarray(sessions, dtype=np.int64), [len(v) for v in labels])
    return _validate(dataset, x, y, session)


def load_subject(data_dir, dataset, subject):
    """Return x [trials, 1, channels, 1000], y and zero-based session IDs."""
    with np.load(Path(data_dir) / dataset / f"S{subject:02d}.npz", allow_pickle=False) as src:
        return _validate(dataset, src["x"], src["y"], src["session"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--subject", type=int, help="One-based participant number (default: all)")
    args = parser.parse_args()
    subjects = range(1, DATASETS[args.dataset][0] + 1)
    if args.subject is not None:
        if args.subject not in subjects:
            parser.error("Subject outside the dataset's range")
        subjects = [args.subject]
    dest = args.data_dir / args.dataset
    dest.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        path = dest / f"S{subject:02d}.npz"
        if path.exists():
            load_subject(args.data_dir, args.dataset, subject)
            print(f"Already prepared: {path}")
            continue
        x, y, session = prepare_subject(args.raw_dir, args.dataset, subject)
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, x=x, y=y, session=session)
        temp.replace(path)
        print(path, x.shape, "trials per session", np.bincount(session).tolist())


if __name__ == "__main__":
    main()
