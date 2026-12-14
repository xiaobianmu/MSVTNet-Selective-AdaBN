# MSVTNet-Selective-AdaBN

Core implementation for *Selective Online Batch Normalization and Multiscale Probability Pooling for Cross-Subject Motor Imagery EEG Decoding*.

A single frozen MSVTNet checkpoint processes each completed EEG trial. The decoder updates the last convolutional batch normalization layer (L3) in each of the four temporal branches. It averages the main and four auxiliary class-probability vectors from that same forward pass. Adaptation uses no target labels, gradients, or additional learned parameters.

## Main results

We evaluated 72 leave-one-subject-out folds by replaying each participant's trials in acquisition order. Within each fold, both methods used the same MSVTNet checkpoint and identical streaming inputs. The baseline used frozen batch normalization (BN) statistics and the main head. The proposed method updated only L3 statistics with a source prior of 16 trials and averaged all five heads in one forward pass.

| Dataset (folds) | Frozen main ACC | L3 + five heads ACC | Gain in pp [95% CI] | Cohen's κ | NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| BCIC-IV-2a (9) | 64.564% | **70.718%** | +6.154 [2.296, 11.400] | 0.5275 → 0.6096 | 1.3744 → 0.7919 |
| BCIC-IV-2b (9) | 74.782% | **79.804%** | +5.022 [2.367, 7.933] | 0.4956 → 0.5961 | 0.6780 → 0.4359 |
| OpenBMI (54) | 77.856% | **80.537%** | +2.681 [1.875, 3.574] | 0.5571 → 0.6107 | 0.4842 → 0.4194 |

Each participant contributed equally to the dataset mean. Accuracy gains are paired differences in percentage points (pp), with 95% bootstrap confidence intervals from 50,000 participant resamples. Arrows show the change from baseline to the proposed method. Lower negative log-likelihood (NLL) is better.

## Files

| File | Purpose |
| --- | --- |
| [adabn.py](adabn.py) | Session reset, online moment updates, layer selection, probability pooling and offline depth controls |
| [model.py](model.py) | MSVTNet architecture, original joint loss and study configuration |
| [prepare.py](prepare.py) | Local MI recordings to chronological subject arrays |
| [train.py](train.py) | Optional two-stage source training for each held-out participant |
| [evaluate.py](evaluate.py) | Matched replay, participant metrics and paired confidence intervals |

## Setup

Use Python 3.11. Install a [PyTorch build](https://pytorch.org/get-started/locally/) compatible with your hardware, then install the remaining dependencies. The study used PyTorch 2.8.0 with CUDA 12.9. CPU execution is supported for functional checks. The original OpenBMI preprocessing used MNE 1.4.2. The same first-participant arrays were obtained with MNE 1.13.2.

```bash
python -m pip install -r requirements.txt
```

## Local inputs

Obtain the files from the dataset providers under their respective terms. The scripts do not download data. Each raw directory can contain subdirectories. Keep one copy of each required file.

| Dataset argument | Files | Class order from index 0 |
| --- | --- | --- |
| `2a` | [BNCI 001-2014](https://lampx.tugraz.at/~bci/database/001-2014/) MAT pairs `A01T.mat`, `A01E.mat` through participant 09 | Left hand, right hand, feet, tongue |
| `2b` | [BNCI 004-2014](https://lampx.tugraz.at/~bci/database/004-2014/) MAT pairs `B01T.mat`, `B01E.mat` through participant 09 | Left hand, right hand |
| `OpenBMI` | [GigaDB 100542](https://gigadb.org/dataset/100542) MI only, e.g. `sess01_subj01_EEG_MI.mat` and `sess02_subj01_EEG_MI.mat` through participant 54 | Right hand, left hand |

Each prepared file, e.g. `data/2a/S01.npz`, contains `x` of shape [trials, 1, electrodes, 1000], zero-based class indices `y` and zero-based `session` IDs in acquisition order. All epochs span four seconds from cue onset at 250 Hz. The input has 22, 3 or 20 EEG channels for 2a, 2b or OpenBMI, respectively.

## Run one fold

Run commands from this directory. The following example prepares all nine participants, trains on the eight source participants and evaluates S01. Use `--device cpu` to select CPU explicitly.

```bash
python prepare.py --dataset 2a --raw-dir raw/2a
python train.py --dataset 2a --subject 1
python evaluate.py --dataset 2a --subject 1
```

To reuse an existing checkpoint, provide the matching final MSVTNet state dictionary at `checkpoints/2a/S01/stage2_final.pt` and skip training. In that case only the target participant needs preparation (`--subject 1`). Loading checks every key and tensor shape. Use a checkpoint trained without the held-out participant.

For all folds, omit `--subject` from training and evaluation. Repeat with `2b` and `OpenBMI` and their respective raw directories for the full 9 + 9 + 54 folds. Preparation checks and skips existing subject files. Training skips completed checkpoints. Use separate output directories for different runs.

```bash
python prepare.py --dataset 2b --raw-dir raw/2b
python train.py --dataset 2b
python evaluate.py --dataset 2b
```

### Online evaluation

The default conditions are frozen BN, selective L3 and all 12 BN layers. Both the main and pooled decisions are scored in each condition. The primary comparison is **l3/five versus frozen/main** at a source prior of 16 trials. Use `--cuda-graph` on CUDA to replay the update and forward pass with fixed GPU storage.

```bash
python evaluate.py --dataset 2a --subject 1 --depths frozen l3 all --prior 16 --device cuda --cuda-graph
python evaluate.py --dataset 2a --subject 1 --prior 64
```

The online adaptation starts from a completed, preprocessed trial. For 2a and 2b, the scalar input mean and variance use only the current and earlier trials in the same session. For OpenBMI, the original pipeline resamples each continuous run before epoch extraction, then applies a fifth-order 4–30 Hz Butterworth filter in both directions within each epoch. Causality is evaluated across prepared trials.

At each selected layer the decoder merges target activation moments in double precision. For trial position `t` and prior `nu`, the target weight is `w = t / (t + nu)`. The mixed variance includes `w * (1 - w) * (target_mean - source_mean)^2`. Each session begins with the original source statistics and an empty accumulator. The current trial contributes before its classification.

```python
import torch
from adabn import OnlineAdaBN
from model import make_model

net = make_model("2a")
net.load_state_dict(torch.load("checkpoints/2a/S01/stage2_final.pt",
                               map_location="cpu", weights_only=True), strict=True)
decoder = OnlineAdaBN(net, depth="l3", prior=16)

def decode_session(trials):
    # Each input is a preprocessed float32 tensor of shape [1, 1, 22, 1000].
    decoder.reset()
    for trial in trials:
        main, pooled = decoder.step(trial)
        yield pooled.argmax(dim=-1).item(), pooled[0]
```

### Offline depth controls

Offline evaluation uses the entire unlabeled target session with zero source prior. The BCIC scalar normalization is estimated on session 1 for 2a or sessions 1–3 for 2b. Interpret these comparisons separately from chronological replay.

```bash
python evaluate.py --dataset 2a --subject 1 --protocol offline --depths frozen l1 l2 l12 l3 all
```

### Training and reporting

The first stage uses a class-stratified 75/25 split of source trials, Adam (learning rate 0.002), batch size 512 and up to 500 epochs with patience 40. The second stage restores the best model and optimizer, trains on the complete source pool and stops at the original loss threshold or 200 additional epochs. Target labels are used only for scoring.

Evaluation prints accuracy (%), Cohen's kappa and negative log-likelihood. A full dataset run also prints equal-participant means and paired 95% bootstrap intervals for accuracy differences (50,000 resamples, seed 24121). The package contains source code only. Fresh training may differ numerically from the study checkpoints because of initialization, floating-point precision and device-dependent operations.

## Citation

If you use this method, please cite the accompanying manuscript. The provisional BibTeX entry below identifies the work by title pending final publication details.

```bibtex
@misc{MSVTNetSelectiveAdaBN,
  title = {Selective Online Batch Normalization and Multiscale Probability Pooling for Cross-Subject Motor Imagery {EEG} Decoding},
  note  = {Unpublished manuscript}
}
```

For reproducibility, include the repository URL and the commit hash or release tag you used. Please also cite the [original MSVTNet paper](https://doi.org/10.1109/JBHI.2024.3450753) for the backbone.

## Attribution

The backbone and original loss in [model.py](model.py) are from [dpeeg 0.3.6](https://github.com/SheepTAO/dpeeg), copyright 2023 SheepTAO, distributed under the [upstream MIT license](LICENSE.dpeeg). The training code follows its stopping rule. See the [original MSVTNet repository](https://github.com/SheepTAO/MSVTNet) and [Liu et al., 2024](https://doi.org/10.1109/JBHI.2024.3450753) for the backbone and source training protocol.
