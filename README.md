# Real-Time Deepfake Detection via Cross-Modal Attention Fusion of Visual, Audio and Temporal Features: A ViT–CNN–LSTM/GRU Architecture

Code, data split and results for the paper submitted to the *International Journal of Information Technology and Computer
Science* (IJITCS), manuscript PAPER023551 (under review).

![Architecture](docs/architecture.png)

The detector combines
* a **visual branch**: EfficientNet-B0 in parallel with the first six layers of a ViT-B/16 on each 224 × 224 face crop (2048 → 512-d);
* a **temporal branch**: a two-layer BiLSTM (256 units per direction) over a 32-frame window (1.28 s at 25 fps);
* an **audio branch**: a three-block CNN and a two-layer BiGRU (512 per direction) on 128 × 16 log-mel segments aligned one-to-one with the video frames;
* **bidirectional multi-head cross-modal attention** (8 heads, d = 512) followed by a learned reliability gate, and a class-weighted binary cross-entropy loss.

## Results (FakeAVCeleb v1.2, identity-disjoint test split, 568 videos, mean ± SD over 3 seeds)

| Method | Accuracy (%) | Balanced acc. (%) | F1 (%) | AUC | End-to-end time per frame |
|---|---|---|---|---|---|
| Xception | 87.0 ± 0.9 | 92.6 ± 0.5 | 92.0 ± 0.6 | 0.9408 ± 0.0018 | 4.54 ms |
| EfficientNet-B4 | 83.9 ± 2.0 | 85.5 ± 1.9 | 90.0 ± 1.5 | 0.9052 ± 0.0091 | 5.07 ms |
| ViT-Base | 96.2 ± 0.5 | 93.1 ± 2.3 | 97.8 ± 0.3 | 0.9894 ± 0.0015 | 5.94 ms |
| **Proposed (V + A + T)** | **99.1 ± 0.2** | **99.5 ± 0.1** | **99.5 ± 0.1** | **0.9994 ± 0.0002** | **4.93 ms** |

All baselines were retrained with the same split, preprocessing, optimiser, schedule, seeds and hardware. End-to-end time
includes video decoding, MTCNN face detection, audio processing and the network, on one NVIDIA RTX A5000.
Adding audio to the visual branch improves accuracy by 2.2 pp (McNemar p = 0.011); the further gain of the temporal BiLSTM
(+0.9 pp) is not statistically significant (p = 1.0). Full tables: [`results/`](results/README.md).

## Repository contents

```
notebooks/Deepfake_Detection_Experiments.ipynb   the complete experiment (preprocessing, models, training, baselines,
                                                 ablation, complexity, timing, statistics, figures, failure analysis)
data/fakeavceleb_split.csv                       the 4,000 videos used and their train/val/test assignment
results/                                         all results of the paper run (summary JSON, tables, executed notebook,
                                                 per-video predictions)
scripts/verify_results.py                        recomputes the paper tables from the per-seed results
scripts/collect_results.sh                       copies predictions from an experiment folder and packs the weights
setup_env.sh, requirements.txt                   software environment
```

## Reproducing the experiments

**1. Environment** (Ubuntu 22.04, NVIDIA driver ≥ 550, ffmpeg):

```bash
git clone https://github.com/<user>/av-deepfake-cross-modal-attention.git
cd av-deepfake-cross-modal-attention
bash setup_env.sh                 # creates venv/ and the Jupyter kernel "Python (Project-3 venv)"
source venv/bin/activate
```

Versions used for the paper: Python 3.10.12, PyTorch 2.6.0 with CUDA 12.4, timm 1.0.26.

**2. Data.** Obtain FakeAVCeleb v1.2 from its authors (see [`data/README.md`](data/README.md)) and place it in
`datasets/FakeAVCeleb_v1.2/`, or set `export FAKEAVCELEB_ROOT=/path/to/FakeAVCeleb_v1.2`.

**3. Run.**

```bash
export WORK_DIR=$PWD/deepfake_experiments     # cache and results, about 60 GB
jupyter lab notebooks/Deepfake_Detection_Experiments.ipynb
```

Select the kernel *Python (Project-3 venv)* and run all cells from top to bottom. The notebook uses the published split
automatically, trains every configuration with the seeds 42, 123 and 2024, and writes `RESULTS_SUMMARY_fakeavceleb.json`.
Finished runs are skipped, so an interrupted session can be resumed. On one RTX A5000 the proposed model takes about
4.3 minutes per epoch (31–36 epochs per run); the full notebook (7 configurations and 3 baselines × 3 seeds) takes more than a day.

**4. Check.** `python scripts/verify_results.py` prints the paper tables from `results/RESULTS_SUMMARY_fakeavceleb.json`
(or from a new summary file given as argument).

## Trained weights

The 30 checkpoints (`best.pt` of every configuration and seed) are provided as the release asset
`weights_fakeavceleb.zip` under [Releases](https://github.com/<user>/av-deepfake-cross-modal-attention/releases).
Unzip it into `$WORK_DIR/runs/` and the notebook will reuse the trained models instead of training again.

## Citation

See [`CITATION.cff`](CITATION.cff). Citation details will be updated after publication.

## Licence

Code and results: MIT (see [`LICENSE`](LICENSE)). The FakeAVCeleb dataset is **not** included and remains under its own licence.
