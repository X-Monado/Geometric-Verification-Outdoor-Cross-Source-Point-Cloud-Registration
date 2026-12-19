# Outdoor cross-source point cloud registration

[中文说明](README_zh.md) · [Dataset setup](data/README.md) · [Training](docs/TRAINING.md) · [Results](evidence/r64/baseline.csv)

Code for *Geometric Verification and Pose Feedback for Outdoor Cross-Source Point Cloud Registration*. The current **R64 checked** baseline estimates a source-to-reference rigid transform from XYZ clouds. Both datasets use the same network checkpoints. The original evaluation and ablation entry points remain available for reproducing previous experiments.

## Test results

| Dataset | Pairs | Primary recall | Strict recall | Primary success RRE / RTE | All-pair RRE / RTE |
|---|---:|---:|---:|---:|---:|
| KITTI-CrossSource | 544 | 538 (98.90%) | 380 (69.85%) | 0.673° / 0.405 m | 0.725° / 0.458 m |
| Cross3DReg | 4,145 | 4,003 (96.57%) | 3,793 (91.51%) | 0.706° / 0.132 m | 1.795° / 0.277 m |

Primary success requires RRE < 5° and RTE < 2 m on KITTI-CrossSource or < 1 m on Cross3DReg. Strict success requires RRE < 2° and RTE < 0.5 m on both datasets. We apply thresholds before rounding. The last column includes failures. See [per-sequence results](evidence/r64/sequences.csv).

The reference KITTI run used all 544 original pairs. No Cross3DReg input met the new dense branch's minimum point count, so the 4,145 stored R63 estimates were reused and rescored. The public implementation was checked on a subset of raw pairs against the frozen estimates. These are development benchmarks. Failure analysis used the test sequences during method development.

## Method and scope

1. The network builds coarse and fine correspondences. Pose feedback, verification and point-to-plane fitting give an initial estimate.
2. For very sparse inputs, the estimator compares two scales and may retry across headings using surface geometry.
3. For dense forward-looking reconstructions paired with a broad LiDAR scan, a disagreement with the learned vehicle motion prior can trigger a new heading search. A trained ranker selects a candidate. The system keeps the original pose unless geometric support improves.

The dense recovery branch assumes the original vehicle frame (+x forward, +z up), sensor order and a short travel distribution learned from KITTI training labels. Test displacement magnitudes ranged from about 8.47 to 10.19 m. Use `--no-motion` for the R63 control when comparing other travel distances or sensor layouts. The sparse branch also assumes a vehicle frame. The separate experimental constant translation offset is disabled.

## Install

Use Linux, an NVIDIA GPU, CUDA 12.4 and a compatible C++ compiler. The reference environment used a V100, Python 3.8 and PyTorch 2.4.0+cu124. Set `CUDA_HOME` to the intended toolkit if several versions are installed.

```bash
conda env create -f environment.yml
conda activate crosssource-reg
cd outdoor_registration/vendor
MAX_JOBS=2 python setup.py build_ext --inplace
cd ../..
python -m unittest discover -s tests -v
```

The first inference also builds a CPU nearest-neighbor extension with Ninja. The unit tests check the numerical heads, routing and error metrics without requiring the datasets or GPU inference.

## Data and weights

Download the [pretrained checkpoints on Baidu Netdisk](https://pan.baidu.com/s/1KOH2UPoXuGCfkWSfImjohw?pwd=rp3b) using extraction code `rp3b`. Put `native.pt`, `overlap.pt` and `verifier.pt` directly under `weights/`. Only the final-stage training replay requires `training_init.pt`. Git includes the nine additional numerical models in [weights/r64](weights/r64). The loaders check the [network checkpoint hashes](configs/evaluation.json) and [R64 model hashes](configs/r64.json). No Git LFS step is needed.

Obtain the datasets from their original providers and follow the [directory guide](data/README.md). Use trusted metadata and checkpoints. Set the local paths in the copied JSON file. The data checker verifies the six splits, while each evaluation command only needs its selected split.

```bash
cp configs/paths.example.json configs/paths.local.json
# Edit configs/paths.local.json to point to the dataset roots.
python tools/check_data.py
```

## Run R64 checked

Run from the repository root, using a new output directory for each run.

```bash
export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python evaluate_r64.py --domain kitti --split test --first 103 --count 1 --output outputs/smoke
python evaluate_r64.py --domain kitti --split test --output outputs/kitti
python evaluate_r64.py --domain cross3dreg --split test --output outputs/cross
```

Each line in `poses.jsonl` contains the pair ID, a 4×4 `source_to_reference` matrix, errors and routing information. Apply the matrix as `p_ref = R @ p_src + t` with column vectors. The loader removes the ground-truth pose before prediction. Evaluation uses it after the estimate is returned. `summary.json` reports both protocols and marks partial runs with `complete: false`. Use `--eager` to disable CUDA graph capture.

## Earlier experiments

```bash
python evaluate.py --domain kitti --split test --output outputs/legacy_kitti
python evaluate.py --domain cross3dreg --split test --ablation --output outputs/legacy_cross
```

The earlier evaluator defaults to the full refit and update gate. Its `--ablation` option covers ten historical configurations. [Intervention metrics](evidence/full_test_interventions.csv) and [paired transitions](evidence/full_test_paired_transitions.csv) refer to those earlier weights and decisions. See [training and reproducibility notes](docs/TRAINING.md) for the supported training stages.

GeoTransformer-derived operators and their sources are under [outdoor_registration/vendor](outdoor_registration/vendor). See the [GeoTransformer license](THIRD_PARTY_LICENSE.GeoTransformer).
