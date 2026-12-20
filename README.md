# Geometric Verification and Pose Feedback for Outdoor Cross-Source Point Cloud Registration

[中文说明](README_zh.md) · [Architecture](MODEL.md) · [Data](data/README.md) · [Training](docs/TRAINING.md) · [Results](evidence/summary.csv)

The pipeline estimates a rigid transformation from two XYZ point clouds in metres. The outdoor model builds coarse and fine correspondences, verifies pose candidates, feeds the selected pose back into the matching scores and refines the result. Both outdoor benchmarks share a single R70 checkpoint. On 3DMatch, R74 evaluates the verification backend with a frozen GeoTransformer indoor frontend.

## Results

| Dataset | Configuration | Success / eligible | RR | IR | FMR | Success RRE | Success RTE |
|---|---|---:|---:|---:|---:|---:|---:|
| KITTI-CrossSource | R70 | 535 / 544 | 98.35% | 39.08% | 94.30% | 0.631° | 36.73 cm |
| Cross3DReg | R70 | 3,810 / 4,145 | 91.92% | 39.52% | 96.69% | 0.604° | 11.63 cm |
| 3DMatch | GeoTransformer + R74 | 1,226 / 1,279 | 94.58% | 92.26% | 97.95% | 1.752° | 6.81 cm |

- Outdoor recall uses strict inequalities on both errors, 5° and 2 m on KITTI-CrossSource, 2° and 0.5 m on Cross3DReg. R70 was selected retrospectively for outdoor recall. It missed the original joint validation criterion by one indoor pair.
- 3DMatch uses information-matrix RMSE below 0.2 m and averages the eight scene scores equally. Pooled recall is 95.86%. All 1,623 inputs contribute to matching metrics and 1,279 qualify for pose evaluation. This experiment measures backend transfer with an indoor-trained frontend.
- IR uses ground-truth residuals below 1 m outdoors and 0.1 m indoors. FMR uses IR above 5%. R70 reports feedback correspondences. R74 reports up to 512 pose-independent ranked matches.

The [scene results](evidence/sequences.csv), [outdoor stages](evidence/outdoor_stages.csv) and [paired indoor comparison](evidence/paired_3DMatch.csv) use fractions for rates and centimetres for translation errors. With Python and NumPy, run `python check_results.py` to verify the public aggregates. The optional `--records /path/to/records` mode checks local per-pair files and pose matrices.

## Installation

Use Linux, an NVIDIA GPU, a compatible C++17 compiler and CUDA 12.4. The reference system used a V100, Python 3.8 and PyTorch 2.4.0+cu124. From the repository root, run

```bash
conda env create -f environment.yml
conda activate crossreg-r70-r74
export CUDA_HOME="$CONDA_PREFIX"
source env.sh
bash build.sh
python -m unittest discover -s tests -v
```

If using a system CUDA toolkit, point CUDA_HOME at that toolkit instead. Source env.sh in every new shell. The first inference compiles additional operators in .build/. Run each profile in its own process.

## Checkpoints

Network weights are distributed separately from the code. The nine [numerical heads](weights/r64/) are tracked here. Checkpoint names and SHA-256 digests are listed in [evaluation.json](configs/evaluation.json).

| Profile | Required files under weights/ |
|---|---|
| R70 | native.pt (R70 isolated_768), overlap.pt, verifier.pt |
| R74 | geotransformer-3dmatch.pth.tar, overlap.pt, verifier.pt |

The [original project checkpoint folder](https://pan.baidu.com/s/1KOH2UPoXuGCfkWSfImjohw?pwd=rp3b) (code `rp3b`) provides the shared overlap and verification weights. The previous R64 native.pt is incompatible with R70. The new R70 native.pt must come from the matching research archive. Obtain the indoor frontend from the [official GeoTransformer release](https://github.com/qinzheng93/GeoTransformer/releases/tag/1.0.0). Only load trusted files.

If you have the local research archive, import the appropriate checkpoints with one of the following commands. The importer verifies SHA-256 and refuses to replace conflicting files.

```bash
python tools/install_weights.py /path/to/CrossReg_R70_R74.zip --profile R70
python tools/install_weights.py /path/to/CrossReg_R70_R74.zip --profile R74
```

## Register two clouds

Prepare two finite, floating-point N × 3 arrays in metres. The point counts need not match. For raw input, the default voxel sizes are 0.30 m for R70 and 0.025 m for R74.

```bash
python registration.py --profile R70 --src source.npy --ref reference.npy --out pose.npz
```

The output contains a 4 × 4 matrix `pose`, a correspondence array `matches` with source XYZ, reference XYZ and score, and a `branch` label. Transform row vectors with `source @ pose[:3, :3].T + pose[:3, 3]`. Use `--voxelized` only for preprocessed data. Sparse outdoor recovery requires the original clouds.

## Run the benchmarks

Follow the [dataset guide](data/README.md), then set the absolute dataset paths in configs/paths.local.json.

```bash
cp configs/paths.example.json configs/paths.local.json
# Edit configs/paths.local.json before evaluation.
python evaluate.py kitti --smoke
python evaluate.py cross3dreg --smoke
python evaluate.py 3DMatch --smoke
```

The smoke tests compare predicted poses, success flags, match counts and inlier counts with [reference outputs](tests/expected.json). Omit --smoke to run the full split. Use a distinct --out directory for each experiment. Evaluation writes pairs.csv, metrics.json and poses.npz. RTE in these raw outputs is in metres. IR, FMR and RR are percentages.

## Acknowledgments

The frontend and point-cloud operations use [GeoTransformer](https://github.com/qinzheng93/GeoTransformer). See the [upstream license](THIRD_PARTY_LICENSE.GeoTransformer). Data and external checkpoints remain subject to their providers' terms.
