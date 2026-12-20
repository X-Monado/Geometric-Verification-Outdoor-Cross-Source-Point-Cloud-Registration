# Dataset setup

Do not copy the datasets into Git. Copy `configs/paths.example.json` to `configs/paths.local.json` and set the roots for the benchmarks you use.

## KITTI-CrossSource
Official toolkit and download instructions: https://github.com/kezheng1204/KITTI-CrossSource
Official Baidu link: https://pan.baidu.com/s/1I3OTFh6isIA6V-0Mtn2XSg (passcode `1xh4`). The official README currently lists Google Drive as coming soon. Use its downsampled dataset. Reconstructing full-resolution data is a separate official-toolkit workflow.

Required tree:
```
KITTI-CrossSource/
  Split/{train,val,test}_cs2.pkl
  downsampled/00/*.npy ... 10/*.npy
  downsampled/00rec/*.npy ... 10rec/*.npy
```
The metadata specifies exact LiDAR/reconstruction pairs and source-to-reference SE(3). If the downloaded archive omits `Split`, obtain the matching metadata from the dataset authors. Evaluation hashes are in `configs/evaluation.json`, and training hashes are in `training/final_stage_protocol.json`. The original [KITTI dataset terms](https://www.cvlibs.net/datasets/kitti/) apply independently of the toolkit's source-code license.

## Cross3DReg
Official dataset project: https://github.com/bestmyselfllll/Cross3DReg
Official Google Drive: https://drive.google.com/file/d/1sEvQQYLJz7reggiM08GXg2Zatck2GLft/view?usp=sharing
Download via the author's link, extract, and point the config at the directory containing metadata and sequences:
```
cross3dreg/
  metadata/{train,val,test}.pkl
  sequences/00/array/*.ply ... 10/array/*.ply
  sequences/00/lidar/*.ply ... 10/lidar/*.ply
```
Images are not consumed. The loader reads binary little-endian float64 XYZ PLY, applies 0.3m centroid voxelization and a deterministic 30000-point cap. The paper split has 7772/1314/4145 train/val/test pairs. KITTI has 544 test and 168 validation pairs. Follow each dataset's original terms. Dataset archives are not redistributed here.

The outdoor data checker requires all six outdoor splits. After building the extension and sourcing env.sh, run `python tools/check_data.py --paths configs/paths.local.json`. Individual evaluation commands require only the relevant test split.

## 3DMatch

Use the [GeoTransformer data preparation instructions](https://github.com/qinzheng93/GeoTransformer) for the 0.025 m preprocessed fragments. Set the 3DMatch key in the path configuration to the directory with this structure.

```
3DMatch/
  metadata/3DMatch.pkl
  metadata/benchmarks/3DMatch/<scene>/gt.log
  metadata/benchmarks/3DMatch/<scene>/gt.info
  data/test/<scene>/*.pth
  metadata/train.pkl
  data/train/
```

The last two entries are needed for training only. The test protocol limits each cloud to 30,000 points. Pairs without an entry in the information matrices still contribute to IR and FMR. Keep the supplied metadata order to reproduce deterministic sampling.
