# 户外跨源点云配准

[English](README.md) · [数据集下载与目录](data/README.md) · [训练说明](docs/TRAINING.md) · [分序列结果](evidence/r64/sequences.csv)

当前基准为 **R64 checked**。两个数据集共用网络权重。输入为两组 XYZ 点云，输出为从源点云到参考点云的 4×4 刚体变换。

| 测试集 | 常规成功 | 严格成功 | 常规成功均值 | 全量均值 |
|---|---:|---:|---:|---:|
| KITTI-CrossSource | 538/544 (98.90%) | 380/544 (69.85%) | 0.673° / 0.405 m | 0.725° / 0.458 m |
| Cross3DReg | 4003/4145 (96.57%) | 3793/4145 (91.51%) | 0.706° / 0.132 m | 1.795° / 0.277 m |

常规成功要求旋转误差小于 5°，且平移误差在 KITTI 上小于 2 m、在 Cross3DReg 上小于 1 m。严格成功要求两项误差分别小于 2° 和 0.5 m。全量均值包含失败样本。KITTI 参考结果来自原始点云全量推理。Cross3DReg 的 4145 对均未触发新增的稠密恢复分支，沿用 R63 位姿重算。公开代码使用两域部分原始点对校验。测试序列曾参与误差分析，以上结果用于内部基准比较。

## 安装

Linux 环境需配备 NVIDIA GPU、CUDA 12.4 和可用的 C++ 编译器。首次推理使用 Ninja 编译近邻扩展。

```bash
conda env create -f environment.yml
conda activate crosssource-reg
cd outdoor_registration/vendor
MAX_JOBS=2 python setup.py build_ext --inplace
cd ../..
python -m unittest discover -s tests -v
cp configs/paths.example.json configs/paths.local.json
```

从[原项目网盘](https://pan.baidu.com/s/1KOH2UPoXuGCfkWSfImjohw?pwd=rp3b)下载预训练权重，提取码为 `rp3b`。将 `native.pt`、`overlap.pt`、`verifier.pt` 放入 `weights/`。R64 的另外九份数值模型已放入 `weights/r64/`。根据[数据说明](data/README.md)准备数据，编辑 `configs/paths.local.json`。请仅加载可信来源的模型和元数据。

## 推理与评估

```bash
export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python evaluate_r64.py --domain kitti --split test --first 103 --count 1 --output outputs/smoke
python evaluate_r64.py --domain kitti --split test --output outputs/kitti
python evaluate_r64.py --domain cross3dreg --split test --output outputs/cross
```

每次指定一个新目录。逐对位姿和误差写入 `poses.jsonl`，汇总写入 `summary.json`。仅当 `complete` 为真时才表示指定划分已经跑完。旧版消融仍使用 `evaluate.py --ablation`。

## 模型边界

几何检查仅在候选支持度提高时接受恢复结果。稠密分支从 KITTI 训练集学习车辆短距离运动分布，假定 x 轴向前、z 轴向上，重建点云为源，激光雷达为参考。参考测试位移约为 8.47 至 10.19 m。更换坐标、传感器顺序或采集间隔时，可用 `--no-motion` 关闭稠密恢复进行对照。稀疏分支同样依赖车载参考系。基准关闭额外的平移常量校准。

[训练与复现实验](docs/TRAINING.md)涵盖 R64 评分器、联合适配和原始验证器。GeoTransformer 衍生代码的许可见[第三方许可](THIRD_PARTY_LICENSE.GeoTransformer)。
