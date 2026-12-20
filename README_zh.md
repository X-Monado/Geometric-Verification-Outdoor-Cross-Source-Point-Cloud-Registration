# CrossReg · R70 户外配准与 R74 室内迁移

本项目从两个传感器采集的 XYZ 点云中估计刚体变换。户外两个数据集使用同一份 R70 参数。3DMatch 采用冻结的 GeoTransformer-3DMatch 和 R74 后端。模型结构、选择限制、分支阈值和指标定义见 [MODEL.md](MODEL.md)。另见 [英文说明](README.md)、[主结果](evidence/summary.csv) 与 [训练设置](docs/TRAINING.md)。

| 配置 | 评测集 | 成功 / 有效 | 主 RR |
|---|---|---|---|
| R70 | KITTI-CrossSource | 535 / 544 | 98.35% |
| R70 | Cross3DReg | 3,810 / 4,145 | 91.92% |
| R74 | 3DMatch | 1,226 / 1,279 | 94.58%（八场景等权） |

R70 为按户外全量表现回顾选择的探索检查点，未通过当时要求的室内联合验证门槛。R74 的室内实验不能解释为同一户外权重的零样本迁移。各模型的历史版本、第三方对照算法源码、原始训练和测试点云、构建产物均未打包。

## 1. 核对评测结果

公开的 [分组结果](evidence/sequences.csv)、[户外阶段输出](evidence/outdoor_stages.csv) 和 [室内配对结果](evidence/paired_3DMatch.csv) 使用 0 到 1 的比例，平移误差单位为厘米。运行以下命令只需要 Python 和 NumPy。第二条命令还需要本地研究归档中的逐对 CSV 和位姿 NPZ 文件。

```bash
python check_results.py
python check_results.py --records /path/to/records
```

KITTI-CrossSource 要求 RRE < 5° 且 RTE < 2 m，Cross3DReg 要求 RRE < 2° 且 RTE < 0.5 m。3DMatch 采用信息矩阵 RMSE 小于 0.2 m 的标准，1,623 对输入中有 1,279 对可评估位姿，逐对成功率为 95.86%。评估输出的原始 RTE 以米为单位。

## 2. 配置推理环境

目标平台为 Linux、可用 NVIDIA GPU、CUDA 12.4、支持 C++17 的编译器和 Ninja。已用现有 geotransformer 环境测试，environment.yml 对应该环境的主要依赖，未在空白系统重建验证。

```bash
conda env create -f environment.yml
conda activate crossreg-r70-r74
# 若用 Conda 的 nvcc，设置 CUDA_HOME 为当前环境。使用系统 Toolkit 时换成实际目录。
export CUDA_HOME="$CONDA_PREFIX"
source env.sh
bash build.sh
```

已有匹配的环境时，直接激活后设置 CUDA_HOME，再执行 source env.sh 和 bash build.sh。每次打开新终端都需要重新执行 source env.sh。环境脚本会切换到项目根目录。首次推理还会即时编译点云算子，请保留可写的 .build 目录。显存不足时选择空闲 GPU。原实验中每个进程只处理一个点云对，两个配置分进程运行。

### 模型权重

仓库内含 [九组几何恢复参数](weights/r64/)。网络权重需另行准备，文件摘要见 [evaluation.json](configs/evaluation.json)。

- 共用的 overlap.pt 和 verifier.pt 可从 [原项目权重目录](https://pan.baidu.com/s/1KOH2UPoXuGCfkWSfImjohw?pwd=rp3b) 获取，提取码为 rp3b。
- R70 使用本轮归档中的 native.pt，原 R64 的同名文件无法替代。
- R74 使用 [GeoTransformer 官方室内权重](https://github.com/qinzheng93/GeoTransformer/releases/tag/1.0.0) geotransformer-3dmatch.pth.tar。

将对应权重放入 weights/。已有本地研究归档时，也可以按需导入。导入工具校验摘要，遇到不同版本的同名文件会停止。

```bash
python tools/install_weights.py /path/to/CrossReg_R70_R74.zip --profile R70
python tools/install_weights.py /path/to/CrossReg_R70_R74.zip --profile R74
```

## 3. 自有 XYZ 点云

不需要下载基准数据。准备两个浮点 N × 3 NPY 数组，长度可以不同，坐标以米计。每片输入至少 14 个有限点，体素化后也必须满足下限。默认进行体素化。输出 NPZ 内含 pose、matches、branch，匹配列顺序为源 XYZ、参考 XYZ 和分数。参考坐标按 source @ R.T + t 计算。

```bash
python registration.py --profile R70 --src src.npy --ref ref.npy --out outdoor_pose.npz
python registration.py --profile R74 --src room_src.npy --ref room_ref.npy --out indoor_pose.npz
```

已体素化时可加 --voxelized。户外极稀疏样例的恢复分支依赖全分辨率数据，此类样本请用默认原始输入，或从 Python 调用 Registration("R70").align(src, ref, index=i, voxelized=True, raw_pair=(raw_src, raw_ref))。要对齐归档请用基准入口，数据顺序、采样索引、预处理和元数据版本都会影响结果。

## 4. 运行三套基准

复制配置并为各数据集填写绝对路径。数据入口沿用项目存档的地址，下载内容由原作者维护。请仅加载可信的 pickle、PTH 和模型文件。

```bash
cp configs/paths.example.json configs/paths.local.json
```

| 配置键与来源 | 根目录下的主要内容 | 源到参考 |
|---|---|---|
| [kitti](https://github.com/kezheng1204/KITTI-CrossSource) | Split/test_cs2.pkl 和 downsampled/ 下的序列与对应 rec 目录，均为 NPY | 重建 pcd1 到激光 pcd0 |
| [cross3dreg](https://github.com/bestmyselfllll/Cross3DReg) | metadata/test.pkl 和 sequences/序列号/ 下的 array、lidar 两种 PLY | array pcd0 到 lidar pcd1 |
| [3DMatch](https://github.com/qinzheng93/GeoTransformer) | GeoTransformer 预处理版。metadata/3DMatch.pkl、metadata/benchmarks/3DMatch/场景名/ 下的 gt.log 与 gt.info，data/test/ 下的 PTH | pcd1 到 pcd0 |

评测会按 configs/evaluation.json 校对数据划分和权重摘要。若不匹配，先确认版本和预处理流程。KITTI 读取已有下采样文件，Cross3DReg 读取原始点云后做 0.30 m 体素化，3DMatch 使用现成的 0.025 m 点云。真值仅在评估时使用。

```bash
python evaluate.py kitti --smoke
python evaluate.py cross3dreg --smoke
python evaluate.py 3DMatch --smoke
```

去掉 --smoke 即在相应测试集做全量评估。默认写到 runs/数据集_smoke 或 runs/数据集_full 下的 pairs.csv、metrics.json、poses.npz。重复测试可传入不同的 --out 目录以保留旧结果。--paths 可指定其他 JSON 路径。

冒烟检查使用 tests/expected.json 的索引和参考输出。抽测包含正常配准、翻转、稀疏恢复、室内提前结束与候选替换。3 + 5 + 4 对的位姿矩阵、成功标志、对应数与内点数在本机全部通过。测试使用绝对容差 1e-5，不同硬件和算子版本可能引起数值差异。抽样指标不能代替全量表格。

## 5. 可选的 R70 末轮续训

仅推理无需此步骤。使用下面的导入命令准备 training/replay_768.pt。也可以用 --init 指向同摘要文件。初始化权重只供训练。另需三个数据集的训练文件和分割元数据，分别为 Split/train_cs2.pkl、metadata/train.pkl 和 3DMatch 的 metadata/train.pkl 及 data/train/。

```bash
python tools/install_weights.py /path/to/R70_training_init.zip --profile train
python train.py --smoke
python train.py
```

冒烟训练执行 8 步，完整末轮按 training/continuation.json 的顺序执行 768 步。两者各自写入 runs/isolated/smoke8 或 full768，不改变归档模型。可用 --out 新建一轮输出。打包时只验证了 8 步。该入口复现最后一阶段的继续训练，未收录从零训练每个辅助模块的全部历史实验。R74 直接加载官方室内权重并冻结。

## 6. 第三方代码

本项目使用 [GeoTransformer](https://github.com/qinzheng93/GeoTransformer) 的前端及点云算子，参见 [上游许可](THIRD_PARTY_LICENSE.GeoTransformer)。原始数据和外部权重遵循各自提供方的使用条件。
