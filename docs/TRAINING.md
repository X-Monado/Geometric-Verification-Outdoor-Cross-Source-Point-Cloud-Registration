# R70 training continuation

The entry point replays the last 768 optimization steps from a fixed initialization. Earlier pretraining and training of the auxiliary heads are outside this replay. R74 uses a frozen GeoTransformer-3DMatch frontend.

## Inputs

1. Complete [installation](../README.md#installation). Set all three roots following the [dataset guide](../data/README.md).
2. Provide the training splits. KITTI-CrossSource uses Split/train_cs2.pkl, Cross3DReg uses metadata/train.pkl and 3DMatch uses metadata/train.pkl with the matching fragments in data/train/. The loader verifies the [split digests](../training/final_stage_protocol.json).
3. Supply training/replay_768.pt from the separate continuation archive, or pass --init to a file with the same [initialization digest](../training/continuation.json). The deployed native.pt is the result of this stage.

```bash
source env.sh
python tools/install_weights.py /path/to/R70_training_init.zip --profile train
python train.py --smoke
python train.py
```

The eight-step diagnostic and full continuation have separate destinations under runs/isolated/smoke8 and runs/isolated/full768. Use --out to choose a new parent directory. The training command leaves the inference weights untouched.

## Sampling and optimization

The archived schedule contains 384 ordinary-overlap and 192 low-overlap indoor training pairs, plus 96 training pairs from each outdoor dataset. The optimizer is Adam with learning rates of 4e-6 for the backbone, 1e-5 for the Transformer and 5e-5 for the remaining parameters. Weight decay is 1e-6. The indoor ranking term has weight 0.04. Its gradient reaches the Transformer while the original objective also updates the backbone.

Use the original data ordering and environment when comparing a replay. Changes in GPU kernels, preprocessing or point order can change optimization trajectories. The published evaluation verifies frozen checkpoint digests, so keep newly trained candidates separate from the reference files.
