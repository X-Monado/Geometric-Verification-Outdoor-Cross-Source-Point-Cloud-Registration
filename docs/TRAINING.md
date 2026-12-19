# Training and verification

The [main guide](../README.md) lists the CUDA build, datasets and pretrained weights. The inference baseline uses the published model hashes in [evaluation.json](../configs/evaluation.json) and [r64.json](../configs/r64.json). Run the commands below from the repository root.

## R64 recovery ranker

The motion prior uses 1,294 KITTI-CrossSource training transforms from sequences 00–05. The ranker uses a historical subset of 540 training pairs with additional difficult cases. [Training indices](../training/r64_indices.json) refer to rows in the official train metadata. A pair's candidate generator uses a displacement model fitted on the other five sequences. At inference the prior is fitted on all six training sequences.

```bash
python train_r64.py --count 24 --output outputs/ranker_smoke
python train_r64.py --output outputs/ranker
python evaluate_r64.py --domain kitti --split val --motion-weights outputs/ranker --output outputs/custom_val
```

The trainer reads KITTI training pairs, runs the frozen upstream registration, and writes motion_prior.npz, training_features.npz and motion_ranker.npz. Every output directory must be new. To rerun the forest fit on CPU, use the following command.

```bash
python train_r64.py --features outputs/ranker/training_features.npz --output outputs/refit
```

If a custom directory only contains the ranker, evaluation retains the published motion prior. The candidate collection threshold is 0.78. The default inference threshold is 2.2, selected on development data including sequences 06–07. The search proposes the baseline, free ICP, a heading-conditioned fit and four fitted yaw hypotheses. The unrefined motion seed is excluded from ranking. A 128-tree regressor consumes 70 features. A final geometric check rejects replacements with no improvement in coverage.

The original candidate bank used outputs cached across earlier training experiments. Regenerating candidates with the current frozen upstream model can change the bank. A 24-pair raw training smoke test exercised collection and fitting. Using the original features for 165 eligible training pairs reproduced the numerical forest parameters with scikit-learn 1.4.2 on Python 3.12. The historical feature bank is not distributed. Exact numerical parity after fresh end-to-end training has not been established.

## Earlier training stages

```bash
python train.py --steps 1 --output outputs/train_smoke
python train.py --output outputs/joint_replay
python train_verifier.py --cache-dir /path/to/candidate-cache --output outputs/verifier
```

Joint adaptation starts with weights/training_init.pt. The [protocol](../training/final_stage_protocol.json) specifies 1,294 KITTI and 647 Cross3DReg replay updates. The original verifier used a training target of 15° and 2 m. Its replay additionally requires 273 external candidate feature files matching [the recorded hashes](../training/verifier_cache/records.json). The checkpoint download is sufficient for inference. Earlier backbone and overlap pretraining are represented by checkpoints.

## Verification scope

The CPU tests check model loading, strict inequalities, mean errors, the motion gate and geometric rejection. The public inference path was checked on five KITTI and seven Cross3DReg test pairs. The maximum absolute pose matrix difference from the frozen reference was below 1e-6. The table in the main guide contains the full reference results, separate from these subset checks. The network accepts XYZ features and sample indices for deterministic sampling. It never uses stored test predictions or target transforms to choose candidates.
