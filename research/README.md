# Research source and reproducibility

The application on main is V4 (v4-web-009). Research snapshots below are isolated from the deployed Python import paths; never add their src folders to the application's PYTHONPATH.

| Directory | Original source commit | Scope |
|---|---|---|
| training/ | [a46d377](https://github.com/duc1010/coconut_do_an/tree/a46d377b4539dfb71bce9f53a5564d4a6ab9f4a0) | Six-model baseline, input-size audits, attention experiments and 30-epoch refinement source/configs/tests |
| data_preprocessing/ | [3af9d0e](https://github.com/duc1010/coconut_do_an/tree/3af9d0e9293cf24d498fa85fda27e09926650024) | B1–B13 scripts, B4 review decisions and Step12 notes |
| legacy_data_pipeline/ | [dbfd8c3](https://github.com/duc1010/coconut_do_an/tree/dbfd8c32000caf28d0fc54d5ba66683b772d1561) | Earlier separate data pipeline |

Selected files are byte-for-byte snapshots of the above commits, not a merge of incompatible runtime modules. Full historical branches and commit ancestry remain available. Large generated reports, videos, datasets, weights, and private archives are intentionally not copied. Refer to the original commit for complete evidence and any additional dependencies. Research scripts have not been rerun as part of submission cleanup. Run only in a separate environment and working directory. The original training code uses paths relative to its own checkout; from research/training, provision the required data/ and runs/ paths using the original guides. For exact reproduction, prefer a separate git worktree of the original commit. Do not run destructive data-cleaning steps against the only copy of a dataset.

Training guides: [baseline protocol](training/docs/BASELINE_TRAINING_PROTOCOL.md), [baseline V1](training/docs/BASELINE_V1.md), [six-model guide](training/docs/UPGRADED_6_MODELS_GUIDE_VN.md), [input-size audit](training/docs/INPUT_1080_NO_DISTORTION.md). Selected checkpoints are documented in [model setup](../docs/V4_MODEL_SWITCH.md). No new model results are claimed.
