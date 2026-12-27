# SC-Radiance | Independent disk ensemble

[中文说明](README.zh-CN.md) · [Scene metrics](results.csv) · [Per-view measurements](scores) · [Asset hashes](SHA256SUMS) · [Third-party notices](NOTICE.md)

This release reproduces **SC-Radiance (ensemble)** in Tables IV and V. It uses sparse-point initialization, compact polynomial disks, a six-view decoder with nine depth proposals, joint reduction in linear RGB and validation-selected output averaging. The decoder operates on depth proposals after disk rasterization. It uses training photographs at inference. No hybrid Gaussian field is required.

We report one variant across all scenes. “Final” means selected by validation, not a claim of winning every test metric. The original test failures informed development. These results are exploratory.

| Scene | Test views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Fields |
|---|---:|---:|---:|---:|---|
| Bicycle | 16 | 20.4153 | 0.6365 | 0.2043 | A + C |
| Flowers | 21 | 22.2173 | 0.7775 | 0.1284 | A + C |
| Train | 37 | 23.1190 | 0.8542 | 0.0861 | A + C |
| Grass | 96 | 35.8768 | 0.9650 | 0.0206 | A + C |
| Sculpture | 94 | 35.0546 | 0.9630 | 0.0309 | 2A + B + C |

| Bicycle | Flowers | Train |
|---|---|---|
| ![Bicycle](preview/bicycle.png) | ![Flowers](preview/flowers.png) | ![Train](preview/train.png) |

[Grass](preview/grass.png) · [Sculpture](preview/sculpture.png). Previews use the upper median PSNR frame in each scene. MP4 files follow test filenames without interpolation. Videos are for viewing only.

## Table IV · Oracle fusion (test GT)

These three optional videos use test ground truth to mix ten candidate renderings, including the hybrid, independently per pixel and color channel. They illustrate the PSNR upper bound for this set. The ensemble code and results.csv cover the regular predictions only.

| Release MP4 | PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---:|
| bicycle_ORACLE_GT_ONLY.mp4 | 24.028 | 0.8376 | 0.1336 |
| flowers_ORACLE_GT_ONLY.mp4 | 26.402 | 0.9084 | 0.0748 |
| train_ORACLE_GT_ONLY.mp4 | 26.243 | 0.9120 | 0.0579 |

## Get the assets

Choose a scene and place downloads in a separate directory named `assets` beside the repository. The script also accepts the original folder with `release` and `review-data` subdirectories. For viewing, download only the scene MP4 or PNG ZIP. For computation, obtain the corresponding authorized input bundle. If it is unavailable, contact the authors for data access. The input bundles contain prepared 512-pixel imagery, camera calibration and sparse points. They do not contain the full-resolution originals.

| Mode | Required for Bicycle in addition to bicycle-inputs.zip |
|---|---|
| score | bicycle-png.zip |
| render | bicycle-a-cache.zip and bicycle-c-cache.zip |
| project | bicycle-a-field.npz and bicycle-c-field.npz |
| train | All five input ZIPs only |

Use lowercase scene names. Sculpture also requires component b for render and project. Each cache contains the disk projections for a fixed set of cameras. Field files retain all fitted disk tensors and omit optimizer history. The 20,000-step shared decoder is in the repository.

## Quick start

Run from the repository root in Python 3.10. Tested with Windows, RTX 3090 Ti, PyTorch 2.1.2 and CUDA 11.8. Use an NVIDIA GPU with bfloat16 support. Install FFmpeg on PATH for video output. Torchvision downloads AlexNet on first scoring and VGG16 during training.

```bash
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python code/unpack.py render ../assets --scene bicycle
python code/reproduce.py render --scene bicycle --video
```

Use a fresh copy for each mode. Replace both occurrences of render with score to evaluate the published PNGs. Omit both scene options for all five scenes. The unpacker checks SHA-256 before extraction. Outputs go under `jr/diskensemble/<scene>/` with renders, recomputed.csv and optional MP4. The audit prints PNG hash matches and metric differences. PNG encoding and GPU arithmetic may vary across environments.

## Field projection and retraining

Only these two modes need the compiled extensions. Install a matching CUDA toolkit and C++ compiler. Use an x64 developer shell on Windows. Install simple-knn from its upstream repository or use an existing compatible installation. The compact rasterizer must be built locally.

```bash
python -m pip install --no-build-isolation git+https://gitlab.inria.fr/bkerbl/simple-knn.git
cd patch/disk
python setup.py build_ext --inplace
cd ../..
python code/unpack.py project ../assets --scene bicycle
python code/reproduce.py project --scene bicycle --video
```

For retraining, build the extensions in a **fresh copy**, then use the following commands. The unpacker moves the frozen model and rules aside within this copy. Training requires all five scenes because the decoder is shared. Allow substantial additional disk space for projection caches and optimizer checkpoints.

```bash
python code/unpack.py train ../assets
python code/reproduce.py train --video
```

The first stage uses 16,000 updates for A and 12,000 each for B and C. Field A also uses a separate inner training fold for decoder supervision. The shared decoder uses 20,000 AdamW updates. We choose a checkpoint and residual scale on validation views, followed by a search over ten ensemble mixtures and four detail gains. Frozen rules are in jr/fusion/disk4 and jr/ensemble4. Test images enter scoring only. Camera poses use the provided all-view calibration. Training points and colors are recomputed from training observations. Full training may differ due to CUDA scheduling and floating-point order.

## Evaluation and scope

Every eighth registered filename is held out for testing, then every eighth remaining view for validation. The scene CSV reports arithmetic means over full-frame 8-bit RGB PNGs, PSNR in dB, SSIM with a valid 11 × 11 Gaussian window and AlexNet LPIPS v0.1. The score CSVs preserve per-frame hashes. Bicycle and Flowers use the supplied Mip-NeRF 360 scenes. Train is a separate sequence. Grass and Sculpture are captures. The protocol uses a long edge of 512 pixels. Occlusion boundaries and blurred foreground areas remain visible, particularly in Train frame 00264.

Local checks covered cached rendering on all five scenes and field reprojection on Bicycle using the existing compiled kernel. The packaged full training sequence and a fresh compiler setup have not been run end to end.
