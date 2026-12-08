<div align="center">

# MUSTARD: Spatiotemporal Dynamics-Aware Industrial Anomaly Detection and Reasoning

[![WACV 2027](https://img.shields.io/badge/WACV-2027-1f6feb.svg)](https://arxiv.org/abs/2611.08080)
[![arXiv](https://img.shields.io/badge/arXiv-2611.08080-b31b1b.svg)](https://arxiv.org/abs/2611.08080)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Offline checks](https://github.com/racercode/Mustard/actions/workflows/tests.yml/badge.svg)](https://github.com/racercode/Mustard/actions/workflows/tests.yml)

S-Wei Chen<sup>\*</sup>, Siangyu Yang<sup>\*</sup>, Yi-Chen Jan<sup>\*</sup>, Chun-Yi Lee, Shao-Yuan Lo
<br>
National Taiwan University
<br>
<sup>\*</sup>Equal contribution

[[`Paper`](https://arxiv.org/abs/2611.08080)] [[`BibTeX`](#citation)]

</div>

<p align="center">
  <img src="assets/teaser.png" width="55%" alt="Direct MLLM use vs. MUSTARD on a motion-centric test video">
</p>

> **Abstract:** *Industrial Anomaly Detection (IAD) is a long-established problem
> that aims to detect defects in industrial products during manufacturing for
> quality control. Most existing studies focus on static visual patterns as the
> basis for detection. However, in real manufacturing environments, many anomalies
> are dynamics-based, such as irregular movements that cannot be perceived from
> static cues alone. We observe that even recent Multimodal Large Language Model
> (MLLM)-based approaches fall short in identifying such dynamic anomalies due to
> limited temporal modeling capability. To address this, we introduce MUSTARD:
> MUltimodal SpatioTemporal Anomaly Reasoning and Detection, a framework that
> equips MLLMs with fine-grained spatiotemporal dynamics awareness for detecting
> and reasoning about dynamics-based defects. MUSTARD introduces optical-flow-guided
> keyframe selection and augmented modalities to capture critical motion
> irregularities through local motion patterns and global dynamic evolution. Its
> normal pattern-based reasoning pipeline requires only a few normal reference
> samples as the detection basis, avoiding any model updates. This enables efficient
> adaptation across various products and provides high decision interpretability.
> MUSTARD is one of the first MLLM-based frameworks for dynamics-based IAD.
> Experiments demonstrate its superior performance in detecting spatiotemporal
> anomalies and providing plausible explanations.*

## Contents

- [News](#news)
- [Highlights](#highlights)
- [Results](#results)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Quick Start](#quick-start)
- [Reproducing the Paper](#reproducing-the-paper)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## News

- **[2026/11]** 🎉 MUSTARD is accepted to **WACV 2027**. The paper is on [arXiv](https://arxiv.org/abs/2611.08080).

## Highlights

- **Training-free.** Normal patterns come from only 30 normal reference videos per
  category. No model weights are updated.
- **Flow-guided keyframes.** Eight keyframes are chosen from the peaks, valleys, and
  shoulders of the Dual TV-L1 optical-flow magnitude curve.
- **Three complementary modalities.** Raw frames, trajectory frames with flow
  arrows, and the flow magnitude curve are each described by an MLLM.
- **Interpretable.** Each video gets an anomaly score and a natural-language
  explanation.
- **Runs locally.** Qwen2.5-VL-7B and Gemma3-12B through Ollama, with a peak GPU
  memory of 14.7 GB.

<p align="center">
  <img src="assets/framework.png" width="95%" alt="MUSTARD framework overview">
</p>
<p align="center"><em>Spatiotemporal Dynamics Awareness → Normal Pattern Extraction → Pattern Reasoning.</em></p>

## Results

**Phys-AD**, video-level AUROC (%), averaged over 22 categories:

| | MNAD.p | MNAD.r | VADClip | S3R | Video-ChatGPT | Video-LLaMA | Video-LLaVA | Qwen2.5-VL | LAVAD | AnomalyRuler | O-VAD | **MUSTARD** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Average | 62.7 | 66.9 | 53.5 | 61.3 | 49.6 | 52.3 | 46.3 | 50.1 | 51.0 | 49.8 | 60.3 | **68.1** |

<details>
<summary>MUSTARD per-category AUROC (%) on Phys-AD</summary>

| Category | AUROC | Category | AUROC | Category | AUROC |
|---|---:|---|---:|---|---:|
| Car | 56.5 | Caster Wheel | 62.8 | Button | 62.1 |
| Fan | 47.4 | Screw | 74.1 | Liquid | 80.9 |
| Rolling Bearing | 94.2 | Lock | 83.3 | Rubber Band | 75.3 |
| Spherical Bearing | 76.4 | Gear | 67.7 | Ball | 59.1 |
| Servo | 69.9 | Clock | 55.6 | Magnet | 50.9 |
| Clip | 86.6 | Slide | 70.7 | Toothpaste | 48.7 |
| U Disk | 75.3 | Zipper | 62.7 | | |
| Hinge | 70.0 | Sticky Roller | 68.7 | | |

</details>

**Explanation quality on Phys-AD** (PAEval, and baseline win rate against MUSTARD
judged by GPT-4o):

| Method | PAEval ↑ | Win rate vs. MUSTARD (%) ↓ |
|---|---:|---:|
| Video-LLaMA | 30.3 | 6.81 |
| Video-LLaVA | 28.2 | 9.28 |
| Qwen2.5-VL-7B | 22.3 | 22.63 |
| AnomalyRuler | 26.3 | 34.65 |
| **MUSTARD** | **45.6** | – |

**IPAD** AUROC (%): Video-LLaMA 45.5, Qwen2.5-VL-7B 47.2, Video-ChatGPT 47.9,
Video-LLaVA 50.0, O-VAD 56.5, **MUSTARD 57.2**.

## Installation

```bash
git clone https://github.com/racercode/Mustard.git
cd Mustard
python -m pip install -e '.[preprocessing]'
```

MUSTARD needs Python 3.10+ and an [Ollama](https://ollama.com) server with the
two models below. Tags are resolved to digests, and inference refuses patterns
extracted with different models.

```bash
ollama pull qwen2.5vl:7b
ollama pull gemma3:12b
```

| Model | Role |
|---|---|
| `qwen2.5vl:7b` | Describes raw frames, trajectory frames, and the flow magnitude curve |
| `gemma3:12b` | Normal pattern extraction, pattern reasoning, and fusion |

## Data Preparation

1. Download the Phys-AD dataset (Li et al., CVPR 2025).

2. Generate the optical-flow inputs from the raw videos:

   ```bash
   mustard preprocess-optical-flow \
     --raw-root /data/raw --tracks-root /data/tracks \
     --trajectory-root /data/trajectory --plots-root /data/plots
   ```

   This produces TV-L1 point tracks, trajectory videos with flow arrows, and flow
   magnitude curve plots. Defaults follow the paper: an 80 × 50 grid, 600 ranked
   active points, 50 rendered points (10 most active + 40 by Farthest Point
   Sampling), and 12-frame trails.

3. Index the four directory trees into a manifest:

   ```bash
   mustard index \
     --raw-root /data/raw --trajectory-root /data/trajectory \
     --tracks-root /data/tracks --plots-root /data/plots \
     --out /work/physad/manifest.json
   ```

<details>
<summary>Expected directory layout</summary>

```text
raw/        {object}/train/{video}.mp4
            {object}/test/{anomaly}/{video}.mp4
trajectory/ same relative mp4 paths
tracks/     same relative paths, using {video}.npy or {video}_tracks.npy
plots/      same relative paths, using {video}_tracks.png
```

Normal test folders are recognized by the names `norm`, `normal`, `good`, and
`anomaly_free`. For other layouts, write the manifest yourself as described in
[docs/DATA.md](docs/DATA.md).

</details>

## Quick Start

Run the full method (normal pattern extraction, inference, and AUROC) in one command:

```bash
bash scripts/run_physad.sh /work/physad/manifest.json /work/physad/full
```

Results are written to `/work/physad/full/metrics.json`. Model calls are cached in
the work directory, so an interrupted run resumes where it stopped.

<details>
<summary>Run each stage separately</summary>

```bash
# 1. Extract normal patterns from 30 normal training videos per category
mustard train --manifest /work/physad/manifest.json --config configs/paper.json \
  --work /work/physad/cache --out /work/physad/patterns.json

# 2. Score and explain every test video
mustard infer --manifest /work/physad/manifest.json --patterns /work/physad/patterns.json \
  --config configs/paper.json --work /work/physad/cache --out /work/physad/predictions.json

# 3. Per-category, macro, and pooled AUROC
mustard evaluate --manifest /work/physad/manifest.json \
  --predictions /work/physad/predictions.json --out /work/physad/metrics.json
```

Add `--host http://<server>:11434` if Ollama is not running locally.

</details>

## Reproducing the Paper

| Paper | Command |
|---|---|
| Table 1, main result | `bash scripts/run_physad.sh <manifest> <work>` |
| Table 4, modality ablation | `bash scripts/run_ablations.sh <manifest> <work>` |
| Sec. 4.3, keyframe selection; direct Qwen2.5-VL baseline | `bash scripts/run_selection_comparison.sh <manifest> <work>` |
| Table 3, PAEval and win rate | `mustard paeval` / `mustard pairwise` (see below) |

Explanation metrics call GPT-4o (`gpt-4o-2024-08-06`) and need `OPENAI_API_KEY`.
They are paid API requests and only run when you call them:

```bash
mustard paeval --predictions /work/physad/full/predictions.json \
  --labels /data/correct_ground_truth.json \
  --work /work/physad/judge-cache --out /work/physad/full/paeval.json

mustard pairwise --predictions /work/physad/full/predictions.json \
  --baseline /work/baseline/predictions.json \
  --labels /data/correct_ground_truth.json \
  --work /work/physad/judge-cache --out /work/physad/pairwise.json
```

More details:
[experiments](docs/EXPERIMENTS.md) ·
[data format](docs/DATA.md) ·
[external baselines](docs/BASELINES.md) ·
[reproduction notes](docs/REPRODUCIBILITY.md)

IPAD support is not yet included in this repository.

## Citation

If you find MUSTARD useful, please cite:

```bibtex
@inproceedings{chen2027mustard,
  title         = {Spatiotemporal Dynamics-Aware Industrial Anomaly Detection and Reasoning},
  author        = {Chen, S-Wei and Yang, Siangyu and Jan, Yi-Chen and Lee, Chun-Yi and Lo, Shao-Yuan},
  booktitle     = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year          = {2027},
  eprint        = {2611.08080},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## License

This project is released under the [MIT License](LICENSE). Third-party notices are
in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Acknowledgements

We thank the authors of Phys-AD (Li et al., CVPR 2025) for the
benchmark and the PAEval protocol, and the authors of Follow the Rules, whose
prompts parts of our reasoning prompts build on. We also thank the
[Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [Gemma 3](https://ai.google.dev/gemma),
and [Ollama](https://ollama.com) teams.
