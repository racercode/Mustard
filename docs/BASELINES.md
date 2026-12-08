# Baseline integration

The direct-Qwen baseline is implemented here. Other methods remain external
implementations with their own checkpoints, data representations and environments.
Run them with their official code, then import their outputs here for evaluation.

| Paper baseline | External execution requirements |
|---|---|
| MNAD prediction/reconstruction | Separate method settings, frame representation and checkpoints |
| VADCLIP | CLIP features, verified train/test CSVs, and trained checkpoint |
| S3R | I3D features, dictionaries, category config, and trained checkpoint |
| Video-ChatGPT | Matching projection/vision weights, verified loader and question sequence |
| Video-LLaMA | Matching visual/audio weights, frame loader, and output parser |
| Video-LLaVA | Model environment and method-specific frame/question settings |
| LAVAD | Caption, index, summary and scoring workflow with an explicit experiment path |
| AnomalyRuler / O-VAD | Their original inference pipeline and checkpoint/model setup |

When converting their outputs, keep video IDs, use the same normal/anomalous label
convention as the manifest, and keep each method's own frame-sampling protocol.

## Import explanation records

Convert an external method's output into a JSON list of records. Each record has
object, anomaly, video (string ID), and explanation. A score in [0,1] may be included
for AUROC; it is optional for explanation-only comparisons. The exact text is
preserved without a new model call.

```bash
mustard import-baseline \
  --records /work/external-method/records.json \
  --manifest /work/physad/manifest.json \
  --source external-method-name \
  --out /work/external-method/predictions.json
```

The importer validates test coverage, duplicates and supplied labels against the
manifest. Records must carry real video IDs; do not infer them from list position.

Use the resulting predictions with `mustard pairwise`. If all records have scores,
use `mustard evaluate` against the same manifest. Scores and prose are external
artifacts and are not copied into this repository.
