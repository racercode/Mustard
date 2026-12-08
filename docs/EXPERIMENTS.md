# Phys-AD experiment recipes

Commands for the paper's Phys-AD experiments. Each script takes an input manifest
and a work directory, and an optional Ollama host (default
`http://127.0.0.1:11434`). No results or generated patterns are bundled; see
[reproduction notes](REPRODUCIBILITY.md) for expected run-to-run variation.

## Full method

```bash
bash scripts/run_physad.sh /work/physad/manifest.json /work/physad/full
```

This command selects normal references, extracts patterns, runs test inference,
and computes AUROC. The work directory records the exact manifest, effective
configuration, model digests, reference IDs/input hashes, runtime, predictions,
and metrics. A directory belonging to a different experiment is rejected;
repeating the same experiment resumes validated calls from its cache.

## Modality ablations

```bash
bash scripts/run_ablations.sh /work/physad/manifest.json /work/physad/ablations
```

| Recipe | Inference inputs | Induced patterns | Evaluated explanation |
|---|---|---|---|
| raw | Raw-frame descriptions | Static, position-wise | Single-source reasoning, explicitly recorded |
| trajectory | Arrow-frame descriptions | Dynamic, position-wise | Single-source reasoning, explicitly recorded |
| raw_flow | Raw descriptions and flow reasoning | Flow | Final Explanation |
| trajectory_flow | Trajectory reasoning and flow reasoning | Dynamic and flow | Final Explanation |
| full | Raw descriptions, trajectory reasoning and flow reasoning | Dynamic and flow | Final Explanation |

All five use the same keyframe configuration, frame budget, and category-specific
normal-reference selection. Reference IDs remain stable when running a category
subset or a different modality combination. Omitted modalities do not generate
model calls. External input manifests retain a shared four-input contract even
when a recipe does not consume every modality.

Two-source fusion prompts describe only the sources that are present.
Single-source runs have no fusion step; their pattern reasoning is used directly
as the explanation.

## Frame-selection comparison

```bash
bash scripts/run_selection_comparison.sh /work/physad/manifest.json /work/physad/selection
```

The paper's keyframe-selection ablation (Sec. 4.3, uniform 0.509 vs. flow-guided
0.534 AUC) uses raw-frame pattern reasoning. The script runs that comparison as
`configs/ablations/raw_uniform.json` vs. `configs/ablations/raw.json`; the keyframe
variant is the same run as the raw-only row of Table 4.

It then applies the same direct-Qwen video question to eight raw frames selected by
uniform sampling or flow-guided keyframe selection. This is a direct MLLM baseline
without pattern extraction (the Qwen2.5-VL-7B column of Table 1), not part of the
paper's ablation. The uniform rule is `step=(T-1)//7`.

## Explanation metrics

Run judging explicitly after generating predictions; experiment runners do not
start paid judging automatically.

```bash
mustard paeval --predictions /work/physad/full/predictions.json \
  --labels /data/correct_ground_truth.json \
  --work /work/physad/judge-cache --out /work/physad/full/paeval.json

mustard pairwise --predictions /work/physad/full/predictions.json \
  --baseline /work/physad/selection/qwen_uniform/predictions.json \
  --labels /data/correct_ground_truth.json \
  --work /work/physad/judge-cache --out /work/physad/qwen-pairwise.json
```

Set OPENAI_API_KEY in your environment. Both metrics default to the GPT-4o
snapshot used in the paper (`gpt-4o-2024-08-06`). The full model is evaluated using Final Explanation;
normalized single-source/baseline records explicitly identify their explanation
source. Missing full-model Final Explanation never silently falls back to Reasoning.

## Category subsets

`mustard experiment --objects ball gear ...` restricts the run and writes the
restricted manifest into the work directory. If evaluating separately, use that
saved manifest so coverage validation refers to exactly the selected categories.
