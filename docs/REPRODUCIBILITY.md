# Reproduction notes

## What this repository contains

- The full MUSTARD pipeline used in the paper: optical-flow preprocessing,
  flow-guided keyframe selection, Qwen2.5-VL-7B descriptions, position-wise normal
  pattern extraction with Gemma3-12B, pattern reasoning, and evidence fusion.
- Recipes for the Phys-AD modality ablations (Table 4), the keyframe-selection
  ablation (Sec. 4.3), and the direct Qwen2.5-VL-7B baseline.
- PAEval and pairwise LLM-as-a-judge evaluation with GPT-4o (`gpt-4o-2024-08-06`).

No datasets, model weights, generated patterns, predictions, or results are bundled.
IPAD (Table 2) is not yet included.

## Expected variation

MUSTARD is training-free, but its outputs come from LLM generations. Exact numbers
can differ from the paper with different Ollama versions, model digests, hardware,
or normal reference videos. To keep runs comparable:

- Normal references (N = 30 per category) are selected with a fixed seed derived
  from `seed` in the config and the category name, and their IDs and input hashes
  are saved in the pattern artifact.
- Ollama model tags are resolved to digests; inference refuses patterns extracted
  with different models or caption options.
- Optical-flow preprocessing options are saved in `preprocessing.json` and must
  match on reruns.

## Implementation details worth knowing

- Normal patterns: each of the 8 keyframe positions is consolidated across the
  reference videos with one LLM call, and the 8 position patterns are joined in
  temporal order to form the trajectory normal pattern. Flow-curve descriptions
  are consolidated into a single 13-field pattern.
- Optical-flow defaults follow the paper (Sec. 4.1): 80 × 50 grid, 600 ranked
  active points, 10 most active + 40 by Farthest Point Sampling, 12-frame trails,
  and a per-frame mean flow magnitude curve.
- Fusion removes per-modality score lines before combining evidence. The full
  model is evaluated on its `Final Explanation:` field.
- Model responses are validated before caching: a missing or out-of-range score,
  or a missing `Final Explanation:`, is treated as a failed call and retried on
  the next run rather than cached.
- AUROC requires every test sample in the manifest to have a prediction.
