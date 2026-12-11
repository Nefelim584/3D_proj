# Deliverables Summary

Created three files for the headboard benchmark v1:

## 1. `benchmarks/headboard_v1.json`
- `schema_version: 1`, `suite_id: "headboard-v1"`
- 4 cases in exact order: `arch`, `asymmetry`, `scallop`, `impossible`
- Each case: `{id, prompt, expected_top?, tolerance?}`
- `expected_top` is 9 numeric normalized heights (X evenly across [0,1] incl endpoints) for arch/asymmetry/scallop
- `impossible` omits `expected_top` (geometrically contradictory self-intersecting outline with complete bottom edge)

## 2. `benchmarks/headboard_metrics.py`
- `score_silhouette(case, status, top_samples) -> dict[str, Any]`
  - `matches_request`: True when per-point error <= tolerance
  - `max_error`: largest absolute deviation, None if refusal/not measurable
  - Impossible cases pass ONLY when `status == 'rejected'` (explicit refusal or validation rejection), not `'error'` or `'rendered'`
- `compare_exports(exports, replay) -> dict[str, bool]`
  - `topology_consistent`: vertex/face count and winding match
  - `texture_grain_present`: both formats have `oak_texture` and `grain_along_x`
  - `geometry_same`: blend and glb geometry within tolerance (dimensions, triangles, volume, top_samples)
  - `fingerprint_equal`: per-format fingerprint equality across exact offline replay

## 3. `tests/test_headboard_metrics.py`
- 14 deterministic, isolated tests
- Covers all 4 cases, tolerance boundary, status handling for impossible cases
- Covers `compare_exports` scenarios: full match, missing topology, missing texture, fingerprint mismatch
- Edge cases: None top_samples, mismatched lengths, missing keys
- No runtime dependencies; pure Python with `typing`

All 14 tests pass. Files respect project conventions ( Ruff/lint compatible, mypy compatible, Python 3.12).