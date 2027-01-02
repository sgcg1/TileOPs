## Manifest status

![ops](https://img.shields.io/badge/ops-218-blue) ![implemented](https://img.shields.io/badge/implemented-218%20%2F%20218%20%28100%25%29-brightgreen) ![spec--only](https://img.shields.io/badge/spec--only-0-orange)

### Per-family coverage

| Family | Implemented | Spec-only | Total | Progress | Workloads |
| --- | ---: | ---: | ---: | --- | ---: |
| `attention` | 25 | 0 | 25 | `██████████` 100% | 241 |
| `convolution` | 3 | 0 | 3 | `██████████` 100% | 43 |
| `elementwise` | 66 | 0 | 66 | `██████████` 100% | 238 |
| `fft` | 1 | 0 | 1 | `██████████` 100% | 10 |
| `gemm` | 8 | 0 | 8 | `██████████` 100% | 225 |
| `indexing` | 3 | 0 | 3 | `██████████` 100% | 24 |
| `linear_attention` | 11 | 0 | 11 | `██████████` 100% | 309 |
| `mamba` | 10 | 0 | 10 | `██████████` 100% | 47 |
| `moe` | 13 | 0 | 13 | `██████████` 100% | 127 |
| `norm` | 13 | 0 | 13 | `██████████` 100% | 101 |
| `pool` | 13 | 0 | 13 | `██████████` 100% | 44 |
| `quantization` | 11 | 0 | 11 | `██████████` 100% | 66 |
| `reduction` | 19 | 0 | 19 | `██████████` 100% | 108 |
| `rope` | 6 | 0 | 6 | `██████████` 100% | 31 |
| `sampling` | 6 | 0 | 6 | `██████████` 100% | 40 |
| `sequence_modeling` | 9 | 0 | 9 | `██████████` 100% | 33 |
| `transform` | 1 | 0 | 1 | `██████████` 100% | 6 |

### Spec coverage

| Field | Coverage |
| --- | ---: |
| `ref_api` | 212 / 218 (97%) |
| `roofline` (func or flops) | 218 / 218 (100%) |

**Workloads:** 1693 total — 7.77 per implemented op.

### Conformance gaps

- Implemented ops without `roofline`: **0**
- Implemented ops without `workloads`: **0**
- Implemented ops with fewer than two workloads: **0**
