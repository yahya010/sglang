| workload | native (ring default) | HiDraft, this commit (resident) | Δ | identical output |
|---|---:|---:|---:|:-:|
| quote from a 16K document | 891 (13.01) | 907 (13.16) | +2% | yes |
| quote from a 32K document | 347 (5.14) | 415 (6.11) | +19% | yes |
| code edit over 16K of source | 293 (4.27) | 540 (7.82) | +84% | yes |
| code edit over 32K of source | 275 (4.06) | 527 (7.76) | +91% | yes |