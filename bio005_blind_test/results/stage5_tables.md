<!-- T1 per run -->
| Run | K | Crit C (run) | Mixing | ARI CAMS | Null mean | Null SD | p | ARI AGIL | p  | ARI Miller | p   |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C01 openai run1 | 65 | fail | 0.02 | 0.065 | 0.000 | 0.004 | 0.0001 | 0.028 | 0.0001 | 0.067 | 0.0001 |
| C01 openai run2 | 103 | fail | 0.02 | 0.045 | -0.000 | 0.004 | 0.0001 | 0.026 | 0.0001 | 0.063 | 0.0001 |
| C01 openai run3 | 81 | fail | 0.02 | 0.054 | -0.000 | 0.004 | 0.0001 | 0.026 | 0.0001 | 0.073 | 0.0001 |
| C02 google run1 | 10 | partial | 0.67 | 0.186 | -0.000 | 0.008 | 0.0001 | 0.043 | 0.0001 | 0.153 | 0.0001 |
| C02 google run2 | 13 | fail | 0.65 | 0.168 | -0.000 | 0.008 | 0.0001 | 0.019 | 0.0121 | 0.099 | 0.0001 |
| C02 google run3 | 12 | fail | 0.00 | 0.172 | 0.000 | 0.007 | 0.0001 | 0.076 | 0.0001 | 0.089 | 0.0001 |
| C03 xai run1 | 18 | fail | 0.00 | 0.173 | 0.000 | 0.008 | 0.0001 | 0.069 | 0.0001 | 0.065 | 0.0001 |
| C03 xai run2 | 18 | fail | 0.00 | 0.157 | 0.000 | 0.007 | 0.0001 | 0.084 | 0.0001 | 0.080 | 0.0001 |
| C03 xai run3 | 16 | fail | 0.00 | 0.204 | -0.000 | 0.009 | 0.0001 | 0.084 | 0.0001 | 0.066 | 0.0001 |
| C04 anthropic run1 | 21 | fail | 0.31 | 0.143 | -0.000 | 0.007 | 0.0001 | 0.065 | 0.0001 | 0.096 | 0.0001 |
| C04 anthropic run2 | 20 | fail | 0.21 | 0.185 | 0.000 | 0.007 | 0.0001 | 0.063 | 0.0001 | 0.122 | 0.0001 |
| C04 anthropic run3 | 25 | fail | 0.18 | 0.151 | -0.000 | 0.007 | 0.0001 | 0.072 | 0.0001 | 0.102 | 0.0001 |

<!-- T2 per provider -->
| Provider | K per run | Median K | Crit C | Mean mixing | Mean ARI CAMS | Mean ARI AGIL | Mean ARI Miller | Runs passing A (CAMS) | Within-provider pairwise ARI | Weak consensus (<0.20) |
|---|---|---|---|---|---|---|---|---|---|---|
| anthropic | 21, 20, 25 | 21 | fail | 0.23 | 0.160 | 0.066 | 0.107 | 0 of 3 | 0.668 | no |
| google | 10, 13, 12 | 12 | fail | 0.44 | 0.175 | 0.046 | 0.114 | 0 of 3 | 0.306 | no |
| openai | 65, 103, 81 | 81 | fail | 0.02 | 0.055 | 0.027 | 0.068 | 0 of 3 | 0.703 | no |
| xai | 18, 18, 16 | 18 | fail | 0.00 | 0.178 | 0.079 | 0.070 | 1 of 3 | 0.661 | no |

<!-- T3 consensus vs keys -->
| Consensus cut | Key | ARI | Null mean | Null SD | Null 95th | p |
|---|---|---|---|---|---|---|
| 6 | CAMS | 0.144 | -0.000 | 0.010 | 0.018 | 0.0001 |
| 6 | AGIL | 0.036 | 0.000 | 0.010 | 0.018 | 0.0025 |
| 6 | Miller | 0.050 | -0.000 | 0.007 | 0.013 | 0.0001 |
| 8 | CAMS | 0.174 | -0.000 | 0.010 | 0.018 | 0.0001 |
| 8 | AGIL | 0.055 | 0.000 | 0.009 | 0.017 | 0.0001 |
| 8 | Miller | 0.072 | -0.000 | 0.008 | 0.014 | 0.0001 |
| 10 | CAMS | 0.204 | -0.000 | 0.009 | 0.016 | 0.0001 |
| 10 | AGIL | 0.063 | 0.000 | 0.008 | 0.014 | 0.0001 |
| 10 | Miller | 0.075 | 0.000 | 0.008 | 0.014 | 0.0001 |

<!-- T4a pairwise summary -->
| Set | Mean pairwise ARI | Pairs below 0.20 | Weak consensus (mean < 0.20) |
|---|---|---|---|
| All 66 run pairs | 0.348 | 15 of 66 | no |
| Within provider (12 pairs) | 0.585 | 0 of 12 | no |
| Across providers (54 pairs) | 0.295 | 15 of 54 | no |

<!-- T4b pairwise by provider pairing -->
| Provider pairing | Mean ARI | Min | Max | Pairs |
|---|---|---|---|---|
| anthropic (within) | 0.668 | 0.581 | 0.749 | 3 |
| anthropic x google | 0.329 | 0.181 | 0.522 | 9 |
| anthropic x openai | 0.327 | 0.259 | 0.387 | 9 |
| anthropic x xai | 0.444 | 0.368 | 0.523 | 9 |
| google (within) | 0.306 | 0.213 | 0.442 | 3 |
| google x openai | 0.141 | 0.092 | 0.249 | 9 |
| google x xai | 0.280 | 0.142 | 0.526 | 9 |
| openai (within) | 0.703 | 0.668 | 0.742 | 3 |
| openai x xai | 0.251 | 0.183 | 0.310 | 9 |
| xai (within) | 0.661 | 0.584 | 0.754 | 3 |

<!-- T5 nesting per provider (exploratory) -->
| Provider | Key | Homogeneity | Null mean | Excess | Mean z | Purity | Purity null |
|---|---|---|---|---|---|---|---|
| anthropic | CAMS | 0.544 | 0.230 | 0.315 | 16.30 | 0.628 | 0.361 |
| anthropic | AGIL | 0.399 | 0.159 | 0.240 | 10.13 | 0.667 | 0.491 |
| anthropic | Miller | 0.470 | 0.334 | 0.136 | 10.34 | 0.394 | 0.255 |
| google | CAMS | 0.417 | 0.121 | 0.296 | 18.03 | 0.535 | 0.317 |
| google | AGIL | 0.211 | 0.079 | 0.131 | 7.28 | 0.557 | 0.449 |
| google | Miller | 0.349 | 0.199 | 0.150 | 11.06 | 0.330 | 0.203 |
| openai | CAMS | 0.798 | 0.606 | 0.192 | 12.02 | 0.798 | 0.589 |
| openai | AGIL | 0.746 | 0.531 | 0.214 | 8.40 | 0.830 | 0.674 |
| openai | Miller | 0.768 | 0.683 | 0.085 | 9.92 | 0.657 | 0.522 |
| xai | CAMS | 0.470 | 0.185 | 0.285 | 15.32 | 0.587 | 0.343 |
| xai | AGIL | 0.387 | 0.123 | 0.264 | 12.07 | 0.661 | 0.473 |
| xai | Miller | 0.378 | 0.282 | 0.095 | 7.14 | 0.326 | 0.234 |

<!-- T6 nesting of consensus 8 (exploratory) -->
| Key (consensus cut at 8) | Homogeneity | Null mean | z | Purity | Purity null | p (homogeneity) |
|---|---|---|---|---|---|---|
| CAMS | 0.344 | 0.080 | 18.48 | 0.483 | 0.300 | 0.0001 |
| AGIL | 0.176 | 0.052 | 8.26 | 0.550 | 0.431 | 0.0001 |
| Miller | 0.256 | 0.141 | 9.21 | 0.272 | 0.183 | 0.0001 |

<!-- T7 per-node F1 -->
| CAMS function | F1 of matched consensus group |
|---|---|
| Lore | 0.45 |
| Flow | 0.49 |
| Craft | 0.56 |
| Stewards | 0.26 |
| Archive | 0.46 |
| Helm | 0.46 |
| Shield | 0.60 |
| Hands | 0.09 |

<!-- T8 consensus groups by domain -->
| Consensus group | Items | Cell | Colony | Institution | Domain entropy |
|---|---|---|---|---|---|
| 1 | 15 | 0.00 | 1.00 | 0.00 | -0.00 |
| 2 | 18 | 1.00 | 0.00 | 0.00 | -0.00 |
| 3 | 26 | 0.65 | 0.31 | 0.04 | 0.70 |
| 4 | 19 | 0.00 | 1.00 | 0.00 | -0.00 |
| 5 | 7 | 0.00 | 0.00 | 1.00 | -0.00 |
| 6 | 52 | 0.00 | 0.00 | 1.00 | -0.00 |
| 7 | 17 | 0.00 | 1.00 | 0.00 | -0.00 |
| 8 | 26 | 0.96 | 0.04 | 0.00 | 0.15 |
