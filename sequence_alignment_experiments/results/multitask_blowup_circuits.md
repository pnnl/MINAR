# Diagnosing the OOD blow-ups with circuits on the blown pairs

Seed 0, decayed checkpoints, zero corruption. For every case (config, task) the circuits are found on the blown test pairs among test 0-99 and ablated (weights zeroed) from the full model. *Diagnoses* = no blown pair left among the scoring pairs (test 0-99) and the held-out pairs (test 100-199), and val agreement with the full model >= 0.99 on all three tasks. Weight is plain |w| (the same order for every case). Circuit sizes are edges after pruning.

## Blown-pair scores

### Diagnosed? (smallest circuit, edges; min val agreement)

| config | task | blown (scoring + held out) | weight | weight_grad | EAP | EAP-IG |
|---|---|---|---|---|---|---|
| `lam3e-05_a0.25_wb` | NW | 39 + 34 | no | no | no | no |
| `lam3e-05_a0.5_wb` | LCS | 17 + 11 | no | no | no | no |
| `lam0.0001_a0.5_wb` | NW | 13 + 10 | no | no | no | no |
| `lam0.0001_a0.75_wb` | LCS | 30 + 28 | no | no | no | no |
| `lam0.0001_a0.75_wb` | SW | 33 + 24 | no | no | no | no |
| `lam0.0001_a0.25_wb` | NW | 41 + 31 | no | no | no | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | 17 + 19 | no | no | no | no |
| `lam3e-05_a0.75_wb` | NW | 1 + 1 | no | no | no | no |
| `lam0_wd0.003_sel` | NW | 11 + 2 | no | no | no | no |
| `sw_full_seed2` | SW | 29 + 31 | no | no | no | no |
| `nw_full_seed4` | NW | 38 + 25 | no | no | no | no |
| `nw_full_seed1` | NW | 20 + 15 | no | no | no | no |

### Trade-off

Best fraction of blown pairs fixed (scoring / held out) by a circuit that keeps val agreement >= 0.99 on all tasks, with its size; then the first circuit that fixes every blown pair: its size, min val agreement, and agreement on the unblown test pairs (LCS / SW / NW).

| config | task | method | fixed with val ok | size | first all fixed: size | min val agr. | unblown test agr. |
|---|---|---|---|---|---|---|---|
| `lam3e-05_a0.25_wb` | NW | weight | 0.00 / 0.00 | 0 | never | – | – |
| `lam3e-05_a0.25_wb` | NW | weight_grad | 0.00 / 0.00 | 0 | 155 | 0.0637 | 0.164 / 0.283 / 0.034 |
| `lam3e-05_a0.25_wb` | NW | EAP | 0.00 / 0.00 | 0 | 12 | 0.1125 | 0.997 / 0.903 / 0.041 |
| `lam3e-05_a0.25_wb` | NW | EAP-IG | 0.00 / 0.00 | 0 | 12 | 0.1125 | 0.997 / 0.903 / 0.041 |
| `lam3e-05_a0.5_wb` | LCS | weight | 0.00 / 0.00 | 0 | 48 | 0.1043 | 0.313 / 0.199 / 0.036 |
| `lam3e-05_a0.5_wb` | LCS | weight_grad | 0.00 / 0.00 | 0 | 10 | 0.2822 | 0.215 / 0.293 / 0.170 |
| `lam3e-05_a0.5_wb` | LCS | EAP | 0.00 / 0.00 | 0 | 24 | 0.1594 | 0.225 / 0.276 / 0.043 |
| `lam3e-05_a0.5_wb` | LCS | EAP-IG | 0.00 / 0.00 | 0 | 29 | 0.1404 | 0.177 / 0.243 / 0.040 |
| `lam0.0001_a0.5_wb` | NW | weight | 0.00 / 0.00 | 0 | 7 | 0.5652 | 0.214 / 0.239 / 0.306 |
| `lam0.0001_a0.5_wb` | NW | weight_grad | 0.00 / 0.00 | 0 | 18 | 0.2933 | 0.279 / 0.336 / 0.159 |
| `lam0.0001_a0.5_wb` | NW | EAP | 0.00 / 0.00 | 0 | 2 | 0.4453 | 0.374 / 0.330 / 0.151 |
| `lam0.0001_a0.5_wb` | NW | EAP-IG | 0.00 / 0.00 | 0 | 2 | 0.4453 | 0.374 / 0.330 / 0.151 |
| `lam0.0001_a0.75_wb` | LCS | weight | 0.00 / – | – | never | – | – |
| `lam0.0001_a0.75_wb` | LCS | weight_grad | 0.00 / 0.00 | 0 | 4 | 0.5683 | 0.192 / 0.267 / 0.998 |
| `lam0.0001_a0.75_wb` | LCS | EAP | 0.00 / 0.00 | 0 | 5 | 0.3086 | 0.273 / 0.282 / 0.096 |
| `lam0.0001_a0.75_wb` | LCS | EAP-IG | 0.00 / – | – | 5 | 0.5395 | 0.184 / 0.307 / 0.996 |
| `lam0.0001_a0.75_wb` | SW | weight | 0.00 / – | – | never | – | – |
| `lam0.0001_a0.75_wb` | SW | weight_grad | 0.15 / 0.17 | 4 | never | – | – |
| `lam0.0001_a0.75_wb` | SW | EAP | 0.00 / 0.00 | 0 | never | – | – |
| `lam0.0001_a0.75_wb` | SW | EAP-IG | 0.00 / 0.00 | 0 | never | – | – |
| `lam0.0001_a0.25_wb` | NW | weight | 0.00 / 0.00 | 0 | 41 | 0.0893 | 0.121 / 0.213 / 0.031 |
| `lam0.0001_a0.25_wb` | NW | weight_grad | 0.00 / 0.00 | 0 | 64 | 0.1195 | 0.568 / 0.538 / 0.065 |
| `lam0.0001_a0.25_wb` | NW | EAP | 0.00 / 0.00 | 0 | 9 | 0.2180 | 0.955 / 0.991 / 0.126 |
| `lam0.0001_a0.25_wb` | NW | EAP-IG | 0.00 / 0.00 | 0 | 8 | 0.1828 | 0.961 / 0.990 / 0.116 |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | weight | 0.00 / 0.00 | 0 | never | – | – |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | weight_grad | 0.00 / 0.00 | 0 | 10 | 0.2381 | 0.202 / 0.240 / 0.128 |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | EAP | 0.00 / 0.00 | 0 | 14 | 0.2085 | 0.173 / 0.242 / 0.107 |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | EAP-IG | 0.00 / 0.00 | 0 | 15 | 0.2097 | 0.159 / 0.236 / 0.107 |
| `lam3e-05_a0.75_wb` | NW | weight | 0.00 / 0.00 | 0 | 10 | 0.6805 | 0.264 / 0.473 / 0.320 |
| `lam3e-05_a0.75_wb` | NW | weight_grad | 0.00 / 0.00 | 0 | 45 | 0.1402 | 0.948 / 0.265 / 0.077 |
| `lam3e-05_a0.75_wb` | NW | EAP | 0.00 / 0.00 | 0 | 11 | 0.1389 | 0.263 / 0.272 / 0.041 |
| `lam3e-05_a0.75_wb` | NW | EAP-IG | 0.00 / 0.00 | 0 | 10 | 0.1681 | 0.987 / 0.272 / 0.106 |
| `lam0_wd0.003_sel` | NW | weight | 0.00 / – | – | never | – | – |
| `lam0_wd0.003_sel` | NW | weight_grad | 0.00 / 0.00 | 0 | 26 | 0.0030 | 0.271 / 0.315 / 0.021 |
| `lam0_wd0.003_sel` | NW | EAP | 0.00 / 0.00 | 0 | 49 | 0.0834 | 0.305 / 0.324 / 0.034 |
| `lam0_wd0.003_sel` | NW | EAP-IG | 0.00 / 0.00 | 0 | 47 | 0.0428 | 0.270 / 0.309 / 0.051 |
| `sw_full_seed2` | SW | weight | 0.00 / 0.00 | 0 | never | – | – |
| `sw_full_seed2` | SW | weight_grad | 0.00 / 0.00 | 0 | 32 | 0.5563 | 0.253 |
| `sw_full_seed2` | SW | EAP | 0.00 / 0.00 | 0 | 30 | 0.5392 | 0.246 |
| `sw_full_seed2` | SW | EAP-IG | 0.00 / 0.00 | 0 | 29 | 0.5413 | 0.248 |
| `nw_full_seed4` | NW | weight | 0.00 / – | – | never | – | – |
| `nw_full_seed4` | NW | weight_grad | 0.00 / 0.00 | 0 | 21 | 0.3779 | 0.082 |
| `nw_full_seed4` | NW | EAP | 0.00 / 0.00 | 0 | 16 | 0.4472 | 0.145 |
| `nw_full_seed4` | NW | EAP-IG | 0.00 / 0.00 | 0 | 15 | 0.4425 | 0.142 |
| `nw_full_seed1` | NW | weight | 0.00 / 0.07 | 2 | never | – | – |
| `nw_full_seed1` | NW | weight_grad | 0.00 / 0.00 | 0 | 17 | 0.0905 | 0.055 |
| `nw_full_seed1` | NW | EAP | 0.00 / 0.00 | 0 | 50 | 0.0877 | 0.034 |
| `nw_full_seed1` | NW | EAP-IG | 0.00 / 0.00 | 0 | 7 | 0.2815 | 0.053 |

## Contrastive scores (fallback)

### Diagnosed? (smallest circuit, edges; min val agreement)

| config | task | blown (scoring + held out) | weight | weight_grad | EAP | EAP-IG |
|---|---|---|---|---|---|---|
| `lam3e-05_a0.25_wb` | NW | 39 + 34 | (as blown) | no | no | no |
| `lam3e-05_a0.5_wb` | LCS | 17 + 11 | (as blown) | no | no | no |
| `lam0.0001_a0.5_wb` | NW | 13 + 10 | (as blown) | no | no | no |
| `lam0.0001_a0.75_wb` | LCS | 30 + 28 | (as blown) | no | no | no |
| `lam0.0001_a0.75_wb` | SW | 33 + 24 | (as blown) | no | no | no |
| `lam0.0001_a0.25_wb` | NW | 41 + 31 | (as blown) | no | no | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | 17 + 19 | (as blown) | no | no | no |
| `lam3e-05_a0.75_wb` | NW | 1 + 1 | (as blown) | no | **yes**, 5 (0.9908) | **yes**, 4 (0.9941) |
| `lam0_wd0.003_sel` | NW | 11 + 2 | (as blown) | no | no | no |
| `sw_full_seed2` | SW | 29 + 31 | (as blown) | no | no | no |
| `nw_full_seed4` | NW | 38 + 25 | (as blown) | no | no | no |
| `nw_full_seed1` | NW | 20 + 15 | (as blown) | no | no | no |

### Trade-off

Best fraction of blown pairs fixed (scoring / held out) by a circuit that keeps val agreement >= 0.99 on all tasks, with its size; then the first circuit that fixes every blown pair: its size, min val agreement, and agreement on the unblown test pairs (LCS / SW / NW).

| config | task | method | fixed with val ok | size | first all fixed: size | min val agr. | unblown test agr. |
|---|---|---|---|---|---|---|---|
| `lam3e-05_a0.25_wb` | NW | weight_grad | 0.00 / 0.00 | 0 | 31 | 0.2610 | 0.726 / 0.845 / 0.081 |
| `lam3e-05_a0.25_wb` | NW | EAP | 0.00 / 0.00 | 0 | never | – | – |
| `lam3e-05_a0.25_wb` | NW | EAP-IG | 0.00 / 0.00 | 0 | 3 | 0.5342 | 0.532 / 0.758 / 0.120 |
| `lam3e-05_a0.5_wb` | LCS | weight_grad | 0.00 / 0.00 | 0 | 31 | 0.2274 | 0.598 / 0.461 / 0.051 |
| `lam3e-05_a0.5_wb` | LCS | EAP | 0.00 / 0.00 | 0 | 14 | 0.4455 | 0.472 / 0.466 / 0.076 |
| `lam3e-05_a0.5_wb` | LCS | EAP-IG | 0.00 / 0.00 | 0 | 7 | 0.6264 | 0.492 / 0.460 / 0.144 |
| `lam0.0001_a0.5_wb` | NW | weight_grad | 0.00 / 0.00 | 0 | 32 | 0.1939 | 0.186 / 0.224 / 0.063 |
| `lam0.0001_a0.5_wb` | NW | EAP | 0.00 / 0.00 | 0 | 3 | 0.3152 | 0.360 / 0.327 / 0.049 |
| `lam0.0001_a0.5_wb` | NW | EAP-IG | 0.00 / 0.00 | 0 | 2 | 0.4453 | 0.374 / 0.330 / 0.151 |
| `lam0.0001_a0.75_wb` | LCS | weight_grad | 0.10 / 0.11 | 2 | never | – | – |
| `lam0.0001_a0.75_wb` | LCS | EAP | 0.00 / 0.00 | 0 | never | – | – |
| `lam0.0001_a0.75_wb` | LCS | EAP-IG | 0.00 / – | – | never | – | – |
| `lam0.0001_a0.75_wb` | SW | weight_grad | 0.15 / 0.17 | 4 | never | – | – |
| `lam0.0001_a0.75_wb` | SW | EAP | 0.00 / 0.00 | 0 | never | – | – |
| `lam0.0001_a0.75_wb` | SW | EAP-IG | 0.00 / 0.00 | 0 | never | – | – |
| `lam0.0001_a0.25_wb` | NW | weight_grad | 0.00 / 0.00 | 0 | 21 | 0.2513 | 0.409 / 0.358 / 0.092 |
| `lam0.0001_a0.25_wb` | NW | EAP | 0.00 / 0.00 | 0 | 4 | 0.3920 | 0.995 / 0.993 / 0.232 |
| `lam0.0001_a0.25_wb` | NW | EAP-IG | 0.00 / 0.00 | 0 | 5 | 0.3982 | 0.996 / 0.992 / 0.225 |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | weight_grad | 0.00 / 0.00 | 0 | 10 | 0.6261 | 0.995 / 0.995 / 0.422 |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | EAP | 0.00 / 0.00 | 0 | 8 | 0.5343 | 0.995 / 0.998 / 0.163 |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | EAP-IG | 0.00 / 0.00 | 0 | 30 | 0.1612 | 0.234 / 0.293 / 0.041 |
| `lam3e-05_a0.75_wb` | NW | weight_grad | 0.00 / 0.00 | 0 | 3 | 0.9885 | 0.770 / 0.844 / 0.900 |
| `lam3e-05_a0.75_wb` | NW | EAP | 1.00 / 1.00 | 5 | 5 | 0.9908 | 0.980 / 0.940 / 0.994 |
| `lam3e-05_a0.75_wb` | NW | EAP-IG | 1.00 / 1.00 | 4 | 4 | 0.9941 | 0.983 / 0.970 / 0.998 |
| `lam0_wd0.003_sel` | NW | weight_grad | 0.00 / 0.00 | 0 | 37 | 0.0995 | 0.264 / 0.300 / 0.084 |
| `lam0_wd0.003_sel` | NW | EAP | 0.00 / 0.00 | 0 | 9 | 0.2957 | 0.293 / 0.316 / 0.170 |
| `lam0_wd0.003_sel` | NW | EAP-IG | 0.00 / 0.00 | 0 | 17 | 0.0087 | 0.277 / 0.316 / 0.035 |
| `sw_full_seed2` | SW | weight_grad | 0.00 / 0.00 | 0 | 119 | 0.5288 | 0.239 |
| `sw_full_seed2` | SW | EAP | 0.00 / 0.00 | 0 | 35 | 0.5347 | 0.243 |
| `sw_full_seed2` | SW | EAP-IG | 0.00 / 0.00 | 0 | 42 | 0.5913 | 0.275 |
| `nw_full_seed4` | NW | weight_grad | 0.55 / 0.48 | 8 | 93 | 0.4265 | 0.140 |
| `nw_full_seed4` | NW | EAP | 0.00 / 0.00 | 0 | 79 | 0.4441 | 0.145 |
| `nw_full_seed4` | NW | EAP-IG | 0.34 / 0.40 | 2 | 66 | 0.4617 | 0.167 |
| `nw_full_seed1` | NW | weight_grad | 0.10 / 0.07 | 2 | 27 | 0.1888 | 0.027 |
| `nw_full_seed1` | NW | EAP | 0.00 / 0.00 | 0 | 29 | 0.2073 | 0.075 |
| `nw_full_seed1` | NW | EAP-IG | 0.65 / 0.93 | 2 | 83 | 0.5502 | 0.182 |

## Earlier val-preserving ablation edges in the blown-pair orders

Edges found by the constrained search of diagnose_blowup_multitask.py ("safe"); rank = position in each method's greedy order on the blown pairs (1 = first).

| config | task | edges | removes the blow-up | weight | weight_grad | EAP | EAP-IG |
|---|---|---|---|---|---|---|---|
| `lam3e-05_a0.25_wb` | NW | h.56 → upd0.18, upd0.30 → upd1.10 | True | 1179, 3304 | 749, 2 | 107, 118 | 109, 121 |
| `lam3e-05_a0.5_wb` | LCS | edge_attr.2 → msg0.3, upd0.13 → upd1.17, emb.7 → upd0.13, emb.59 → upd0.1 | False | 353, 112, 194, 720 | 740, 76, 139, 128 | 150, 17, 1451, 61 | 176, 22, 1203, 83 |
| `lam0.0001_a0.5_wb` | NW | upd0.21 → upd1.33 | True | 1317 | 3 | 39 | 40 |
| `lam0.0001_a0.75_wb` | LCS | h.9 → upd0.25 | False | 430 | 143 | 116 | 122 |

## Single-edge ablation within the identified circuits

Identified circuit = the first circuit of the method that leaves no blown pair (else the largest one evaluated). Its edges are walked in the method's own order, each ablated on top of the edges kept so far; an edge is kept when val agreement stays >= 0.99 on all tasks and the blow-up on the scoring pairs shrinks; the walk stops once no scoring pair is blown. Tried = edges tried until then (val ok = how many of those trials kept val >= 0.99). Held-out pairs are not used for the selection. Unblown test agreement: LCS / SW / NW.

| config | task | ranking | method | circuit (fixes all?) | tried (val ok) | kept edges (rank) | blown left (scoring + held out) | min val agr. | unblown test agr. | diagnoses |
|---|---|---|---|---|---|---|---|---|---|---|
| `lam3e-05_a0.25_wb` | NW | blown | weight | 48 (no) | 48 (6) | emb.5 → upd0.18 (4), upd0.20 → upd1.56 (49) | 32/39 + 28/34 | 0.9974 | 0.986 / 0.961 / 0.986 | no |
| `lam3e-05_a0.25_wb` | NW | blown | weight_grad | 155 (yes) | 2 (1) | upd0.30 → upd1.10 (2) | 0/39 + 0/34 | 1.0000 | 1.000 / 1.000 / 0.910 | **yes** |
| `lam3e-05_a0.25_wb` | NW | blown | EAP | 12 (yes) | 12 (0) | – | 39/39 + 34/34 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | blown | EAP-IG | 12 (yes) | 12 (0) | – | 39/39 + 34/34 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | contrast | weight_grad | 31 (yes) | 2 (1) | upd0.30 → upd1.10 (2) | 0/39 + 0/34 | 1.0000 | 1.000 / 1.000 / 0.910 | **yes** |
| `lam3e-05_a0.25_wb` | NW | contrast | EAP | 30 (no) | 12 (2) | h.10 → upd0.3 (18), upd0.30 → upd1.10 (22) | 0/39 + 0/34 | 0.9957 | 0.646 / 0.723 / 0.922 | **yes** |
| `lam3e-05_a0.25_wb` | NW | contrast | EAP-IG | 3 (yes) | 3 (1) | h.10 → upd0.3 (6) | 2/39 + 1/34 | 0.9916 | 0.655 / 0.724 / 0.795 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | weight | 48 (yes) | 48 (7) | upd0.23 → upd1.31 (9), msg0.20 → msg1.12 (20), edge_attr.0 → msg0.20 (21), emb.55 → upd0.26 (30), h.46 → upd0.22 (44) | 9/17 + 8/11 | 0.9930 | 0.852 / 0.963 / 0.968 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | weight_grad | 10 (yes) | 10 (2) | – | 17/17 + 11/11 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | EAP | 24 (yes) | 24 (3) | emb.39 → upd0.1 (6), emb.34 → upd0.17 (43) | 14/17 + 10/11 | 0.9986 | 0.947 / 0.844 / 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | EAP-IG | 29 (yes) | 29 (3) | emb.39 → upd0.1 (6), emb.34 → upd0.17 (43) | 14/17 + 10/11 | 0.9986 | 0.947 / 0.844 / 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | weight_grad | 31 (yes) | 31 (11) | upd0.16 → upd1.46 (18), upd0.21 → upd1.62 (34), upd0.0 → upd1.58 (41), emb.7 → msg0.31 (43), edge_attr.2 → msg0.25 (45) | 15/17 + 6/11 | 0.9969 | 0.980 / 0.962 / 0.635 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | EAP | 14 (yes) | 14 (1) | emb.34 → upd0.17 (16) | 13/17 + 9/11 | 0.9986 | 0.979 / 0.842 / 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | EAP-IG | 7 (yes) | 7 (0) | – | 17/17 + 11/11 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | weight | 7 (yes) | 7 (0) | – | 13/13 + 10/10 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | weight_grad | 18 (yes) | 3 (1) | upd0.21 → upd1.33 (3) | 0/13 + 0/10 | 0.9996 | 0.966 / 0.827 / 0.913 | **yes** |
| `lam0.0001_a0.5_wb` | NW | blown | EAP | 2 (yes) | 2 (0) | – | 13/13 + 10/10 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | EAP-IG | 2 (yes) | 2 (0) | – | 13/13 + 10/10 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | weight_grad | 32 (yes) | 3 (2) | upd0.21 → upd1.0 (2), upd0.21 → upd1.33 (3) | 0/13 + 0/10 | 0.9996 | 0.966 / 0.829 / 0.914 | **yes** |
| `lam0.0001_a0.5_wb` | NW | contrast | EAP | 3 (yes) | 3 (0) | – | 13/13 + 10/10 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | EAP-IG | 2 (yes) | 2 (0) | – | 13/13 + 10/10 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | weight | 3 (no) | 3 (0) | – | 30/30 + 28/28 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | weight_grad | 4 (yes) | 4 (2) | msg1.21 → upd0.16 (2), emb.26 → msg0.31 (4) | 25/30 + 25/28 | 1.0000 | 0.950 / 0.894 / 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | EAP | 5 (yes) | 5 (0) | – | 30/30 + 28/28 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | EAP-IG | 5 (yes) | 5 (1) | emb.36 → upd0.10 (2) | 21/30 + 19/28 | 0.9976 | 0.915 / 0.997 / 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | weight_grad | 83 (no) | 83 (61) | upd0.30 → upd1.31 (1), emb.26 → upd0.30 (3), emb.5 → upd0.30 (6), upd0.18 → upd1.23 (12), emb.58 → upd0.18 (16), emb.28 → upd0.16 (21), upd0.10 → upd1.61 (26), emb.28 → upd0.10 (27), upd0.29 → upd1.61 (32), emb.26 → upd0.29 (39), h.27 → msg0.1 (52), h.27 → upd0.29 (55), h.23 → msg0.1 (62), emb.26 → msg0.1 (84), emb.28 → upd0.23 (95) | 19/30 + 19/28 | 0.9985 | 0.986 / 0.899 / 0.986 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | EAP | 6 (no) | 6 (0) | – | 30/30 + 28/28 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | EAP-IG | 14 (no) | 14 (4) | emb.36 → upd0.10 (2), emb.34 → upd0.10 (15) | 20/30 + 23/28 | 0.9949 | 0.898 / 0.996 / 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | weight | 3 (no) | 3 (0) | – | 33/33 + 24/24 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | weight_grad | 15 (no) | 15 (10) | emb.50 → upd0.0 (4), emb.16 → upd0.0 (7), upd0.0 → upd1.27 (21), upd0.0 → upd1.31 (22), h.35 → msg0.1 (23), emb.17 → upd0.0 (25) | 26/33 + 22/24 | 0.9968 | 0.996 / 0.995 / 0.831 | no |
| `lam0.0001_a0.75_wb` | SW | blown | EAP | 4 (no) | 4 (0) | – | 33/33 + 24/24 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | EAP-IG | 9 (no) | 9 (0) | – | 33/33 + 24/24 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | weight_grad | 15 (no) | 15 (10) | emb.50 → upd0.0 (5), emb.15 → upd0.0 (8), emb.16 → upd0.0 (9), h.62 → msg0.1 (13), emb.28 → upd0.0 (16) | 27/33 + 18/24 | 0.9945 | 0.997 / 0.991 / 0.818 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | EAP | 7 (no) | 7 (0) | – | 33/33 + 24/24 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | EAP-IG | 9 (no) | 9 (0) | – | 33/33 + 24/24 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | weight | 41 (yes) | 41 (0) | – | 41/41 + 31/31 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | weight_grad | 64 (yes) | 18 (5) | upd0.30 → upd1.59 (3), upd0.16 → upd1.11 (19) | 0/41 + 0/31 | 0.9988 | 1.000 / 0.853 / 0.914 | **yes** |
| `lam0.0001_a0.25_wb` | NW | blown | EAP | 9 (yes) | 9 (0) | – | 41/41 + 31/31 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | EAP-IG | 8 (yes) | 8 (0) | – | 41/41 + 31/31 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | weight_grad | 21 (yes) | 3 (1) | upd0.30 → upd1.56 (4) | 0/41 + 0/31 | 0.9990 | 0.999 / 0.995 / 0.953 | **yes** |
| `lam0.0001_a0.25_wb` | NW | contrast | EAP | 4 (yes) | 4 (0) | – | 41/41 + 31/31 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | EAP-IG | 5 (yes) | 5 (0) | – | 41/41 + 31/31 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | weight | 12 (no) | 12 (1) | upd0.28 → upd1.11 (8) | 15/17 + 19/19 | 1.0000 | 0.993 / 0.998 / 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | weight_grad | 10 (yes) | 10 (1) | edge_attr.1 → msg0.25 (23) | 8/17 + 14/19 | 1.0000 | 0.997 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | EAP | 14 (yes) | 14 (0) | – | 17/17 + 19/19 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | EAP-IG | 15 (yes) | 15 (0) | – | 17/17 + 19/19 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | weight_grad | 10 (yes) | 10 (1) | h.33 → upd0.0 (13) | 17/17 + 19/19 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | EAP | 8 (yes) | 8 (0) | – | 17/17 + 19/19 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | EAP-IG | 30 (yes) | 30 (1) | upd0.17 → upd1.56 (46) | 10/17 + 9/19 | 0.9921 | 0.995 / 0.931 / 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | weight | 10 (yes) | 10 (2) | – | 1/1 + 1/1 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | weight_grad | 45 (yes) | 39 (7) | upd0.16 → upd1.17 (19), upd0.16 → upd1.18 (28), upd0.30 → upd1.41 (49), upd0.16 → upd1.41 (57) | 0/1 + 0/1 | 1.0000 | 0.999 / 0.943 / 0.871 | **yes** |
| `lam3e-05_a0.75_wb` | NW | blown | EAP | 11 (yes) | 11 (0) | – | 1/1 + 1/1 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | EAP-IG | 10 (yes) | 10 (0) | – | 1/1 + 1/1 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | contrast | weight_grad | 3 (yes) | 2 (2) | h.35 → upd0.26 (18) | 0/1 + 0/1 | 0.9920 | 0.763 / 0.875 / 0.901 | **yes** |
| `lam3e-05_a0.75_wb` | NW | contrast | EAP | 5 (yes) | 1 (1) | upd0.26 → upd1.30 (1) | 0/1 + 0/1 | 0.9975 | 0.984 / 0.977 / 1.000 | **yes** |
| `lam3e-05_a0.75_wb` | NW | contrast | EAP-IG | 4 (yes) | 1 (1) | upd0.26 → upd1.30 (1) | 0/1 + 0/1 | 0.9975 | 0.984 / 0.977 / 1.000 | **yes** |
| `lam0_wd0.003_sel` | NW | blown | weight | 16 (no) | 16 (5) | emb.22 → upd0.5 (11) | 11/11 + 2/2 | 0.9999 | 0.885 / 0.998 / 0.999 | no |
| `lam0_wd0.003_sel` | NW | blown | weight_grad | 26 (yes) | 26 (4) | upd0.21 → upd1.15 (22), upd0.21 → upd1.33 (23) | 4/11 + 0/2 | 1.0000 | 0.983 / 0.986 / 0.818 | no |
| `lam0_wd0.003_sel` | NW | blown | EAP | 49 (yes) | 49 (0) | – | 11/11 + 2/2 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0_wd0.003_sel` | NW | blown | EAP-IG | 47 (yes) | 47 (0) | – | 11/11 + 2/2 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0_wd0.003_sel` | NW | contrast | weight_grad | 37 (yes) | 37 (6) | upd0.21 → upd1.15 (5), upd0.21 → upd1.33 (19) | 4/11 + 0/2 | 1.0000 | 0.983 / 0.986 / 0.818 | no |
| `lam0_wd0.003_sel` | NW | contrast | EAP | 9 (yes) | 9 (0) | – | 11/11 + 2/2 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `lam0_wd0.003_sel` | NW | contrast | EAP-IG | 17 (yes) | 17 (0) | – | 11/11 + 2/2 | 1.0000 | 1.000 / 1.000 / 1.000 | no |
| `sw_full_seed2` | SW | blown | weight | 22 (no) | 22 (10) | upd0.23 → upd1.63 (4), emb.49 → upd0.23 (12), emb.17 → upd0.23 (13) | 23/29 + 25/31 | 0.9902 | 0.920 | no |
| `sw_full_seed2` | SW | blown | weight_grad | 32 (yes) | 32 (9) | upd0.28 → upd1.60 (6), h.27 → upd0.28 (62) | 26/29 + 30/31 | 0.9940 | 0.821 | no |
| `sw_full_seed2` | SW | blown | EAP | 30 (yes) | 30 (1) | upd0.28 → upd1.11 (34) | 28/29 + 30/31 | 0.9962 | 0.854 | no |
| `sw_full_seed2` | SW | blown | EAP-IG | 29 (yes) | 29 (1) | upd0.28 → upd1.11 (34) | 28/29 + 30/31 | 0.9962 | 0.854 | no |
| `sw_full_seed2` | SW | contrast | weight_grad | 119 (yes) | 119 (77) | upd0.28 → upd1.11 (6), h.27 → upd0.28 (21), upd0.8 → upd1.6 (41), h.6 → upd0.1 (50), h.27 → upd0.1 (54), upd0.28 → upd1.4 (72), upd0.1 → upd1.11 (148), emb.52 → upd0.28 (200) | 19/29 + 27/31 | 0.9929 | 0.796 | no |
| `sw_full_seed2` | SW | contrast | EAP | 35 (yes) | 35 (7) | upd0.28 → upd1.11 (6), upd0.8 → upd1.6 (12), upd0.29 → upd1.54 (26), emb.22 → upd0.29 (42) | 21/29 + 26/31 | 0.9907 | 0.773 | no |
| `sw_full_seed2` | SW | contrast | EAP-IG | 42 (yes) | 42 (6) | upd0.8 → upd1.33 (13), upd0.7 → upd1.36 (21), upd0.7 → upd1.35 (39) | 16/29 + 16/31 | 0.9961 | 0.875 | no |
| `nw_full_seed4` | NW | blown | weight | 74 (no) | 74 (45) | upd0.7 → upd1.37 (9), emb.46 → upd0.26 (10), emb.29 → upd0.7 (11), upd0.19 → upd1.12 (17), emb.14 → upd0.19 (18), emb.2 → upd0.19 (19), emb.48 → upd0.19 (20), emb.36 → upd0.19 (21), emb.58 → upd0.19 (22), emb.39 → upd0.19 (23), emb.8 → upd0.17 (29), emb.41 → upd0.19 (43), emb.35 → upd0.19 (49), emb.26 → upd0.19 (50), emb.6 → upd0.19 (71) | 20/38 + 14/25 | 0.9916 | 0.895 | no |
| `nw_full_seed4` | NW | blown | weight_grad | 21 (yes) | 21 (3) | upd0.12 → upd1.13 (104), upd0.12 → upd1.20 (107) | 10/38 + 8/25 | 0.9920 | 0.764 | no |
| `nw_full_seed4` | NW | blown | EAP | 16 (yes) | 16 (4) | upd0.12 → upd1.8 (27) | 14/38 + 11/25 | 0.9987 | 0.850 | no |
| `nw_full_seed4` | NW | blown | EAP-IG | 15 (yes) | 15 (4) | upd0.12 → upd1.8 (21) | 14/38 + 11/25 | 0.9987 | 0.850 | no |
| `nw_full_seed4` | NW | contrast | weight_grad | 93 (yes) | 93 (57) | upd0.9 → upd1.12 (1), upd0.9 → upd1.5 (3), upd0.9 → upd1.17 (6), upd0.9 → upd1.15 (8), upd0.9 → upd1.38 (37), upd0.9 → upd1.57 (46), upd0.9 → upd1.50 (59), upd0.9 → upd1.24 (74), upd0.30 → upd1.5 (134), h.58 → upd0.30 (135), upd0.8 → upd1.16 (141), h.33 → upd0.8 (145), h.23 → upd0.8 (147), h.13 → upd0.8 (149), upd0.8 → upd1.23 (173), upd0.10 → upd1.47 (194), h.33 → upd0.10 (204), h.23 → upd0.10 (205), h.63 → upd0.10 (209), emb.38 → upd0.9 (226), upd0.8 → upd1.20 (236), upd0.30 → upd1.55 (239), h.53 → upd0.10 (240), upd0.8 → upd1.63 (241), h.57 → upd0.30 (243), upd0.10 → upd1.32 (250), upd0.10 → upd1.8 (256), upd0.10 → upd1.30 (258), msg0.28 → msg1.12 (276), h.62 → msg0.28 (277), h.21 → upd0.30 (282), upd0.30 → upd1.46 (300) | 1/38 + 0/25 | 0.9904 | 0.889 | no |
| `nw_full_seed4` | NW | contrast | EAP | 79 (yes) | 70 (23) | upd0.12 → upd1.8 (11), upd0.8 → upd1.23 (35), h.8 → upd0.8 (37), h.20 → upd0.8 (42), upd0.8 → upd1.13 (86), upd0.10 → upd1.33 (97), emb.15 → upd0.8 (122), h.58 → upd0.10 (147), upd0.10 → upd1.32 (157), upd0.12 → upd1.60 (186) | 0/38 + 0/25 | 0.9916 | 0.848 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP-IG | 66 (yes) | 66 (28) | upd0.12 → upd1.37 (5), upd0.12 → upd1.8 (9), upd0.7 → upd1.37 (12), upd0.8 → upd1.23 (23), upd0.12 → upd1.51 (31), h.62 → upd0.8 (35), upd0.12 → upd1.46 (37), upd0.7 → upd1.43 (75), upd0.16 → upd1.5 (91), h.62 → upd0.16 (95), upd0.7 → upd1.17 (97), upd0.12 → upd1.60 (100) | 3/38 + 0/25 | 0.9903 | 0.793 | no |
| `nw_full_seed1` | NW | blown | weight | 49 (no) | 32 (14) | emb.26 → upd0.8 (2), emb.37 → upd0.7 (7), emb.5 → upd0.7 (8), emb.58 → upd0.8 (9), emb.24 → upd0.8 (13), emb.41 → upd0.10 (17), upd0.17 → upd1.52 (22), msg0.11 → msg1.12 (24), upd0.28 → upd1.28 (33) | 0/20 + 0/15 | 0.9937 | 0.858 | **yes** |
| `nw_full_seed1` | NW | blown | weight_grad | 17 (yes) | 17 (5) | upd0.2 → upd1.19 (13), upd0.2 → upd1.20 (17), upd0.2 → upd1.46 (42), upd0.2 → upd1.30 (47) | 1/20 + 0/15 | 0.9989 | 0.805 | no |
| `nw_full_seed1` | NW | blown | EAP | 50 (yes) | 50 (4) | upd0.14 → upd1.30 (25) | 1/20 + 0/15 | 0.9986 | 0.754 | no |
| `nw_full_seed1` | NW | blown | EAP-IG | 7 (yes) | 7 (3) | upd0.17 → upd1.14 (8), upd0.17 → upd1.52 (11) | 2/20 + 0/15 | 0.9919 | 0.874 | no |
| `nw_full_seed1` | NW | contrast | weight_grad | 27 (yes) | 27 (8) | upd0.23 → upd1.8 (95), h.14 → upd0.23 (98), h.47 → upd0.23 (112), h.40 → upd0.28 (124), h.24 → upd0.28 (132) | 2/20 + 1/15 | 0.9938 | 0.764 | no |
| `nw_full_seed1` | NW | contrast | EAP | 29 (yes) | 21 (3) | upd0.14 → upd1.30 (11), upd0.2 → upd1.19 (53) | 0/20 + 0/15 | 0.9986 | 0.815 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP-IG | 83 (yes) | 7 (4) | upd0.17 → upd1.14 (7), upd0.17 → upd1.52 (10), upd0.28 → upd1.28 (16) | 0/20 + 0/15 | 0.9926 | 0.901 | **yes** |
