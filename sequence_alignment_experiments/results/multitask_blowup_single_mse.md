# Single-edge walk: val agreement floor vs val MSE ceiling

Walk as in results/multitask_blowup_circuits.md (edges of the identified circuit in the order of the method, each ablated on top of those kept; kept when the val constraint holds and the scoring blow-up shrinks; stop when no scoring pair is blown). Constraint: `agr` = val agreement with the full model >= 0.99 on all tasks; `mse<c>x` = val MSE vs ground truth <= c x the val MSE of the full model on all tasks; `acc` = val cell accuracy vs ground truth >= that of the full model on all tasks; `strict` = val score-cell accuracy >= that of the full model and val MSE <= 1x, on all tasks. A set diagnoses when no scoring or held-out pair is left blown and its own constraint holds. MSE ratio = max over tasks of val MSE / val MSE of the full model. Unblown test agr. = agreement with the full model on the test 0-199 pairs not blown for the task.

## Cases fixed

| constraint | cases fixed | by |
|---|---|---|
| agr | 6 | `lam3e-05_a0.25_wb` NW: blown weight_grad, contrast weight_grad, contrast EAP; `lam0.0001_a0.5_wb` NW: blown weight_grad, contrast weight_grad; `lam0.0001_a0.25_wb` NW: blown weight_grad, contrast weight_grad; `lam3e-05_a0.75_wb` NW: blown weight_grad, contrast weight_grad, contrast EAP, contrast EAP-IG; `nw_full_seed4` NW: contrast EAP; `nw_full_seed1` NW: blown weight, contrast EAP, contrast EAP-IG |
| mse1x | 2 | `nw_full_seed4` NW: contrast EAP, contrast EAP-IG; `nw_full_seed1` NW: blown weight_grad, blown EAP, contrast EAP, contrast EAP-IG |
| mse2x | 3 | `lam3e-05_a0.25_wb` NW: blown weight_grad, contrast weight_grad; `nw_full_seed4` NW: blown weight_grad, blown EAP, blown EAP-IG, contrast weight_grad, contrast EAP, contrast EAP-IG; `nw_full_seed1` NW: blown weight, blown weight_grad, blown EAP, contrast weight_grad, contrast EAP, contrast EAP-IG |
| mse5x | 6 | `lam3e-05_a0.25_wb` NW: blown weight_grad, contrast weight_grad, contrast EAP; `lam0.0001_a0.5_wb` NW: blown weight_grad, contrast weight_grad; `lam0.0001_a0.25_wb` NW: blown weight_grad, contrast weight_grad; `lam3e-05_a0.75_wb` NW: blown weight_grad; `nw_full_seed4` NW: blown weight_grad, blown EAP, blown EAP-IG, contrast weight_grad, contrast EAP, contrast EAP-IG; `nw_full_seed1` NW: blown weight_grad, blown EAP, contrast weight_grad, contrast EAP, contrast EAP-IG |
| acc | 2 | `nw_full_seed4` NW: contrast EAP, contrast EAP-IG; `nw_full_seed1` NW: blown weight_grad, blown EAP, contrast EAP |
| strict | 1 | `nw_full_seed1` NW: blown weight_grad, blown EAP, contrast EAP, contrast EAP-IG |

## All walks

| config | task | ranking | method | constraint | tried (within constraint) | kept edges | blown left (scoring + held out) | min val agr. | max val MSE ratio | min val acc. gain | unblown test agr. | diagnoses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lam3e-05_a0.25_wb` | NW | blown | weight | agr | 48 (6) | 2: emb.5 → upd0.18, upd0.20 → upd1.56 | 32/39 + 28/34 | 0.9974 | 13.09 | -0.003 | 0.986 | no |
| `lam3e-05_a0.25_wb` | NW | blown | weight | mse2x | 48 (1) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | blown | weight | mse5x | 48 (3) | 3: emb.24 → upd0.18, upd0.20 → upd1.56, h.27 → upd0.20 | 27/39 + 22/34 | 0.9992 | 4.49 | -0.001 | 0.940 | no |
| `lam3e-05_a0.25_wb` | NW | blown | weight_grad | agr | 2 (1) | 1: upd0.30 → upd1.10 | 0/39 + 0/34 | 1.0000 | 2.61 | -0.000 | 0.910 | **yes** |
| `lam3e-05_a0.25_wb` | NW | blown | weight_grad | mse2x | 13 (2) | 2: upd0.30 → upd1.11, upd0.30 → upd1.24 | 0/39 + 0/34 | 1.0000 | 2.00 | -0.000 | 0.984 | **yes** |
| `lam3e-05_a0.25_wb` | NW | blown | weight_grad | mse5x | 2 (1) | 1: upd0.30 → upd1.10 | 0/39 + 0/34 | 1.0000 | 2.61 | -0.000 | 0.910 | **yes** |
| `lam3e-05_a0.25_wb` | NW | blown | EAP | agr | 12 (0) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | blown | EAP | mse2x | 12 (0) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | blown | EAP | mse5x | 12 (0) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | blown | EAP-IG | agr | 12 (0) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | blown | EAP-IG | mse2x | 12 (0) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | blown | EAP-IG | mse5x | 12 (0) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | contrast | weight_grad | agr | 2 (1) | 1: upd0.30 → upd1.10 | 0/39 + 0/34 | 1.0000 | 2.61 | -0.000 | 0.910 | **yes** |
| `lam3e-05_a0.25_wb` | NW | contrast | weight_grad | mse2x | 7 (2) | 2: upd0.30 → upd1.24, upd0.30 → upd1.11 | 0/39 + 0/34 | 1.0000 | 2.00 | -0.000 | 0.984 | **yes** |
| `lam3e-05_a0.25_wb` | NW | contrast | weight_grad | mse5x | 2 (1) | 1: upd0.30 → upd1.10 | 0/39 + 0/34 | 1.0000 | 2.61 | -0.000 | 0.910 | **yes** |
| `lam3e-05_a0.25_wb` | NW | contrast | EAP | agr | 12 (2) | 2: h.10 → upd0.3, upd0.30 → upd1.10 | 0/39 + 0/34 | 0.9957 | 20.42 | -0.007 | 0.922 | **yes** |
| `lam3e-05_a0.25_wb` | NW | contrast | EAP | mse2x | 30 (2) | 2: h.58 → upd0.0, upd0.30 → upd1.11 | 2/39 + 1/34 | 1.0000 | 1.78 | -0.000 | 0.988 | no |
| `lam3e-05_a0.25_wb` | NW | contrast | EAP | mse5x | 12 (1) | 1: upd0.30 → upd1.10 | 0/39 + 0/34 | 1.0000 | 2.61 | -0.000 | 0.910 | **yes** |
| `lam3e-05_a0.25_wb` | NW | contrast | EAP-IG | agr | 3 (1) | 1: h.10 → upd0.3 | 2/39 + 1/34 | 0.9916 | 18.29 | -0.008 | 0.795 | no |
| `lam3e-05_a0.25_wb` | NW | contrast | EAP-IG | mse2x | 3 (0) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.25_wb` | NW | contrast | EAP-IG | mse5x | 3 (0) | 0: – | 39/39 + 34/34 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | weight | agr | 48 (7) | 5: upd0.23 → upd1.31, msg0.20 → msg1.12, edge_attr.0 → msg0.20, emb.55 → upd0.26, h.46 → upd0.22 | 9/17 + 8/11 | 0.9930 | 51.95 | -0.008 | 0.852 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | weight | mse2x | 48 (0) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | weight | mse5x | 48 (2) | 1: emb.51 → upd0.23 | 16/17 + 6/11 | 0.9979 | 4.40 | -0.006 | 0.998 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | weight_grad | agr | 10 (2) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | weight_grad | mse2x | 10 (1) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | weight_grad | mse5x | 10 (1) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | EAP | agr | 24 (3) | 2: emb.39 → upd0.1, emb.34 → upd0.17 | 14/17 + 10/11 | 0.9986 | 27.00 | -0.008 | 0.947 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | EAP | mse2x | 24 (0) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | EAP | mse5x | 24 (1) | 1: emb.60 → upd0.1 | 13/17 + 4/11 | 0.9999 | 4.96 | +0.000 | 0.979 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | EAP-IG | agr | 29 (3) | 2: emb.39 → upd0.1, emb.34 → upd0.17 | 14/17 + 10/11 | 0.9986 | 27.00 | -0.008 | 0.947 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | EAP-IG | mse2x | 29 (0) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | blown | EAP-IG | mse5x | 29 (1) | 1: emb.60 → upd0.1 | 13/17 + 4/11 | 0.9999 | 4.96 | +0.000 | 0.979 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | weight_grad | agr | 31 (11) | 5: upd0.16 → upd1.46, upd0.21 → upd1.62, upd0.0 → upd1.58, emb.7 → msg0.31, edge_attr.2 → msg0.25 | 15/17 + 6/11 | 0.9969 | 4.77 | -0.005 | 0.980 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | weight_grad | mse2x | 31 (8) | 3: upd0.16 → upd1.46, emb.7 → msg0.31, edge_attr.2 → msg0.25 | 16/17 + 6/11 | 0.9999 | 1.43 | -0.000 | 0.987 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | weight_grad | mse5x | 31 (9) | 5: upd0.16 → upd1.46, upd0.21 → upd1.62, upd0.0 → upd1.58, emb.7 → msg0.31, edge_attr.2 → msg0.25 | 15/17 + 6/11 | 0.9969 | 4.77 | -0.005 | 0.980 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | EAP | agr | 14 (1) | 1: emb.34 → upd0.17 | 13/17 + 9/11 | 0.9986 | 16.45 | -0.008 | 0.979 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | EAP | mse2x | 14 (0) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | EAP | mse5x | 14 (0) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | EAP-IG | agr | 7 (0) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | EAP-IG | mse2x | 7 (0) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.5_wb` | LCS | contrast | EAP-IG | mse5x | 7 (0) | 0: – | 17/17 + 11/11 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | weight | agr | 7 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | weight | mse2x | 7 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | weight | mse5x | 7 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | weight_grad | agr | 3 (1) | 1: upd0.21 → upd1.33 | 0/13 + 0/10 | 0.9996 | 2.21 | -0.002 | 0.913 | **yes** |
| `lam0.0001_a0.5_wb` | NW | blown | weight_grad | mse2x | 7 (2) | 2: upd0.21 → upd1.0, upd0.21 → upd1.10 | 0/13 + 1/10 | 1.0000 | 1.40 | -0.000 | 0.952 | no |
| `lam0.0001_a0.5_wb` | NW | blown | weight_grad | mse5x | 3 (1) | 1: upd0.21 → upd1.33 | 0/13 + 0/10 | 0.9996 | 2.21 | -0.002 | 0.913 | **yes** |
| `lam0.0001_a0.5_wb` | NW | blown | EAP | agr | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | EAP | mse2x | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | EAP | mse5x | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | EAP-IG | agr | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | EAP-IG | mse2x | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | blown | EAP-IG | mse5x | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | weight_grad | agr | 3 (2) | 2: upd0.21 → upd1.0, upd0.21 → upd1.33 | 0/13 + 0/10 | 0.9996 | 2.20 | -0.002 | 0.914 | **yes** |
| `lam0.0001_a0.5_wb` | NW | contrast | weight_grad | mse2x | 6 (2) | 2: upd0.21 → upd1.0, upd0.21 → upd1.10 | 0/13 + 1/10 | 1.0000 | 1.40 | -0.000 | 0.952 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | weight_grad | mse5x | 3 (2) | 2: upd0.21 → upd1.0, upd0.21 → upd1.33 | 0/13 + 0/10 | 0.9996 | 2.20 | -0.002 | 0.914 | **yes** |
| `lam0.0001_a0.5_wb` | NW | contrast | EAP | agr | 3 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | EAP | mse2x | 3 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | EAP | mse5x | 3 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | EAP-IG | agr | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | EAP-IG | mse2x | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.5_wb` | NW | contrast | EAP-IG | mse5x | 2 (0) | 0: – | 13/13 + 10/10 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | weight | agr | 3 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | weight | mse2x | 3 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | weight | mse5x | 3 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | weight_grad | agr | 4 (2) | 2: msg1.21 → upd0.16, emb.26 → msg0.31 | 25/30 + 25/28 | 1.0000 | 5.01 | -0.001 | 0.950 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | weight_grad | mse2x | 4 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | weight_grad | mse5x | 4 (1) | 1: msg1.21 → upd0.16 | 25/30 + 26/28 | 1.0000 | 2.09 | -0.000 | 0.987 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | EAP | agr | 5 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | EAP | mse2x | 5 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | EAP | mse5x | 5 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | EAP-IG | agr | 5 (1) | 1: emb.36 → upd0.10 | 21/30 + 19/28 | 0.9976 | 10.98 | -0.002 | 0.915 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | EAP-IG | mse2x | 5 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | blown | EAP-IG | mse5x | 5 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | weight_grad | agr | 83 (61) | 15: upd0.30 → upd1.31, emb.26 → upd0.30, emb.5 → upd0.30, upd0.18 → upd1.23, emb.58 → upd0.18, emb.28 → upd0.16, upd0.10 → upd1.61, emb.28 → upd0.10, upd0.29 → upd1.61, emb.26 → upd0.29, h.27 → msg0.1, h.27 → upd0.29, h.23 → msg0.1, emb.26 → msg0.1, emb.28 → upd0.23 | 19/30 + 19/28 | 0.9985 | 7.66 | -0.002 | 0.986 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | weight_grad | mse2x | 83 (44) | 15: upd0.30 → upd1.31, emb.26 → upd0.30, emb.5 → upd0.30, emb.58 → upd0.18, msg1.30 → upd0.29, emb.26 → upd0.29, emb.27 → upd0.29, h.29 → msg0.1, h.9 → msg0.1, h.56 → upd0.29, h.29 → upd0.25, emb.26 → msg0.1, msg0.1 → msg1.25, emb.1 → upd0.25, emb.60 → upd0.10 | 20/30 + 24/28 | 1.0000 | 1.92 | +0.000 | 0.988 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | weight_grad | mse5x | 83 (54) | 11: upd0.30 → upd1.31, emb.26 → upd0.30, emb.5 → upd0.30, upd0.18 → upd1.23, emb.58 → upd0.18, emb.28 → upd0.16, upd0.10 → upd1.61, upd0.29 → upd1.61, emb.49 → upd0.29, h.31 → upd0.3, emb.37 → upd0.3 | 22/30 + 24/28 | 1.0000 | 2.95 | -0.000 | 0.991 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | EAP | agr | 6 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | EAP | mse2x | 6 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | EAP | mse5x | 6 (0) | 0: – | 30/30 + 28/28 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | EAP-IG | agr | 14 (4) | 2: emb.36 → upd0.10, emb.34 → upd0.10 | 20/30 + 23/28 | 0.9949 | 14.02 | -0.005 | 0.898 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | EAP-IG | mse2x | 14 (1) | 1: emb.34 → upd0.10 | 28/30 + 21/28 | 1.0000 | 1.70 | +0.000 | 0.990 | no |
| `lam0.0001_a0.75_wb` | LCS | contrast | EAP-IG | mse5x | 14 (2) | 1: emb.4 → upd0.10 | 25/30 + 21/28 | 1.0000 | 3.79 | +0.000 | 0.990 | no |
| `lam0.0001_a0.75_wb` | SW | blown | weight | agr | 3 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | weight | mse2x | 3 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | weight | mse5x | 3 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | weight_grad | agr | 15 (10) | 6: emb.50 → upd0.0, emb.16 → upd0.0, upd0.0 → upd1.27, upd0.0 → upd1.31, h.35 → msg0.1, emb.17 → upd0.0 | 26/33 + 22/24 | 0.9968 | 4.97 | -0.005 | 0.995 | no |
| `lam0.0001_a0.75_wb` | SW | blown | weight_grad | mse2x | 15 (8) | 4: emb.50 → upd0.0, emb.15 → upd0.0, h.62 → msg0.1, emb.28 → upd0.0 | 28/33 + 18/24 | 1.0000 | 1.24 | +0.000 | 0.993 | no |
| `lam0.0001_a0.75_wb` | SW | blown | weight_grad | mse5x | 15 (9) | 4: emb.50 → upd0.0, emb.15 → upd0.0, h.62 → msg0.1, emb.28 → upd0.0 | 28/33 + 18/24 | 1.0000 | 1.24 | +0.000 | 0.993 | no |
| `lam0.0001_a0.75_wb` | SW | blown | EAP | agr | 4 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | EAP | mse2x | 4 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | EAP | mse5x | 4 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | EAP-IG | agr | 9 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | EAP-IG | mse2x | 9 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | blown | EAP-IG | mse5x | 9 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | weight_grad | agr | 15 (10) | 5: emb.50 → upd0.0, emb.15 → upd0.0, emb.16 → upd0.0, h.62 → msg0.1, emb.28 → upd0.0 | 27/33 + 18/24 | 0.9945 | 6.26 | -0.008 | 0.991 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | weight_grad | mse2x | 15 (9) | 4: emb.50 → upd0.0, emb.15 → upd0.0, h.62 → msg0.1, emb.28 → upd0.0 | 28/33 + 18/24 | 1.0000 | 1.24 | +0.000 | 0.993 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | weight_grad | mse5x | 15 (9) | 4: emb.50 → upd0.0, emb.15 → upd0.0, h.62 → msg0.1, emb.28 → upd0.0 | 28/33 + 18/24 | 1.0000 | 1.24 | +0.000 | 0.993 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | EAP | agr | 7 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | EAP | mse2x | 7 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | EAP | mse5x | 7 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | EAP-IG | agr | 9 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | EAP-IG | mse2x | 9 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wb` | SW | contrast | EAP-IG | mse5x | 9 (0) | 0: – | 33/33 + 24/24 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | weight | agr | 41 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | weight | mse2x | 41 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | weight | mse5x | 41 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | weight_grad | agr | 18 (5) | 2: upd0.30 → upd1.59, upd0.16 → upd1.11 | 0/41 + 0/31 | 0.9988 | 3.55 | -0.002 | 0.914 | **yes** |
| `lam0.0001_a0.25_wb` | NW | blown | weight_grad | mse2x | 64 (6) | 2: upd0.30 → upd1.7, h.35 → upd0.3 | 39/41 + 31/31 | 1.0000 | 1.00 | -0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | weight_grad | mse5x | 18 (5) | 2: upd0.30 → upd1.59, upd0.16 → upd1.11 | 0/41 + 0/31 | 0.9988 | 3.55 | -0.002 | 0.914 | **yes** |
| `lam0.0001_a0.25_wb` | NW | blown | EAP | agr | 9 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | EAP | mse2x | 9 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | EAP | mse5x | 9 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | EAP-IG | agr | 8 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | EAP-IG | mse2x | 8 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | blown | EAP-IG | mse5x | 8 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | weight_grad | agr | 3 (1) | 1: upd0.30 → upd1.56 | 0/41 + 0/31 | 0.9990 | 3.28 | -0.002 | 0.953 | **yes** |
| `lam0.0001_a0.25_wb` | NW | contrast | weight_grad | mse2x | 21 (4) | 2: upd0.30 → upd1.7, h.35 → upd0.3 | 39/41 + 31/31 | 1.0000 | 1.00 | -0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | weight_grad | mse5x | 3 (1) | 1: upd0.30 → upd1.56 | 0/41 + 0/31 | 0.9990 | 3.28 | -0.002 | 0.953 | **yes** |
| `lam0.0001_a0.25_wb` | NW | contrast | EAP | agr | 4 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | EAP | mse2x | 4 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | EAP | mse5x | 4 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | EAP-IG | agr | 5 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | EAP-IG | mse2x | 5 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.25_wb` | NW | contrast | EAP-IG | mse5x | 5 (0) | 0: – | 41/41 + 31/31 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | weight | agr | 12 (1) | 1: upd0.28 → upd1.11 | 15/17 + 19/19 | 1.0000 | 6.58 | -0.002 | 0.993 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | weight | mse2x | 12 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | weight | mse5x | 12 (1) | 1: h.25 → upd0.28 | 14/17 + 17/19 | 0.9878 | 4.03 | -0.022 | 0.986 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | weight_grad | agr | 10 (1) | 1: edge_attr.1 → msg0.25 | 8/17 + 14/19 | 1.0000 | 1.06 | +0.000 | 0.997 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | weight_grad | mse2x | 10 (1) | 1: edge_attr.1 → msg0.25 | 8/17 + 14/19 | 1.0000 | 1.06 | +0.000 | 0.997 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | weight_grad | mse5x | 10 (1) | 1: edge_attr.1 → msg0.25 | 8/17 + 14/19 | 1.0000 | 1.06 | +0.000 | 0.997 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | EAP | agr | 14 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | EAP | mse2x | 14 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | EAP | mse5x | 14 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | EAP-IG | agr | 15 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | EAP-IG | mse2x | 15 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | blown | EAP-IG | mse5x | 15 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | weight_grad | agr | 10 (1) | 1: h.33 → upd0.0 | 17/17 + 19/19 | 1.0000 | 1.01 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | weight_grad | mse2x | 10 (1) | 1: h.33 → upd0.0 | 17/17 + 19/19 | 1.0000 | 1.01 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | weight_grad | mse5x | 10 (1) | 1: h.33 → upd0.0 | 17/17 + 19/19 | 1.0000 | 1.01 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | EAP | agr | 8 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | EAP | mse2x | 8 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | EAP | mse5x | 8 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | EAP-IG | agr | 30 (1) | 1: upd0.17 → upd1.56 | 10/17 + 9/19 | 0.9921 | 2.54 | -0.008 | 0.995 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | EAP-IG | mse2x | 30 (0) | 0: – | 17/17 + 19/19 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0.0001_a0.75_wd0.001_wb` | LCS | contrast | EAP-IG | mse5x | 30 (1) | 1: upd0.17 → upd1.56 | 10/17 + 9/19 | 0.9921 | 2.54 | -0.008 | 0.995 | no |
| `lam3e-05_a0.75_wb` | NW | blown | weight | agr | 10 (2) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | weight | mse2x | 10 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | weight | mse5x | 10 (1) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | weight_grad | agr | 39 (7) | 4: upd0.16 → upd1.17, upd0.16 → upd1.18, upd0.30 → upd1.41, upd0.16 → upd1.41 | 0/1 + 0/1 | 1.0000 | 2.30 | -0.000 | 0.871 | **yes** |
| `lam3e-05_a0.75_wb` | NW | blown | weight_grad | mse2x | 45 (8) | 5: upd0.16 → upd1.17, upd0.16 → upd1.18, upd0.30 → upd1.41, upd0.30 → upd1.1, upd0.16 → upd1.42 | 1/1 + 0/1 | 1.0000 | 1.74 | -0.000 | 0.935 | no |
| `lam3e-05_a0.75_wb` | NW | blown | weight_grad | mse5x | 39 (7) | 4: upd0.16 → upd1.17, upd0.16 → upd1.18, upd0.30 → upd1.41, upd0.16 → upd1.41 | 0/1 + 0/1 | 1.0000 | 2.30 | -0.000 | 0.871 | **yes** |
| `lam3e-05_a0.75_wb` | NW | blown | EAP | agr | 11 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | EAP | mse2x | 11 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | EAP | mse5x | 11 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | EAP-IG | agr | 10 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | EAP-IG | mse2x | 10 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | blown | EAP-IG | mse5x | 10 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | contrast | weight_grad | agr | 2 (2) | 1: h.35 → upd0.26 | 0/1 + 0/1 | 0.9920 | 7.73 | -0.010 | 0.901 | **yes** |
| `lam3e-05_a0.75_wb` | NW | contrast | weight_grad | mse2x | 3 (1) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | contrast | weight_grad | mse5x | 3 (2) | 1: h.44 → upd0.26 | 1/1 + 0/1 | 0.9999 | 2.09 | -0.001 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | contrast | EAP | agr | 1 (1) | 1: upd0.26 → upd1.30 | 0/1 + 0/1 | 0.9975 | 6.83 | -0.004 | 1.000 | **yes** |
| `lam3e-05_a0.75_wb` | NW | contrast | EAP | mse2x | 5 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | contrast | EAP | mse5x | 5 (2) | 1: emb.13 → upd0.26 | 1/1 + 1/1 | 0.9993 | 3.25 | -0.002 | 0.984 | no |
| `lam3e-05_a0.75_wb` | NW | contrast | EAP-IG | agr | 1 (1) | 1: upd0.26 → upd1.30 | 0/1 + 0/1 | 0.9975 | 6.83 | -0.004 | 1.000 | **yes** |
| `lam3e-05_a0.75_wb` | NW | contrast | EAP-IG | mse2x | 4 (0) | 0: – | 1/1 + 1/1 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam3e-05_a0.75_wb` | NW | contrast | EAP-IG | mse5x | 4 (2) | 1: emb.13 → upd0.26 | 1/1 + 1/1 | 0.9993 | 3.25 | -0.002 | 0.984 | no |
| `lam0_wd0.003_sel` | NW | blown | weight | agr | 16 (5) | 1: emb.22 → upd0.5 | 11/11 + 2/2 | 0.9999 | 3.16 | -0.002 | 0.999 | no |
| `lam0_wd0.003_sel` | NW | blown | weight | mse2x | 16 (1) | 1: emb.29 → upd0.5 | 11/11 + 2/2 | 1.0000 | 1.75 | -0.009 | 0.993 | no |
| `lam0_wd0.003_sel` | NW | blown | weight | mse5x | 16 (8) | 2: emb.22 → upd0.5, emb.41 → upd0.18 | 9/11 + 2/2 | 0.9472 | 3.79 | -0.048 | 0.844 | no |
| `lam0_wd0.003_sel` | NW | blown | weight_grad | agr | 26 (4) | 2: upd0.21 → upd1.15, upd0.21 → upd1.33 | 4/11 + 0/2 | 1.0000 | 1.21 | -0.002 | 0.818 | no |
| `lam0_wd0.003_sel` | NW | blown | weight_grad | mse2x | 26 (7) | 3: upd0.21 → upd1.15, upd0.21 → upd1.33, h.35 → upd0.21 | 4/11 + 0/2 | 0.9818 | 1.66 | -0.021 | 0.750 | no |
| `lam0_wd0.003_sel` | NW | blown | weight_grad | mse5x | 26 (8) | 2: upd0.30 → upd1.27, h.35 → upd0.21 | 4/11 + 1/2 | 0.9073 | 3.90 | -0.091 | 0.646 | no |
| `lam0_wd0.003_sel` | NW | blown | EAP | agr | 49 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | blown | EAP | mse2x | 49 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | blown | EAP | mse5x | 49 (1) | 1: msg1.9 → upd0.0 | 4/11 + 1/2 | 0.9530 | 4.46 | -0.062 | 0.655 | no |
| `lam0_wd0.003_sel` | NW | blown | EAP-IG | agr | 47 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | blown | EAP-IG | mse2x | 47 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | blown | EAP-IG | mse5x | 47 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | contrast | weight_grad | agr | 37 (6) | 2: upd0.21 → upd1.15, upd0.21 → upd1.33 | 4/11 + 0/2 | 1.0000 | 1.21 | -0.002 | 0.818 | no |
| `lam0_wd0.003_sel` | NW | contrast | weight_grad | mse2x | 37 (6) | 2: upd0.21 → upd1.15, upd0.21 → upd1.33 | 4/11 + 0/2 | 1.0000 | 1.21 | -0.002 | 0.818 | no |
| `lam0_wd0.003_sel` | NW | contrast | weight_grad | mse5x | 37 (11) | 3: upd0.21 → upd1.15, upd0.21 → upd1.33, upd0.30 → upd1.27 | 3/11 + 0/2 | 0.8794 | 4.50 | -0.104 | 0.635 | no |
| `lam0_wd0.003_sel` | NW | contrast | EAP | agr | 9 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | contrast | EAP | mse2x | 9 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | contrast | EAP | mse5x | 9 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | contrast | EAP-IG | agr | 17 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | contrast | EAP-IG | mse2x | 17 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `lam0_wd0.003_sel` | NW | contrast | EAP-IG | mse5x | 17 (0) | 0: – | 11/11 + 2/2 | 1.0000 | 1.00 | +0.000 | 1.000 | no |
| `sw_full_seed2` | SW | blown | weight | agr | 22 (10) | 3: upd0.23 → upd1.63, emb.49 → upd0.23, emb.17 → upd0.23 | 23/29 + 25/31 | 0.9902 | 1.76 | -0.015 | 0.920 | no |
| `sw_full_seed2` | SW | blown | weight | mse2x | 22 (13) | 3: upd0.23 → upd1.63, emb.49 → upd0.23, emb.17 → upd0.23 | 23/29 + 25/31 | 0.9902 | 1.76 | -0.015 | 0.920 | no |
| `sw_full_seed2` | SW | blown | weight | mse5x | 22 (16) | 4: upd0.23 → upd1.63, emb.52 → upd0.23, emb.31 → upd0.23, upd0.10 → upd1.54 | 21/29 + 22/31 | 0.9580 | 3.91 | -0.042 | 0.849 | no |
| `sw_full_seed2` | SW | blown | weight | strict | 22 (4) | 3: emb.15 → upd0.23, upd0.10 → upd1.54, emb.24 → upd0.29 | 23/29 + 25/31 | 0.9997 | 0.94 | +0.002 | 0.969 | no |
| `sw_full_seed2` | SW | blown | weight_grad | agr | 32 (9) | 2: upd0.28 → upd1.60, h.27 → upd0.28 | 26/29 + 30/31 | 0.9940 | 1.57 | -0.015 | 0.821 | no |
| `sw_full_seed2` | SW | blown | weight_grad | mse2x | 32 (4) | 3: upd0.28 → upd1.60, upd0.28 → upd1.56, upd0.28 → upd1.44 | 17/29 + 24/31 | 0.9248 | 1.95 | -0.024 | 0.547 | no |
| `sw_full_seed2` | SW | blown | weight_grad | mse5x | 32 (8) | 5: upd0.28 → upd1.60, upd0.28 → upd1.56, upd0.28 → upd1.38, h.0 → upd0.28, h.27 → upd0.28 | 14/29 + 22/31 | 0.8865 | 4.62 | -0.070 | 0.493 | no |
| `sw_full_seed2` | SW | blown | weight_grad | strict | 32 (4) | 2: h.54 → upd0.28, h.63 → upd0.28 | 24/29 + 28/31 | 0.9667 | 0.55 | +0.018 | 0.644 | no |
| `sw_full_seed2` | SW | blown | EAP | agr | 30 (1) | 1: upd0.28 → upd1.11 | 28/29 + 30/31 | 0.9962 | 1.01 | +0.001 | 0.854 | no |
| `sw_full_seed2` | SW | blown | EAP | mse2x | 30 (6) | 6: upd0.28 → upd1.56, upd0.2 → upd1.51, h.56 → upd0.2, upd0.8 → upd1.53, h.60 → upd0.2, upd0.28 → upd1.51 | 14/29 + 23/31 | 0.9352 | 1.95 | -0.024 | 0.605 | no |
| `sw_full_seed2` | SW | blown | EAP | mse5x | 30 (13) | 10: upd0.28 → upd1.56, upd0.8 → upd1.61, upd0.2 → upd1.51, h.36 → upd0.2, h.35 → upd0.2, h.6 → upd0.2, h.63 → upd0.2, h.2 → upd0.2, upd0.28 → upd1.51, h.0 → upd0.2 | 4/29 + 9/31 | 0.8926 | 3.64 | -0.063 | 0.566 | no |
| `sw_full_seed2` | SW | blown | EAP | strict | 30 (3) | 2: h.54 → upd0.28, upd0.8 → upd1.33 | 20/29 + 26/31 | 0.9406 | 0.98 | +0.010 | 0.559 | no |
| `sw_full_seed2` | SW | blown | EAP-IG | agr | 29 (1) | 1: upd0.28 → upd1.11 | 28/29 + 30/31 | 0.9962 | 1.01 | +0.001 | 0.854 | no |
| `sw_full_seed2` | SW | blown | EAP-IG | mse2x | 29 (6) | 5: upd0.28 → upd1.56, upd0.8 → upd1.53, upd0.2 → upd1.51, h.60 → upd0.2, upd0.28 → upd1.51 | 13/29 + 24/31 | 0.9356 | 1.94 | -0.023 | 0.606 | no |
| `sw_full_seed2` | SW | blown | EAP-IG | mse5x | 29 (13) | 10: upd0.28 → upd1.56, upd0.8 → upd1.61, upd0.2 → upd1.51, h.36 → upd0.2, h.35 → upd0.2, h.6 → upd0.2, h.63 → upd0.2, h.2 → upd0.2, upd0.28 → upd1.51, h.0 → upd0.2 | 4/29 + 9/31 | 0.8926 | 3.64 | -0.063 | 0.566 | no |
| `sw_full_seed2` | SW | blown | EAP-IG | strict | 29 (3) | 2: h.54 → upd0.28, upd0.8 → upd1.33 | 20/29 + 26/31 | 0.9406 | 0.98 | +0.010 | 0.559 | no |
| `sw_full_seed2` | SW | contrast | weight_grad | agr | 119 (77) | 8: upd0.28 → upd1.11, h.27 → upd0.28, upd0.8 → upd1.6, h.6 → upd0.1, h.27 → upd0.1, upd0.28 → upd1.4, upd0.1 → upd1.11, emb.52 → upd0.28 | 19/29 + 27/31 | 0.9929 | 0.72 | +0.010 | 0.796 | no |
| `sw_full_seed2` | SW | contrast | weight_grad | mse2x | 119 (73) | 7: upd0.28 → upd1.56, upd0.28 → upd1.60, h.27 → upd0.28, upd0.8 → upd1.44, upd0.8 → upd1.6, h.61 → upd0.1, upd0.29 → upd1.11 | 12/29 + 20/31 | 0.9275 | 1.73 | -0.017 | 0.549 | no |
| `sw_full_seed2` | SW | contrast | weight_grad | mse5x | 119 (73) | 16: upd0.28 → upd1.56, upd0.28 → upd1.11, upd0.28 → upd1.38, upd0.8 → upd1.11, h.44 → upd0.1, h.57 → upd0.1, emb.49 → upd0.1, upd0.8 → upd1.9, h.13 → upd0.29, h.50 → upd0.29, h.53 → upd0.29, h.56 → upd0.29, upd0.8 → upd1.0, h.12 → upd0.1, h.28 → upd0.29, upd0.29 → upd1.10 | 10/29 + 18/31 | 0.8759 | 4.54 | -0.078 | 0.482 | no |
| `sw_full_seed2` | SW | contrast | weight_grad | strict | 119 (92) | 10: upd0.8 → upd1.36, upd0.8 → upd1.30, upd0.28 → upd1.9, upd0.8 → upd1.6, upd0.1 → upd1.20, h.61 → upd0.1, upd0.28 → upd1.4, emb.49 → upd0.1, emb.17 → upd0.1, upd0.8 → upd1.32 | 18/29 + 25/31 | 0.9937 | 0.75 | +0.010 | 0.760 | no |
| `sw_full_seed2` | SW | contrast | EAP | agr | 35 (7) | 4: upd0.28 → upd1.11, upd0.8 → upd1.6, upd0.29 → upd1.54, emb.22 → upd0.29 | 21/29 + 26/31 | 0.9907 | 0.70 | +0.011 | 0.773 | no |
| `sw_full_seed2` | SW | contrast | EAP | mse2x | 35 (12) | 5: upd0.28 → upd1.56, upd0.8 → upd1.53, emb.27 → upd0.29, emb.34 → upd0.29, emb.2 → upd0.29 | 17/29 + 24/31 | 0.9270 | 1.74 | -0.020 | 0.579 | no |
| `sw_full_seed2` | SW | contrast | EAP | mse5x | 35 (13) | 4: upd0.28 → upd1.56, upd0.28 → upd1.11, upd0.8 → upd1.33, emb.22 → upd0.29 | 10/29 + 16/31 | 0.8789 | 4.62 | -0.072 | 0.484 | no |
| `sw_full_seed2` | SW | contrast | EAP | strict | 35 (7) | 3: h.54 → upd0.28, upd0.8 → upd1.33, emb.22 → upd0.29 | 19/29 + 25/31 | 0.9411 | 0.97 | +0.010 | 0.560 | no |
| `sw_full_seed2` | SW | contrast | EAP-IG | agr | 42 (6) | 3: upd0.8 → upd1.33, upd0.7 → upd1.36, upd0.7 → upd1.35 | 16/29 + 16/31 | 0.9961 | 0.76 | +0.008 | 0.875 | no |
| `sw_full_seed2` | SW | contrast | EAP-IG | mse2x | 42 (10) | 8: upd0.28 → upd1.56, upd0.8 → upd1.53, upd0.28 → upd1.51, upd0.2 → upd1.51, upd0.7 → upd1.36, h.56 → upd0.2, upd0.7 → upd1.35, h.11 → upd0.2 | 8/29 + 20/31 | 0.9347 | 1.97 | -0.027 | 0.612 | no |
| `sw_full_seed2` | SW | contrast | EAP-IG | mse5x | 42 (16) | 10: upd0.28 → upd1.56, upd0.8 → upd1.61, upd0.28 → upd1.51, upd0.2 → upd1.51, upd0.8 → upd1.6, upd0.7 → upd1.36, h.2 → upd0.2, h.56 → upd0.2, upd0.7 → upd1.35, h.11 → upd0.2 | 2/29 + 8/31 | 0.8764 | 4.57 | -0.080 | 0.526 | no |
| `sw_full_seed2` | SW | contrast | EAP-IG | strict | 42 (7) | 4: upd0.8 → upd1.53, upd0.7 → upd1.36, msg1.2 → upd0.28, upd0.7 → upd1.35 | 15/29 + 23/31 | 0.9628 | 0.81 | +0.009 | 0.627 | no |
| `nw_full_seed4` | NW | blown | weight | agr | 74 (45) | 15: upd0.7 → upd1.37, emb.46 → upd0.26, emb.29 → upd0.7, upd0.19 → upd1.12, emb.14 → upd0.19, emb.2 → upd0.19, emb.48 → upd0.19, emb.36 → upd0.19, emb.58 → upd0.19, emb.39 → upd0.19, emb.8 → upd0.17, emb.41 → upd0.19, emb.35 → upd0.19, emb.26 → upd0.19, emb.6 → upd0.19 | 20/38 + 14/25 | 0.9916 | 1.06 | -0.010 | 0.895 | no |
| `nw_full_seed4` | NW | blown | weight | mse1x | 146 (61) | 31: upd0.17 → upd1.16, emb.10 → upd0.17, upd0.19 → upd1.12, emb.14 → upd0.19, emb.48 → upd0.19, emb.58 → upd0.19, emb.35 → upd0.19, emb.26 → upd0.19, emb.4 → upd0.2, emb.3 → upd0.2, emb.6 → upd0.19, upd0.7 → upd1.48, emb.34 → upd0.26, emb.24 → upd0.7, h.12 → upd0.17, emb.21 → upd0.7, emb.43 → upd0.19, emb.9 → upd0.17, emb.42 → upd0.19, h.4 → upd0.6, emb.52 → upd0.6, emb.22 → upd0.27, emb.18 → upd0.7, emb.24 → upd0.17, emb.57 → upd0.17, emb.40 → upd0.17, emb.55 → upd0.5, emb.1 → upd0.5, emb.25 → upd0.27, upd0.4 → upd1.55, emb.61 → upd0.4 | 34/38 + 23/25 | 0.9100 | 0.99 | -0.006 | 0.555 | no |
| `nw_full_seed4` | NW | blown | weight | mse2x | 146 (86) | 41: emb.46 → upd0.7, upd0.7 → upd1.37, emb.46 → upd0.26, emb.29 → upd0.7, upd0.17 → upd1.16, upd0.19 → upd1.12, emb.14 → upd0.19, emb.48 → upd0.19, emb.58 → upd0.19, emb.38 → upd0.19, emb.27 → upd0.19, emb.23 → upd0.26, emb.9 → upd0.26, upd0.27 → upd1.14, emb.4 → upd0.27, emb.49 → upd0.27, emb.7 → upd0.27, emb.19 → upd0.27, emb.3 → upd0.27, emb.41 → upd0.19, emb.60 → upd0.17, emb.42 → upd0.17, emb.11 → upd0.2, emb.36 → upd0.2, emb.51 → upd0.19, emb.37 → upd0.19, h.12 → upd0.17, emb.21 → upd0.7, emb.42 → upd0.19, upd0.6 → upd1.4, h.4 → upd0.6, emb.52 → upd0.6, emb.41 → upd0.26, emb.36 → upd0.5, emb.22 → upd0.5, emb.3 → upd0.5, emb.1 → upd0.5, upd0.4 → upd1.55, emb.29 → upd0.4, emb.61 → upd0.4, h.29 → upd0.6 | 14/38 + 8/25 | 0.7706 | 2.00 | -0.188 | 0.488 | no |
| `nw_full_seed4` | NW | blown | weight | mse5x | 146 (130) | 51: emb.46 → upd0.7, upd0.7 → upd1.37, emb.46 → upd0.26, emb.29 → upd0.7, upd0.17 → upd1.16, upd0.19 → upd1.12, emb.14 → upd0.19, emb.48 → upd0.19, emb.58 → upd0.19, emb.38 → upd0.19, emb.27 → upd0.19, emb.23 → upd0.26, emb.9 → upd0.26, upd0.27 → upd1.14, emb.4 → upd0.27, emb.49 → upd0.27, emb.7 → upd0.27, emb.19 → upd0.27, emb.3 → upd0.27, emb.5 → upd0.27, emb.1 → upd0.27, emb.34 → upd0.7, emb.6 → upd0.26, emb.60 → upd0.17, upd0.2 → upd1.16, emb.11 → upd0.2, emb.36 → upd0.2, upd0.17 → upd1.8, emb.5 → upd0.17, emb.51 → upd0.19, emb.31 → upd0.2, h.12 → upd0.17, emb.21 → upd0.7, emb.43 → upd0.19, emb.28 → upd0.26, emb.9 → upd0.17, upd0.27 → upd1.48, emb.42 → upd0.19, emb.52 → upd0.6, emb.8 → upd0.26, emb.57 → upd0.17, emb.40 → upd0.17, emb.33 → upd0.5, emb.27 → upd0.5, emb.55 → upd0.5, emb.22 → upd0.5, emb.3 → upd0.5, emb.29 → upd0.4, emb.9 → upd0.4, emb.61 → upd0.4, emb.57 → upd0.19 | 9/38 + 5/25 | 0.4797 | 4.95 | -0.406 | 0.240 | no |
| `nw_full_seed4` | NW | blown | weight | acc | 146 (68) | 32: upd0.17 → upd1.16, upd0.19 → upd1.12, emb.14 → upd0.19, emb.48 → upd0.19, emb.4 → upd0.2, emb.3 → upd0.2, upd0.7 → upd1.48, emb.24 → upd0.7, emb.51 → upd0.19, emb.37 → upd0.19, h.12 → upd0.17, emb.21 → upd0.7, emb.56 → upd0.26, emb.43 → upd0.19, emb.9 → upd0.17, emb.42 → upd0.19, h.4 → upd0.6, emb.52 → upd0.6, emb.57 → upd0.17, emb.59 → upd0.7, emb.36 → upd0.5, emb.39 → upd0.5, emb.27 → upd0.5, emb.55 → upd0.5, emb.22 → upd0.5, emb.1 → upd0.5, emb.25 → upd0.27, upd0.4 → upd1.55, emb.45 → upd0.4, emb.61 → upd0.4, emb.21 → upd0.4, emb.59 → upd0.27 | 31/38 + 22/25 | 0.9324 | 0.99 | +0.002 | 0.578 | no |
| `nw_full_seed4` | NW | blown | weight | strict | 146 (36) | 19: emb.10 → upd0.17, upd0.19 → upd1.12, emb.48 → upd0.19, emb.58 → upd0.19, emb.27 → upd0.19, emb.6 → upd0.26, emb.35 → upd0.19, emb.4 → upd0.2, emb.54 → upd0.27, emb.21 → upd0.7, emb.56 → upd0.26, emb.9 → upd0.17, h.4 → upd0.6, emb.52 → upd0.6, upd0.4 → upd1.55, emb.30 → upd0.4, emb.61 → upd0.4, upd0.4 → upd1.15, h.29 → upd0.6 | 35/38 + 24/25 | 0.9996 | 0.97 | +0.011 | 0.951 | no |
| `nw_full_seed4` | NW | blown | weight_grad | agr | 21 (3) | 2: upd0.12 → upd1.13, upd0.12 → upd1.20 | 10/38 + 8/25 | 0.9920 | 0.77 | +0.037 | 0.764 | no |
| `nw_full_seed4` | NW | blown | weight_grad | mse1x | 21 (6) | 4: upd0.12 → upd1.23, h.33 → upd0.12, h.13 → upd0.12, upd0.12 → upd1.13 | 1/38 + 0/25 | 0.6845 | 0.96 | -0.020 | 0.299 | no |
| `nw_full_seed4` | NW | blown | weight_grad | mse2x | 12 (12) | 5: upd0.12 → upd1.23, h.33 → upd0.12, h.13 → upd0.12, h.14 → upd0.12, upd0.12 → upd1.16 | 0/38 + 0/25 | 0.5232 | 1.96 | -0.182 | 0.203 | **yes** |
| `nw_full_seed4` | NW | blown | weight_grad | mse5x | 12 (12) | 5: upd0.12 → upd1.23, h.33 → upd0.12, h.13 → upd0.12, h.14 → upd0.12, upd0.12 → upd1.16 | 0/38 + 0/25 | 0.5232 | 1.96 | -0.182 | 0.203 | **yes** |
| `nw_full_seed4` | NW | blown | weight_grad | acc | 21 (5) | 3: upd0.12 → upd1.23, h.33 → upd0.12, upd0.12 → upd1.13 | 1/38 + 0/25 | 0.7450 | 0.64 | +0.048 | 0.365 | no |
| `nw_full_seed4` | NW | blown | weight_grad | strict | 21 (4) | 3: h.13 → upd0.12, upd0.12 → upd1.13, upd0.12 → upd1.20 | 1/38 + 0/25 | 0.7455 | 0.63 | +0.049 | 0.448 | no |
| `nw_full_seed4` | NW | blown | EAP | agr | 16 (4) | 1: upd0.12 → upd1.8 | 14/38 + 11/25 | 0.9987 | 0.82 | +0.027 | 0.850 | no |
| `nw_full_seed4` | NW | blown | EAP | mse1x | 16 (5) | 2: upd0.12 → upd1.16, h.47 → upd0.12 | 1/38 + 0/25 | 0.6527 | 0.96 | -0.046 | 0.308 | no |
| `nw_full_seed4` | NW | blown | EAP | mse2x | 5 (4) | 3: upd0.12 → upd1.16, upd0.12 → upd1.63, h.14 → upd0.12 | 0/38 + 0/25 | 0.5077 | 1.84 | -0.183 | 0.147 | **yes** |
| `nw_full_seed4` | NW | blown | EAP | mse5x | 4 (4) | 3: upd0.12 → upd1.16, upd0.12 → upd1.63, upd0.12 → upd1.23 | 0/38 + 0/25 | 0.4873 | 2.76 | -0.206 | 0.108 | **yes** |
| `nw_full_seed4` | NW | blown | EAP | acc | 16 (5) | 2: upd0.12 → upd1.16, h.33 → upd0.12 | 1/38 + 0/25 | 0.7385 | 0.67 | +0.037 | 0.375 | no |
| `nw_full_seed4` | NW | blown | EAP | strict | 16 (3) | 2: upd0.12 → upd1.8, h.13 → upd0.12 | 1/38 + 0/25 | 0.7557 | 0.59 | +0.064 | 0.457 | no |
| `nw_full_seed4` | NW | blown | EAP-IG | agr | 15 (4) | 1: upd0.12 → upd1.8 | 14/38 + 11/25 | 0.9987 | 0.82 | +0.027 | 0.850 | no |
| `nw_full_seed4` | NW | blown | EAP-IG | mse1x | 15 (5) | 2: upd0.12 → upd1.16, h.47 → upd0.12 | 1/38 + 0/25 | 0.6527 | 0.96 | -0.046 | 0.308 | no |
| `nw_full_seed4` | NW | blown | EAP-IG | mse2x | 10 (6) | 3: upd0.12 → upd1.16, upd0.12 → upd1.63, h.14 → upd0.12 | 0/38 + 0/25 | 0.5077 | 1.84 | -0.183 | 0.147 | **yes** |
| `nw_full_seed4` | NW | blown | EAP-IG | mse5x | 4 (4) | 3: upd0.12 → upd1.16, upd0.12 → upd1.63, upd0.12 → upd1.23 | 0/38 + 0/25 | 0.4873 | 2.76 | -0.206 | 0.108 | **yes** |
| `nw_full_seed4` | NW | blown | EAP-IG | acc | 15 (5) | 2: upd0.12 → upd1.16, h.48 → upd0.12 | 2/38 + 0/25 | 0.7446 | 0.53 | +0.070 | 0.351 | no |
| `nw_full_seed4` | NW | blown | EAP-IG | strict | 15 (3) | 2: upd0.12 → upd1.8, h.13 → upd0.12 | 1/38 + 0/25 | 0.7557 | 0.59 | +0.064 | 0.457 | no |
| `nw_full_seed4` | NW | contrast | weight_grad | agr | 93 (57) | 32: upd0.9 → upd1.12, upd0.9 → upd1.5, upd0.9 → upd1.17, upd0.9 → upd1.15, upd0.9 → upd1.38, upd0.9 → upd1.57, upd0.9 → upd1.50, upd0.9 → upd1.24, upd0.30 → upd1.5, h.58 → upd0.30, upd0.8 → upd1.16, h.33 → upd0.8, h.23 → upd0.8, h.13 → upd0.8, upd0.8 → upd1.23, upd0.10 → upd1.47, h.33 → upd0.10, h.23 → upd0.10, h.63 → upd0.10, emb.38 → upd0.9, upd0.8 → upd1.20, upd0.30 → upd1.55, h.53 → upd0.10, upd0.8 → upd1.63, h.57 → upd0.30, upd0.10 → upd1.32, upd0.10 → upd1.8, upd0.10 → upd1.30, msg0.28 → msg1.12, h.62 → msg0.28, h.21 → upd0.30, upd0.30 → upd1.46 | 1/38 + 0/25 | 0.9904 | 1.10 | -0.010 | 0.889 | no |
| `nw_full_seed4` | NW | contrast | weight_grad | mse1x | 93 (53) | 25: upd0.9 → upd1.43, upd0.9 → upd1.57, upd0.9 → upd1.50, upd0.9 → upd1.24, upd0.30 → upd1.5, h.58 → upd0.30, upd0.8 → upd1.16, h.33 → upd0.8, h.23 → upd0.8, h.13 → upd0.8, h.63 → upd0.8, h.20 → upd0.8, h.16 → upd0.8, h.48 → upd0.8, upd0.8 → upd1.23, upd0.9 → upd1.44, upd0.8 → upd1.13, upd0.10 → upd1.47, h.13 → upd0.10, emb.38 → upd0.9, upd0.10 → upd1.13, emb.47 → upd0.9, upd0.10 → upd1.30, upd0.9 → upd1.22, upd0.30 → upd1.46 | 6/38 + 6/25 | 0.9835 | 1.00 | -0.000 | 0.859 | no |
| `nw_full_seed4` | NW | contrast | weight_grad | mse2x | 41 (28) | 18: upd0.9 → upd1.12, upd0.9 → upd1.5, upd0.9 → upd1.32, upd0.9 → upd1.57, upd0.9 → upd1.40, upd0.9 → upd1.50, upd0.9 → upd1.24, upd0.30 → upd1.5, h.58 → upd0.30, upd0.8 → upd1.16, h.33 → upd0.8, h.23 → upd0.8, h.13 → upd0.8, h.63 → upd0.8, h.20 → upd0.8, h.16 → upd0.8, h.14 → upd0.8, upd0.8 → upd1.23 | 0/38 + 0/25 | 0.9375 | 1.90 | -0.031 | 0.620 | **yes** |
| `nw_full_seed4` | NW | contrast | weight_grad | mse5x | 10 (9) | 6: upd0.9 → upd1.12, upd0.9 → upd1.5, upd0.9 → upd1.32, upd0.9 → upd1.17, upd0.9 → upd1.15, upd0.9 → upd1.42 | 0/38 + 0/25 | 0.8476 | 3.62 | -0.081 | 0.618 | **yes** |
| `nw_full_seed4` | NW | contrast | weight_grad | acc | 93 (57) | 29: upd0.9 → upd1.17, upd0.9 → upd1.57, upd0.9 → upd1.50, upd0.9 → upd1.24, upd0.9 → upd1.11, upd0.30 → upd1.5, h.58 → upd0.30, upd0.8 → upd1.16, h.33 → upd0.8, h.23 → upd0.8, h.13 → upd0.8, h.63 → upd0.8, h.20 → upd0.8, h.16 → upd0.8, h.14 → upd0.8, upd0.8 → upd1.23, upd0.9 → upd1.44, upd0.9 → upd1.21, h.13 → upd0.10, upd0.30 → upd1.55, h.57 → upd0.30, upd0.10 → upd1.8, upd0.10 → upd1.30, upd0.9 → upd1.37, upd0.10 → upd1.20, upd0.8 → upd1.62, upd0.9 → upd1.22, upd0.30 → upd1.41, upd0.8 → upd1.48 | 1/38 + 0/25 | 0.9795 | 1.19 | +0.000 | 0.760 | no |
| `nw_full_seed4` | NW | contrast | weight_grad | strict | 93 (51) | 23: upd0.9 → upd1.43, upd0.9 → upd1.57, upd0.9 → upd1.50, upd0.9 → upd1.24, h.58 → upd0.30, upd0.8 → upd1.16, h.33 → upd0.8, h.23 → upd0.8, h.13 → upd0.8, h.63 → upd0.8, h.16 → upd0.8, h.14 → upd0.8, h.8 → upd0.8, upd0.8 → upd1.23, upd0.9 → upd1.44, upd0.8 → upd1.13, upd0.10 → upd1.47, h.13 → upd0.10, h.57 → upd0.30, upd0.8 → upd1.8, upd0.10 → upd1.30, upd0.9 → upd1.22, upd0.30 → upd1.46 | 6/38 + 4/25 | 0.9842 | 1.00 | +0.001 | 0.878 | no |
| `nw_full_seed4` | NW | contrast | EAP | agr | 70 (23) | 10: upd0.12 → upd1.8, upd0.8 → upd1.23, h.8 → upd0.8, h.20 → upd0.8, upd0.8 → upd1.13, upd0.10 → upd1.33, emb.15 → upd0.8, h.58 → upd0.10, upd0.10 → upd1.32, upd0.12 → upd1.60 | 0/38 + 0/25 | 0.9916 | 0.93 | +0.014 | 0.848 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP | mse1x | 14 (9) | 4: upd0.12 → upd1.16, upd0.12 → upd1.33, upd0.8 → upd1.23, h.8 → upd0.8 | 0/38 + 0/25 | 0.7720 | 0.91 | -0.040 | 0.313 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP | mse2x | 10 (6) | 3: upd0.12 → upd1.16, upd0.12 → upd1.63, upd0.12 → upd1.33 | 0/38 + 0/25 | 0.5647 | 1.82 | -0.148 | 0.144 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP | mse5x | 4 (4) | 3: upd0.12 → upd1.16, upd0.12 → upd1.63, upd0.12 → upd1.23 | 0/38 + 0/25 | 0.4873 | 2.76 | -0.206 | 0.108 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP | acc | 25 (17) | 8: upd0.12 → upd1.16, upd0.8 → upd1.23, h.8 → upd0.8, h.20 → upd0.8, h.47 → upd0.8, h.62 → upd0.8, h.63 → upd0.8, upd0.12 → upd1.46 | 0/38 + 0/25 | 0.8815 | 0.81 | +0.006 | 0.466 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP | strict | 79 (39) | 18: upd0.12 → upd1.8, upd0.8 → upd1.23, h.8 → upd0.8, h.20 → upd0.8, h.47 → upd0.8, h.62 → upd0.8, h.13 → upd0.8, upd0.8 → upd1.13, h.14 → upd0.8, upd0.8 → upd1.33, upd0.8 → upd1.20, upd0.10 → upd1.33, emb.16 → upd0.8, upd0.12 → upd1.60, emb.20 → upd0.8, upd0.16 → upd1.5, h.37 → upd0.16, h.32 → upd0.16 | 1/38 + 0/25 | 0.9736 | 0.94 | +0.005 | 0.760 | no |
| `nw_full_seed4` | NW | contrast | EAP-IG | agr | 66 (28) | 12: upd0.12 → upd1.37, upd0.12 → upd1.8, upd0.7 → upd1.37, upd0.8 → upd1.23, upd0.12 → upd1.51, h.62 → upd0.8, upd0.12 → upd1.46, upd0.7 → upd1.43, upd0.16 → upd1.5, h.62 → upd0.16, upd0.7 → upd1.17, upd0.12 → upd1.60 | 3/38 + 0/25 | 0.9903 | 0.81 | +0.033 | 0.793 | no |
| `nw_full_seed4` | NW | contrast | EAP-IG | mse1x | 20 (13) | 5: upd0.12 → upd1.16, upd0.7 → upd1.37, upd0.12 → upd1.33, upd0.8 → upd1.23, h.8 → upd0.8 | 0/38 + 0/25 | 0.7980 | 0.85 | -0.017 | 0.375 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP-IG | mse2x | 14 (10) | 4: upd0.12 → upd1.16, upd0.12 → upd1.63, upd0.7 → upd1.37, upd0.12 → upd1.48 | 0/38 + 0/25 | 0.5761 | 1.92 | -0.158 | 0.163 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP-IG | mse5x | 6 (6) | 3: upd0.12 → upd1.16, upd0.12 → upd1.63, upd0.12 → upd1.62 | 0/38 + 0/25 | 0.5069 | 2.55 | -0.198 | 0.119 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP-IG | acc | 22 (14) | 5: upd0.12 → upd1.16, upd0.7 → upd1.37, upd0.8 → upd1.23, h.8 → upd0.8, upd0.12 → upd1.51 | 0/38 + 0/25 | 0.8843 | 0.81 | +0.008 | 0.501 | **yes** |
| `nw_full_seed4` | NW | contrast | EAP-IG | strict | 66 (27) | 13: upd0.12 → upd1.37, upd0.12 → upd1.8, upd0.7 → upd1.37, upd0.12 → upd1.33, upd0.8 → upd1.23, h.8 → upd0.8, h.62 → upd0.8, upd0.12 → upd1.46, h.20 → upd0.8, h.13 → upd0.8, upd0.7 → upd1.30, upd0.7 → upd1.43, h.37 → upd0.16 | 1/38 + 0/25 | 0.9181 | 0.75 | +0.027 | 0.557 | no |
| `nw_full_seed1` | NW | blown | weight | agr | 32 (14) | 9: emb.26 → upd0.8, emb.37 → upd0.7, emb.5 → upd0.7, emb.58 → upd0.8, emb.24 → upd0.8, emb.41 → upd0.10, upd0.17 → upd1.52, msg0.11 → msg1.12, upd0.28 → upd1.28 | 0/20 + 0/15 | 0.9937 | 1.26 | -0.047 | 0.858 | **yes** |
| `nw_full_seed1` | NW | blown | weight | mse1x | 49 (8) | 2: emb.58 → upd0.8, emb.62 → upd0.10 | 19/20 + 12/15 | 1.0000 | 1.00 | +0.001 | 0.996 | no |
| `nw_full_seed1` | NW | blown | weight | mse2x | 32 (23) | 13: emb.26 → upd0.8, emb.37 → upd0.7, emb.5 → upd0.7, emb.58 → upd0.8, emb.24 → upd0.8, emb.24 → upd0.10, upd0.17 → upd1.14, emb.35 → upd0.17, emb.58 → upd0.17, upd0.17 → upd1.52, emb.12 → upd0.17, upd0.17 → upd1.50, upd0.28 → upd1.28 | 0/20 + 0/15 | 0.8390 | 1.99 | -0.188 | 0.471 | **yes** |
| `nw_full_seed1` | NW | blown | weight | mse5x | 49 (32) | 12: emb.26 → upd0.8, upd0.7 → upd1.8, emb.56 → upd0.7, emb.58 → upd0.8, msg1.12 → upd0.8, emb.24 → upd0.8, upd0.10 → upd1.60, emb.41 → upd0.10, emb.35 → upd0.17, edge_attr.0 → msg0.11, emb.42 → upd0.28, emb.62 → upd0.10 | 1/20 + 0/15 | 0.6977 | 4.86 | -0.314 | 0.329 | no |
| `nw_full_seed1` | NW | blown | weight | acc | 49 (10) | 2: emb.58 → upd0.8, emb.62 → upd0.10 | 19/20 + 12/15 | 1.0000 | 1.00 | +0.001 | 0.996 | no |
| `nw_full_seed1` | NW | blown | weight | strict | 49 (4) | 1: emb.58 → upd0.8 | 19/20 + 12/15 | 1.0000 | 1.00 | +0.000 | 0.997 | no |
| `nw_full_seed1` | NW | blown | weight_grad | agr | 17 (5) | 4: upd0.2 → upd1.19, upd0.2 → upd1.20, upd0.2 → upd1.46, upd0.2 → upd1.30 | 1/20 + 0/15 | 0.9989 | 0.67 | +0.037 | 0.805 | no |
| `nw_full_seed1` | NW | blown | weight_grad | mse1x | 4 (2) | 2: upd0.2 → upd1.50, upd0.2 → upd1.13 | 0/20 + 0/15 | 0.9096 | 0.33 | +0.121 | 0.699 | **yes** |
| `nw_full_seed1` | NW | blown | weight_grad | mse2x | 4 (2) | 2: upd0.2 → upd1.50, upd0.2 → upd1.13 | 0/20 + 0/15 | 0.9096 | 0.33 | +0.121 | 0.699 | **yes** |
| `nw_full_seed1` | NW | blown | weight_grad | mse5x | 2 (1) | 1: upd0.2 → upd1.49 | 0/20 + 0/15 | 0.6609 | 2.54 | -0.090 | 0.490 | **yes** |
| `nw_full_seed1` | NW | blown | weight_grad | acc | 4 (2) | 2: upd0.2 → upd1.50, upd0.2 → upd1.13 | 0/20 + 0/15 | 0.9096 | 0.33 | +0.121 | 0.699 | **yes** |
| `nw_full_seed1` | NW | blown | weight_grad | strict | 4 (2) | 2: upd0.2 → upd1.50, upd0.2 → upd1.13 | 0/20 + 0/15 | 0.9096 | 0.33 | +0.121 | 0.699 | **yes** |
| `nw_full_seed1` | NW | blown | EAP | agr | 50 (4) | 1: upd0.14 → upd1.30 | 1/20 + 0/15 | 0.9986 | 1.19 | -0.024 | 0.754 | no |
| `nw_full_seed1` | NW | blown | EAP | mse1x | 21 (3) | 2: upd0.31 → upd1.14, upd0.14 → upd1.30 | 0/20 + 0/15 | 0.9424 | 0.53 | +0.059 | 0.605 | **yes** |
| `nw_full_seed1` | NW | blown | EAP | mse2x | 12 (2) | 1: upd0.31 → upd1.47 | 0/20 + 0/15 | 0.6554 | 1.23 | -0.053 | 0.425 | **yes** |
| `nw_full_seed1` | NW | blown | EAP | mse5x | 6 (2) | 1: upd0.2 → upd1.49 | 0/20 + 0/15 | 0.6609 | 2.54 | -0.090 | 0.490 | **yes** |
| `nw_full_seed1` | NW | blown | EAP | acc | 21 (3) | 2: upd0.31 → upd1.14, upd0.14 → upd1.30 | 0/20 + 0/15 | 0.9424 | 0.53 | +0.059 | 0.605 | **yes** |
| `nw_full_seed1` | NW | blown | EAP | strict | 21 (3) | 2: upd0.31 → upd1.14, upd0.14 → upd1.30 | 0/20 + 0/15 | 0.9424 | 0.53 | +0.059 | 0.605 | **yes** |
| `nw_full_seed1` | NW | blown | EAP-IG | agr | 7 (3) | 2: upd0.17 → upd1.14, upd0.17 → upd1.52 | 2/20 + 0/15 | 0.9919 | 1.11 | -0.026 | 0.874 | no |
| `nw_full_seed1` | NW | blown | EAP-IG | mse1x | 7 (3) | 2: upd0.17 → upd1.30, h.44 → upd0.2 | 12/20 + 12/15 | 0.8842 | 0.24 | +0.137 | 0.568 | no |
| `nw_full_seed1` | NW | blown | EAP-IG | mse2x | 7 (6) | 4: upd0.17 → upd1.14, upd0.17 → upd1.52, h.44 → upd0.2, upd0.17 → upd1.23 | 1/20 + 0/15 | 0.8492 | 0.40 | +0.101 | 0.402 | no |
| `nw_full_seed1` | NW | blown | EAP-IG | mse5x | 7 (6) | 4: upd0.17 → upd1.14, upd0.17 → upd1.52, h.44 → upd0.2, upd0.17 → upd1.23 | 1/20 + 0/15 | 0.8492 | 0.40 | +0.101 | 0.402 | no |
| `nw_full_seed1` | NW | blown | EAP-IG | acc | 7 (2) | 2: h.44 → upd0.2, upd0.17 → upd1.23 | 11/20 + 9/15 | 0.8828 | 0.23 | +0.140 | 0.617 | no |
| `nw_full_seed1` | NW | blown | EAP-IG | strict | 7 (2) | 2: h.44 → upd0.2, upd0.17 → upd1.23 | 11/20 + 9/15 | 0.8828 | 0.23 | +0.140 | 0.617 | no |
| `nw_full_seed1` | NW | contrast | weight_grad | agr | 27 (8) | 5: upd0.23 → upd1.8, h.14 → upd0.23, h.47 → upd0.23, h.40 → upd0.28, h.24 → upd0.28 | 2/20 + 1/15 | 0.9938 | 1.19 | -0.031 | 0.764 | no |
| `nw_full_seed1` | NW | contrast | weight_grad | mse1x | 27 (13) | 8: msg1.30 → upd0.23, h.20 → msg0.10, h.47 → upd0.28, h.40 → upd0.28, h.24 → upd0.28, msg0.10 → msg1.27, h.30 → upd0.28, h.7 → upd0.28 | 8/20 + 7/15 | 0.7803 | 0.90 | +0.019 | 0.225 | no |
| `nw_full_seed1` | NW | contrast | weight_grad | mse2x | 12 (11) | 5: upd0.23 → upd1.8, h.14 → upd0.23, h.47 → upd0.23, h.47 → upd0.28, h.40 → upd0.28 | 0/20 + 0/15 | 0.9554 | 1.46 | -0.068 | 0.628 | **yes** |
| `nw_full_seed1` | NW | contrast | weight_grad | mse5x | 12 (11) | 5: upd0.23 → upd1.8, h.14 → upd0.23, h.47 → upd0.23, h.47 → upd0.28, h.40 → upd0.28 | 0/20 + 0/15 | 0.9554 | 1.46 | -0.068 | 0.628 | **yes** |
| `nw_full_seed1` | NW | contrast | weight_grad | acc | 27 (8) | 2: upd0.23 → upd1.8, h.14 → upd0.28 | 18/20 + 15/15 | 1.0000 | 0.99 | +0.002 | 0.992 | no |
| `nw_full_seed1` | NW | contrast | weight_grad | strict | 27 (11) | 3: msg1.30 → upd0.23, h.20 → msg0.10, h.24 → upd0.28 | 18/20 + 14/15 | 0.9626 | 0.60 | +0.058 | 0.718 | no |
| `nw_full_seed1` | NW | contrast | EAP | agr | 21 (3) | 2: upd0.14 → upd1.30, upd0.2 → upd1.19 | 0/20 + 0/15 | 0.9986 | 1.13 | -0.018 | 0.815 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP | mse1x | 12 (2) | 2: upd0.2 → upd1.13, upd0.31 → upd1.14 | 0/20 + 0/15 | 0.8183 | 0.26 | +0.132 | 0.565 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP | mse2x | 11 (5) | 2: upd0.14 → upd1.30, upd0.2 → upd1.13 | 0/20 + 0/15 | 0.9882 | 0.66 | +0.037 | 0.694 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP | mse5x | 2 (2) | 1: upd0.14 → upd1.16 | 0/20 + 0/15 | 0.8121 | 2.93 | -0.194 | 0.243 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP | acc | 12 (2) | 2: upd0.2 → upd1.13, upd0.31 → upd1.14 | 0/20 + 0/15 | 0.8183 | 0.26 | +0.132 | 0.565 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP | strict | 12 (2) | 2: upd0.2 → upd1.13, upd0.31 → upd1.14 | 0/20 + 0/15 | 0.8183 | 0.26 | +0.132 | 0.565 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP-IG | agr | 7 (4) | 3: upd0.17 → upd1.14, upd0.17 → upd1.52, upd0.28 → upd1.28 | 0/20 + 0/15 | 0.9926 | 1.15 | -0.032 | 0.901 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP-IG | mse1x | 65 (14) | 8: upd0.17 → upd1.30, upd0.17 → upd1.24, upd0.28 → upd1.1, upd0.28 → upd1.20, upd0.17 → upd1.47, upd0.28 → upd1.7, upd0.17 → upd1.61, upd0.2 → upd1.13 | 0/20 + 0/15 | 0.9739 | 0.54 | +0.061 | 0.566 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP-IG | mse2x | 7 (6) | 3: upd0.17 → upd1.14, upd0.17 → upd1.52, upd0.28 → upd1.28 | 0/20 + 0/15 | 0.9926 | 1.15 | -0.032 | 0.901 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP-IG | mse5x | 6 (6) | 3: upd0.17 → upd1.14, upd0.17 → upd1.52, upd0.14 → upd1.16 | 0/20 + 0/15 | 0.8429 | 2.78 | -0.174 | 0.355 | **yes** |
| `nw_full_seed1` | NW | contrast | EAP-IG | acc | 25 (5) | 3: upd0.17 → upd1.23, upd0.17 → upd1.7, upd0.28 → upd1.16 | 0/20 + 1/15 | 0.9997 | 0.99 | +0.001 | 0.956 | no |
| `nw_full_seed1` | NW | contrast | EAP-IG | strict | 65 (11) | 4: upd0.17 → upd1.7, upd0.17 → upd1.47, upd0.17 → upd1.61, upd0.2 → upd1.13 | 0/20 + 0/15 | 0.9800 | 0.53 | +0.064 | 0.741 | **yes** |
