# BFS circuit formation over training

Rerun of `new_experiments/salsa-clrs_bfs_performance.ipynb` with the BFS circuit of each seed in the listed configuration (settled: EAP-IG, zero corruption, |score| after summing, K = 10000; Fid^- is on evaluation samples 128..255). Its mask, found on the final checkpoint, is applied to every training checkpoint; accuracy is on the val split (1000 graphs). `model` is the full model recomputed with the same pipeline.

| seed | method | corruption | K | edges | Fid^- | epoch 0 circuit / model | epoch 50 | epoch 100 | epoch 150 | epoch 199 | max |logged - recomputed| model acc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | EAP-IG | zero | 10000 | 9955 | 0.0459 | 0.785 / 0.949 | 0.906 / 0.998 | 0.952 / 0.999 | 0.910 / 0.997 | 0.940 / 0.999 | 0.0000 |
| 1 | EAP-IG | zero | 10000 | 9955 | 0.0327 | 0.871 / 0.956 | 0.738 / 0.999 | 0.732 / 0.998 | 0.903 / 0.999 | 0.928 / 0.998 | 0.0000 |
| 2 | EAP-IG | zero | 10000 | 9930 | 0.2378 | 0.873 / 0.969 | 0.670 / 0.998 | 0.557 / 0.999 | 0.853 / 0.998 | 0.865 / 0.999 | 0.0000 |
