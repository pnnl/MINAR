# External dependency: CLRS

`new_experiments/clrs/` is an unmodified clone of the DeepMind CLRS benchmark and is not committed here.
To recreate it:

```
git clone https://github.com/google-deepmind/clrs.git new_experiments/clrs
git -C new_experiments/clrs checkout 9850007
```

`new_experiments/SALSA-CLRS/` is vendored from https://github.com/jkminder/SALSA-CLRS (upstream commit 3c12bde) with local modifications.
