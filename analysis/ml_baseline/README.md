# Learned baseline on Y-geo (FNO)

These scripts produced the learned baseline of the article. A Fourier neural operator (FNO) is trained on the near-field grids of
the task Y-geo of the ML set. Training uses split B0. The evaluation covers B1, B2, B3 and B4, each reported on its own. Two seeds
were run. The FNO and its loss (masked relative L2) are in `fno.py`: they are the model of an earlier small test (G1b), with the
same code.

## Requirements

- Python 3.13 with NumPy and h5py, in the versions of `requirements.txt`.
- **PyTorch is an optional dependency.** It is not in `requirements.txt`, and only `train_fno_ygeo.py`, `cpu_timing.py` and `fno.py`
  need it. The tested version is torch 2.15.0, with Python 3.13.13 and NumPy 2.5.5.
- `train_fno_ygeo.py` runs on the Apple MPS device (`torch.device("mps")`), as in the run of the article (Apple silicon Mac). Other
  devices would need a change of that line. `cpu_timing.py` runs on the CPU. The other scripts need neither PyTorch nor a GPU.

## Inputs

- The ML set of the data record, in `DATA/ml_v1.0/` (environment variable `CYLSCAT_DATA` = `DATA`):
  - `M_<subfamily>_ka{5,10,20}.h5`, group `grid/` (`us`, `mask`, `phi0`);
  - `Yphi0_ka{10,20,40}.h5`, group `grid_phi0/`;
  - `cases.jsonl` (fields `tier` and `tier_near`).
  The files `M_*_ka40.h5` have no grid and are skipped.
- The splits: `src/cylscat/benchmark/splits.json`.

## Steps

Run the scripts from any folder: `python analysis/ml_baseline/<script>`. All outputs go to `OUT/ml_baseline/`, where
`OUT` = `CYLSCAT_ANALYSIS_OUT` (default `analysis/output`).

1. `python prepare_ygeo.py <folder>` writes one flat float32 array per split (`Y_<split>.npy`), plus `meta_<split>.npz`, `M.npy` and
   `cases.json`, into `<folder>`. It also writes `ygeo_data_summary.json`. The arrays take about 7.5 GB.
2. `bash run.sh <folder>` trains seeds 0 and 1 one after the other, with `nice 10`. It uses the interpreter `$PYTHON` (default
   `python3`). Each seed resumes from its checkpoint `<folder>/ckpt_seed<n>.pt`, and a finished seed is skipped. On macOS the script
   waits while the memory level `kern.memorystatus_level` is below 40; on other systems this wait is skipped. Give `<folder>` as an
   absolute path (the script changes to its own folder).
   One seed alone: `python train_fno_ygeo.py <folder> --seed 0 [--epochs 100] [--stop E] [--label name]`.
   Outputs: `ygeo_seed<n>.json` (settings, log per epoch, full evaluation) and `ygeo_seed<n>_samples.npz` (error per sample).
3. `python summary.py` merges the two seeds into `ygeo_summary.json` and writes the LaTeX table `ygeo_table.tex`.
4. `python b3_breakdown.py <folder>` splits the B3 error by subfamily and polarization (`b3_breakdown.json`).
   `python exclusion_effect.py <folder>` gives the medians of B0, B1 and B2 without the two flagged shapes (`exclusion_effect.json`).
5. Optional: `python cpu_timing.py [threads ...]` measures the time of one training step on the CPU (`cpu_timing.json`).

## Splits used by the article

- `prepare_ygeo.py` takes the split of each shape from the field `shape_split` of `splits.json`. That field still assigns the two
  flagged shapes `ml_smooth_0238` (B0) and `ml_smooth_0293` (B2). The data card describes them under "Flagged shapes".
- So B0 has 640 shapes and B2 has 160, as in the run of the article. Training uses 23 040 samples. B1 has 7 680 samples, B2 7 680,
  B3 9 600, B4Y 5 120, R10 1 280 and R20 2 560.
- The numbers of the article were computed with these pre-exclusion splits. The lists `shapes` and the field `excluded` of
  `splits.json` remove the two shapes.
- `exclusion_effect.py` measures the effect of the removal on the evaluation. In the run of the article, the medians of B0, B1 and
  B2 changed by 0.28 % at most.
- `cylscat.benchmark.mlset.load(..., include_excluded=True)` gives the same pre-exclusion splits; without it the published splits
  hold 23 004 training samples (B0 639, B2 159 shapes).

## Order of the rows

- The rows of B0, B1 and B2 come in the same order as in the run of the article, so the training batches are the same.
- The rows of B3, B4Y, R10 and R20 come in a different order. The reason is that the file names of the data and the identifiers of
  the Y-φ0 records sort differently.
- The full evaluation does not depend on the order: median, p90 and largest error. Only the mean can differ in the last digit.
- The quick per-epoch medians of B3 and B4Y use other samples. Each is computed on 256 samples.

## The run of the article

Recorded in the output files of the run:

| | seed 0 | seed 1 |
|---|---|---|
| training time (100 epochs x 1 152 steps) | 12 447 s | 12 329 s |
| median time per step (batch 20) | 0.104 s | 0.105 s |
| full evaluation | 99 s | 100 s |
| peak MPS driver memory / peak resident set | 2.47 GB / 3.95 GB | 2.47 GB / 3.95 GB |

- The FNO has 16 786 146 real parameters, with complex weights counted twice.
- `prepare_ygeo.py` took 9.2 s, with a peak resident set of 7.4 GB (memory-mapped output included).
- On the CPU (Apple M5 Max, as recorded by `cpu_timing.py`), one training step took 1.17 s with 1 thread, 0.97 s with 3 and 0.92 s with 6.
- We did not test whether a rerun on MPS reproduces the numbers bit for bit.
