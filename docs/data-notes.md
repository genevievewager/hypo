# Data notes: missing `utils`, binning, `valid`, unit labels

Read-only investigation. Nothing was copied into hypo. Session used for checks: `/data/ecephys/Shai_Daniel_12032026/1120_02052024_2rooms` (also peeked at `7394_18072024_2roomsB`).

## 1. Where the `utils` package is

`/data/ecephys/Shai_Daniel_12032026/data_loader.py` and `preprocess.py` are three-line wrappers (`from utils.data_loader import *`, `from utils.preprocess import *`). There is no `utils/` in the data folder.

`/home/gmwager/projects/npx_analysis_Gen/utils/` exists but is only a stub:

| File | Content |
|---|---|
| `utils/__init__.py` | one comment line |
| `utils/data_loader.py` (77 lines) | `load_data(session_dir)`: reads `postions_dataset.csv`, `dataset.csv`, `dataset_polar.csv`, `spike_rate_dataset.csv` (first 100 rows only), `clusters_dataset.csv` (first 500 rows only), `config.yaml`, `border_cell_metrics.csv`, path of `positions_scaler.pkl`, into a dict. Plain `pd.read_csv`. |
| `utils/preprocess.py` (7 lines) | empty (`__all__ = []`), docstring says "add symbols here if you restore preprocessing helpers" |

So `utils.data_loader.load_data` is recoverable, and trivial (core.data.Session already does more). The real preprocessing (`utils.preprocess`, `utils.helpers`, `utils.visualization`) is not in npx_analysis_Gen, not tracked by any git repo (npx_analysis_Gen has no history), and not elsewhere under `/home/gmwager/projects` (searched for `spike_count_rect`, `postions_dataset`, `spike_rate_dataset`; only consumers found). Only evidence of it is the logs `preprocess_done.log` / `preprocess.log` in each session folder: they were produced on Daniel's Windows machine (`C:\Users\danielzur\...\NeuroPixel_v2\data\...`, Oct 2025), module names `utils.preprocess`, `utils.helpers`, `utils.visualization`. The original code is with Daniel (the `NeuroPixel_v2` repo); ask him if exact preprocessing code is needed.

No Kilosort, Bombcell, LSS or position-tracking code exists in npx_analysis_Gen. Nothing there produces `postions_dataset.csv`, `spike_rate_dataset.csv` or `clusters_dataset.csv`; the code there only consumes them.

### Useful code in npx_analysis_Gen (consumers; reference by path, not copied)
Root `/home/gmwager/projects/npx_analysis_Gen/`:
- `code/place_cells_analysis/place_cells_analysis.py` (56 KB): per-room rate maps from `dataset.csv` (2 cm bins, Gaussian sigma 1.5 bins, occupancy minimum 10), Skaggs spatial information with shuffle threshold, split-half stability, cross-room correlation, place-cell criteria (min mean rate 0.05 Hz), rate-map PDFs, peak-uniformity chi-square. Uses columns `Cell_*`, `X,Y,V,HD,valid,room`.
- `code/place_cells_analysis/spatial_information.py`, `spatial_stability.py`: split-out versions of the SI and stability metrics.
- `code/place_cells_analysis/bayesian_decoding.py`: position Bayesian decoding from rate maps.
- `code/decoder_daniel/plot_decoder_metrics.py`: plots decoder results (`results/decoder_combined.csv`).
- `context/place_cells_analysis/`: reference clones/papers (neurospatial, spatial-maps, Skaggs/Information-PC-Paper, phase-precession, PointProcessDecoder, bayesian-position-decoding in MATLAB). Library material, not lab pipeline.
- `data/7394_18072024_2roomsB/`: a local copy of one session (do not duplicate).

Other relevant, related repos (outside the requested folder): `/home/gmwager/projects/hippo-r5/docs/real_data_quadrant/PLAN.md` (sections 2, 3.0a, 3.0c document the same CSVs and the causal-window rule); `hippo-traj/agents/data_quality/` (`run_default_arm_metrics.py`, `matching/derived_config.py`: loaders that drop NON-SOMA units and apply the valid fraction filter).

## 2. Binning and smoothing (confirmed)

Verified on `1120_02052024_2rooms`, `spike_rate_dataset.csv`, cell 2:
- Timestamps step exactly 0.05 s (20 Hz grid). `spike_count_bin` is the raw spike count in a 50 ms bin.
- `spike_count_rect` = centered 5-bin sum of `spike_count_bin` (window `[t-0.125, t+0.125)`, 0.25 s). Matches `rolling(5, center=True).sum()` exactly everywhere except the first/last 2 rows of the file, where the window uses spikes beyond the trimmed time range (e.g. first row t=49.95: bin=0 but rect=3).
- `spike_rate` = `spike_count_rect / 0.25` (Hz), exact.
- `dataset.csv` `Cell_<id>` columns equal `spike_count_rect` (max abs diff 0.0 over 1329 rows checked). So `dataset.csv` is non-causal: each row carries 0.125 s of future spikes. Each spike appears in five consecutive rows (sum/n_spikes about 5).
- hippo-r5 PLAN.md 3.0a independently checked 3 sessions by re-binning spike times and found the same centered 0.25 s rule (exact match fraction 1.0; start- or end-aligned windows do not match; spike times and dataset clock offset 0).
- `clusters_dataset.csv` has one row per unit, with `timestamp` = comma-joined spike times in seconds on the same clock.
- Position columns `X,Y` in `postions_dataset.csv` are room-local cm; those in `dataset.csv` are normalized (per hippo-r5 PLAN.md), so use positions file for coordinates.

For causal models use `spike_count_bin` (`Session.binned_counts()`) or spike times.

## 3. Position tracking, `valid` flag and interpolation

Reconstructed from logs and the `tracking_stats_*.csv` files (the code itself is missing):
- Raw tracking is in `AnalyzedLog.mat` (`S` struct; MATLAB). Logs: "Estimated FPS about 20.026 (median-based)", "Resampling positions to 20.0 Hz grid with interpolation and smoothing". Four tracking streams are compared (`TC_HeadPos`, `PC_HeadPos` (is_primary), `PC_TailPos`, `EC_TailPos`, in `tracking_stats_fps_stats.csv`/`_summary.csv`). The primary stream is `PC_HeadPos`.
- Then points outside the room boundary polygon (`config.yaml` `preprocessing.boundary`) are trimmed per room segment (A, B, a; time ranges in `map_rooms`). Rows outside any room time range have `room` NaN (609 of 72333 rows in this session) and no position.
- Gaps are classified (`tracking_stats_summary.csv`): short gaps are linearly interpolated (`frames_interp_short`, `percent_interp_short` 10.2%) and are `valid=True`. Long gaps are not trusted: `interp_long_time` (gap longer than 5 s, `long_time_threshold_s`) or `interp_long_distance` (jump longer than 15 cm, `long_dist_threshold_cm`). Union of these for PC_HeadPos is 0.8365%, which equals the fraction of `valid=False` rows in `postions_dataset.csv` (1 - 0.99169 = 0.83%). So `valid=False` marks frames inside long (over 5 s or over 15 cm) gaps. Additional per-gap speed checks (`is_gap_too_fast`, z threshold 3.5, local window 2 s, `lowP_thresh` 0.3) are reported in `tracking_stats_gap_runs.csv`.
- On `valid=False` rows `X,Y,V,HD` are all NaN (checked: 100%); on valid rows none are NaN. The 5 s / 15 cm thresholds were read from the stats files; the exact rule coupling them to the flag is inferred, not read from code.
- Duplicate timestamps are checked (warning logged, 0.0%). `V` is speed in cm/s; `HD` is head direction in degrees.
- hippo-r5 convention: `valid==False` masks targets only; spike counts on those bins stay.

## 4. Unit labels (GOOD / MUA / NON-SOMA)

- Source: `Clusters.mat` (struct `Clusters`, 526 clusters in this session) with fields `KSlabel` (Kilosort: good/mua/empty), `Phylabel` (manual Phy curation: good/noise/empty), `BClabel` (Bombcell: GOOD, MUA, NOISE, NON-SOMA, or null), `amp, fr, spike, ContamPct, depth`, tuning metrics, `Region`, `Animal, Date`, etc.
- `BClabel` is Bombcell's quality class (waveform / refractory / amplitude / non-somatic criteria), assigned upstream in the MATLAB sorting pipeline; no code that assigns it is available here. Cross-tab in this session: BClabel GOOD are all KS good; MUA are 81 KS good + 113 KS mua; NON-SOMA 3 + 4; NOISE 5 + 45; null = 157 clusters with no KS label.
- `preprocess` copies cells to `clusters_dataset.csv`, dropping NOISE and null: 301 units here (117 GOOD, 177 MUA, 7 NON-SOMA), so the CSV only contains GOOD, MUA, NON-SOMA. (`Clusters.mat` has 118/194/7 for those, so a few more units, e.g. rate/spike-count criteria, are dropped.) `n_total_cells` in `config.yaml` is 301. Some sessions (e.g. `7394_18072024_2roomsB`) have no `BClabel` column at all.
- Lab convention in other repos: use all units except `BClabel == NON-SOMA` (hippo-r5 PLAN.md, hippo-traj `run_*` scripts). `Region` (MEC / NC etc.) is also in the CSV.
- Per-cell tuning metrics in `clusters_dataset.csv` (SI, AlloRV, EgoRV, HDRV, VR2, BorderScore, Gridness, ...), flags `SI_Cell`, `Allo_Cell`, `Ego_Cell`, `HD_Cell`, `Velocity_Cell`, `Border_Cell`; `border_cell_metrics.csv`; `dataset_polar.csv`; `room_main_axes.yaml`.

## 5. What is not available
Preprocessing and tracking code; Kilosort/Bombcell/Phy scripts; LSS code (not in these folders). Request from Daniel the `NeuroPixel_v2` `utils` package (`preprocess.py`, `helpers.py`, `visualization.py`) if exact reproduction is needed.
