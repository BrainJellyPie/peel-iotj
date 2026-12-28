# PEEL: recovering the processing history of sensor data

Code for the article "Recovering the Processing History of IoT Sensor Data From the Last Operation to the First" by Minhyeok Lee (School of Electrical and Electronics Engineering, Chung-Ang University).

PEEL receives a window of a sensor series and names the operations that the values have passed through, their order, and their parameters. It covers eight operations: moving average, exponential average, median filter, rounding, linear interpolation, sample and hold, clipping, and gap filling. In each step, a classifier names the last operation from arithmetic relations between the values, its effect is removed or accounted for, and the remaining series is read again.

## Contents

| Path | Content |
|---|---|
| `exif/` | The method and the shared parts. `traces.py`: trace measurements and removal of operations. `peel.py`: PEEL. `ops.py`: operations and simulated chains. `baselines.py`, `catch22.py`: compared methods. `data.py`, `public.py`: data loaders. `metrics.py`: scores. `config.py`: folders and sizes |
| `experiments/` | One script per experiment, and `make_tables.py` |
| `figures/` | `make_figure_data.py` and `draw_figures.py` |
| `scripts/get_external.sh` | Downloads the code of the compared methods |
| `data/` | Place of the input files (Section 2). `SHA256SUMS` holds their checksums |
| `run_all.sh` | Runs everything in order |
| `.env.example` | Optional settings |
| `THIRD_PARTY.md` | Origin and licenses of external code and weights |

The name of the package `exif` alludes to the metadata in which a camera records how a photograph was made. The repository does not contain data, results, or trained versions.

## 1. Environment

The experiments were run on Linux (x86-64) with Python 3.13 and CPUs only. The worker processes need a system with `fork`.

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash scripts/get_external.sh      # needs curl and a C compiler
```

`get_external.sh` downloads the code of seven compared methods in fixed versions. The weights of the pretrained encoder Mantis-8M (`paris-noah/Mantis-8M`) are downloaded from Hugging Face when `experiments/embed_mantis.py` runs for the first time. All other methods are trained from scratch. The figures of the article use the typeface Inter (https://rsms.me/inter/), which is optional. Without it, `draw_figures.py` takes another sans serif typeface.

All folders lie inside the repository by default. To use other places or more threads, copy `.env.example` to `.env` and edit it. `run_all.sh` and `get_external.sh` read this file. When single scripts are started by hand, export the same variables.

| Variable | Default | Meaning |
|---|---|---|
| `EXIF_DATA` | `data/` | raw data |
| `EXIF_EXT` | `external/` | code of the compared methods |
| `EXIF_WORK` | `work/` | signal pools, windows, trained versions, window-level predictions, logs |
| `EXIF_RESULTS` | `results/` | results, tables, and figures |
| `EXIF_THREADS`, `EXIF_PROCS` | 2, 2 | threads and worker processes |

## 2. Input data

All data sets are public and have to be downloaded from the sources below. Place the files under `data/` (or under `EXIF_DATA`) with the names in the first column. `x/` holds the contents of the unpacked archives. The files are read in the format in which they are distributed, except for the two traffic files that are converted below. The windows, the processing chains, and all splits are generated from these files by the scripts.

Signal domains (training and main comparison):

| Path | Data set | Source |
|---|---|---|
| `x/cwru/cwru/*.mat` | CWRU bearing data, the 161 recordings listed in `data/SHA256SUMS` under their original numbers (`97.mat`, `105.mat`, ...) | https://engineering.case.edu/bearingdatacenter |
| `x/beijing/PRSA_Data_20130301-20170228/*.csv` | Beijing Multi-Site Air Quality | https://doi.org/10.24432/C5RK5G |
| `x/mhealth/MHEALTHDATASET/*.log` | MHEALTH | https://doi.org/10.24432/C5TW22 |
| `x/elec/LD2011_2014.txt` | ElectricityLoadDiagrams20112014 | https://doi.org/10.24432/C58C86 |
| `x/hydraulic/PS1.txt`, `PS2.txt`, `PS3.txt`, `PS5.txt`, `PS6.txt`, `EPS1.txt`, `profile.txt` | Condition Monitoring of Hydraulic Systems | https://doi.org/10.24432/C5CW21 |
| `freiburg.csv` | Street-level weather station network in Freiburg, file `..._gap_filled_data_ta_rh_Plein_et_al.csv` | https://doi.org/10.5281/zenodo.12732565 |
| `x/gas/ethylene_CO.txt`, `x/gas/ethylene_methane.txt` | Gas Sensor Array Under Dynamic Gas Mixtures | https://doi.org/10.24432/C5WP4C |
| `pemsbay.csv` | PEMS-BAY traffic speeds, 52,116 rows and 325 sensors, time stamps in the first column | https://github.com/liyaguang/DCRNN (`pems-bay.h5`) |

Public collections (not used for training):

| Path | Data set | Source |
|---|---|---|
| `x/appliances/energydata_complete.csv` | Appliances Energy Prediction | https://doi.org/10.24432/C5VC8G |
| `weather.csv`, `ltsf_traffic.csv`, `exchange.csv` | Weather, Traffic, and Exchange in the version of the Autoformer benchmarks (`weather.csv`, `traffic.csv`, `exchange_rate.csv`) | https://github.com/thuml/Autoformer |
| `ETTm1.csv`, `ETTm2.csv` | Electricity Transformer Temperature | https://github.com/zhouhaoyi/ETDataset |
| `metrla.csv` | METR-LA traffic speeds, 34,272 rows and 207 sensors, time stamps in the first column | https://github.com/liyaguang/DCRNN (`metr-la.h5`) |
| `x/tetouan/Tetuan City power consumption.csv` | Power Consumption of Tetouan City | https://doi.org/10.24432/C5B034 |
| `x/sml/NEW-DATA-1.T15.txt`, `x/sml/NEW-DATA-2.T15.txt` | SML2010 | https://doi.org/10.24432/C5RS3S |
| `x/occupancy/datatest2.txt` | Occupancy Detection | https://doi.org/10.24432/C5X01N |
| `x/airq/AirQualityUCI.csv` | Air Quality | https://doi.org/10.24432/C59K5F |
| `x/seoul/SeoulBikeData.csv` | Seoul Bike Sharing Demand | https://doi.org/10.24432/C5F62R |
| `x/metro/Metro_Interstate_Traffic_Volume.csv.gz` | Metro Interstate Traffic Volume | https://doi.org/10.24432/C5X60B |
| `x/bjpm25/PRSA_data_2010.1.1-2014.12.31.csv` | Beijing PM2.5 | https://doi.org/10.24432/C5JS49 |
| `x/house/household_power_consumption.txt` | Individual Household Electric Power Consumption | https://doi.org/10.24432/C58K54 |
| `x/steel/Steel_industry_data.csv` | Steel Industry Energy Consumption | https://archive.ics.uci.edu/dataset/851 |
| `x/bike/hour.csv` | Bike Sharing | https://doi.org/10.24432/C5W894 |
| `x/pamap2/PAMAP2_Dataset/Protocol/subject101.dat` | PAMAP2 Physical Activity Monitoring | https://doi.org/10.24432/C5NW2H |

Most UCI archives contain the file directly. The archives of Beijing Multi-Site Air Quality and of PAMAP2 contain a second archive that has to be unpacked as well. The traffic speeds of DCRNN are HDF5 files, which can be converted with

```python
import pandas as pd
for a, b in (("pems-bay.h5", "pemsbay.csv"), ("metr-la.h5", "metrla.csv")):
    pd.read_hdf(a).to_csv(b)
```

The conversion needs the additional package `tables`. The files can be compared with those used in the article by

```bash
cd data && sha256sum -c SHA256SUMS && cd ..
```

The text form of the converted traffic speeds can differ from the files behind the checksums, but not the values.

## 3. Run

```bash
EXIF_QUICK=1 bash run_all.sh      # optional: small sizes, checks that everything runs, writes to quick/
bash run_all.sh                   # the complete run, many hours on two CPU cores
```

The numbers of the quick run are not those of the article. `run_all.sh` skips finished steps, so that an interrupted run can be continued. Each step writes its output to `work/logs/<step>.log`. The scripts can also be started one by one in the same order, for example

```bash
python experiments/run_main.py peel 0,1,2 0,1,2,3      # seeds, folds
python experiments/collect_main.py
```

`run_main.py peel` writes the trained versions `work/peeler_f*.pkl`, and `collect_main.py` the predictions of the single-pass classifier, both of which later scripts read.

`run_all.sh` contains the seeds, folds, and epochs of the article. They are as follows.

| Experiment | Training, evaluation, and averaging |
|---|---|
| Windows | 512 samples, 2500 training and 2500 evaluation windows for each of the eight domains, drawn with fixed seeds (`windows()` in `experiments/common.py`) |
| Main comparison | Four folds, numbered 0 to 3 in the code and 1 to 4 in the article. Fold 0: vibration, air quality. Fold 1: motion, electric load. Fold 2: hydraulics, microclimate. Fold 3: gas sensing, traffic. The two domains of a fold are excluded from training, and the methods are trained with the training windows of the other six (`FOLDS` in `exif/data.py`) |
| Decision thresholds | Set for the single-pass classifier and the general classifiers with 12% of the training signals, which are held out by signal (`split_val`). PEEL and the sequence network do not use them |
| Repeated training | Seeds 0, 1, and 2 for PEEL, the single-pass classifier, Catch22, MiniRocket, MultiRocket, and Mantis-8M, whose values are means of three trainings. Seed 0 for the other methods |
| Epochs | 12 for the networks and 8 for the sequence network. 20 in the runs with longer training. 6 for the sequence network with four times as many training windows |
| Averages and intervals | Means over the windows of a domain, then over the eight domains with equal weight. The 95% intervals come from 2000 bootstrap samples of the source signals |
| Operating range | Separate trainings with the same folds, chains of up to five operations, and 500 windows for each domain and condition. For the conditions on the ratio, the windows with an upsampling operation among 1000 |
| Public collections | Versions trained with all eight domains, 120 windows for each of the 18 collections and each of two orders, means over the collections |
| Forecasting | Training with the first 70% of each series, evaluation at the full hours of the rest. Intervals from 2000 bootstrap samples of blocks of two days |
| Devices | 40 devices for each task, 60 windows for each device, 1600 reference signals. Test signals: the recording with the highest motor load of each bearing condition, subjects 8 to 10, and 30% of the hydraulic cycles. PEEL and the single-pass classifier are trained without the domain of the task |
| Larger training sets | Fold 0 only, one training for each entry |

## 4. Results

| Table or figure | Script | Output in `results/` |
|---|---|---|
| Tables III, S-III, S-IV, S-V, S-IX, Figs. 3, 4(a) | `run_main.py`, `embed_mantis.py`, `run_seqnet.py`, `collect_main.py` | `main.json` |
| Tables III (Full), S-IV, S-VII, S-VIII, Figs. 3(d), 4(f) | `run_parameters.py` | `parameters.json` |
| Table S-I, Fig. 2 | `run_theory.py` | `theory.json` |
| Table S-VI | `run_uncover.py` | `uncover.json` |
| Table S-X, Fig. 4(b) to (e) | `run_range.py` | `range_f*.json` |
| Tables S-XI, S-XII, Fig. 5 | `run_collections.py` | `collections.json` |
| Table S-XIII, Fig. 6(a), (b) | `run_published.py outdoor` | `outdoor.json` |
| Table S-XIV, Fig. 6(c), (d) | `run_forecast.py errors` | `forecast.json` |
| Table S-XV, Fig. 6(e) | `run_devices.py devices`, `align` | `devices.json`, `align.json` |
| Table S-XVI | `run_training_size.py` | `training_size.json` |
| Section S-II | `run_tolerance_variant.py`, `run_error_search.py` | `tolerance_variant.json`, `error_search_*.json` |
| Section S-III | `run_cost.py`, `run_longer_training.py`, `run_seqnet.py 0 20` | `cost.json`, `longer_training.json` |
| Section S-IV | `run_joint_decoding.py` | `joint_decoding.json` |
| Section S-V | `run_native_resolution.py`, `run_published.py columns` | `native_resolution.json`, `published_columns.json` |
| Section S-VI | `run_forecast.py known` | `known_ratio.json` |
| Section S-VII | `run_devices.py further` | `further.json` |
| Section S-VIII | `run_unlisted.py`, `run_resampling.py` | `unlisted.json`, `resampling.json` |
| not reported in the article | `run_published.py further_operation` | `further_operation.json` |

`make_tables.py` writes the tables as CSV files to `results/tables/`, and `draw_figures.py` writes the figures as PDF files to `results/figures/`. All random seeds are fixed. Other versions of the packages, other processors, or another number of threads can change the last digits. The runs for the article did not seed the generator that MiniRocket and MultiRocket use inside compiled code, so that a repetition changes the values of these two methods and the accuracies of the device experiment, whose classifier is MiniRocket, by up to about three percentage points.

## Names in the code

| Code | Article |
|---|---|
| `MA`, `EMA`, `MED`, `QUANT`, `LIN`, `HOLD`, `CLIP`, `GAP` | moving average, exponential average, median, rounding, linear interpolation, sample and hold, clipping, gap filling |
| `One-step`, `one`, `single_pass` | single-pass classifier |
| `lattice` | grid with a common step |
| `noble` | hold and average that equal an interpolation, Proposition 2(c) |
| `store`, `d` | storage step δ |
| `e` | tolerance ε |
| `bad` | excluded samples |
| `chain` in the result files | recovery rate |
| `no undoing`, `no masking`, ... | parts left out in Fig. 4(a) |

## Third-party code and data

`THIRD_PARTY.md` lists the origin and the license of all external code and weights. The data sets keep the licenses of their providers.
