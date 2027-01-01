# Missing Value Imputation for Sensor Data Streams on Resource-constrained Devices

Code and datasets for the paper. It contains the two proposed imputers, **wTFP** and **wTFPd**, the
baselines, and everything needed to stream the datasets through Kafka and impute them on a Raspberry Pi 5.

## Repository structure

| Path | Content |
|---|---|
| `imputeStream_wTFP.py` | wTFP (Algorithm 2), and the KNN and radius graph variants of Section 5.3.1 |
| `imputeStream_wTFPd.py` | wTFPd, with dynamic retrospect length (Algorithm 3) |
| `baselines/` | MEAN, KNN, MICE, MF, BRITS, SAITS, CD, MPIN |
| `kafka/generate_stream.py` | Kafka producer that removes values from a dataset and streams it |
| `case_study/evaluate_localization.py` | Indoor localization on imputed Wi-Fi fingerprints (Section 5.4) |
| `utils/tfp.py` | Temporal neighbor graph, dynamic tau, and feature propagation |
| `utils/stream.py`, `utils/data.py` | Shared imputation loop and metrics; datasets and value removal |
| `Datasets/` | Motion, Water (`bafu_normal.txt`), and Gas (`drift6_normal.txt`) |

## Setup

The efficiency results in the paper were measured on a
[Raspberry Pi 5](https://www.raspberrypi.com/documentation/computers/getting-started.html) (8 GB).
Accuracy can be reproduced on any machine.

![Raspberry Pi 5](img.png)

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists the versions this code was last tested with (Python 3.12). The paper used
Python 3.8 and PyTorch 1.8. `fancyimpute` is only needed for MF, and `pypots` only for BRITS and SAITS.

## Quick start without Kafka

With `--local`, an imputer builds the stream itself instead of reading it from Kafka. The values are
the same, so the accuracy is too. Run all commands from the repository root.

```
python3 imputeStream_wTFP.py  --local --dataset motion --miss_ratio 0.5
python3 imputeStream_wTFPd.py --local --dataset motion --miss_ratio 0.5
```

## Running with Kafka

1. Start a broker, either on [Confluent Cloud](https://confluent.cloud) or locally with
   `docker compose -f kafka/docker-compose.yml up -d`. The local broker only accepts clients on the
   same machine, unless you change `KAFKA_ADVERTISED_LISTENERS` to an address the Pi can reach.
2. On both the producer and the consumer machine, run `cp client.properties.example client.properties`
   and fill in the connection details. Git ignores this file; never commit it.
3. Create a topic with **one partition** for each stream. A topic must hold exactly one stream.
4. On a PC, produce the stream:
   ```
   python3 kafka/generate_stream.py --topic motion-50 --dataset motion --miss_ratio 0.5
   ```
5. On the Raspberry Pi, impute it. Several imputers can read the same topic, one after the other:
   ```
   python3 imputeStream_wTFPd.py --topic motion-50
   python3 baselines/imputeStream_MPIN.py --topic motion-50
   ```

An imputer stops once the topic has been silent for 3 seconds, so keep the producer's `--interval`
(default 0.5 seconds) below that.

## Parameters

| Argument | Paper | Default | Meaning |
|---|---|---|---|
| `--dataset` | | `motion` | `motion`, `water`, `gas`, or `wifi` |
| `--miss_ratio` | missing ratio | 0.5 | fraction of observed values to remove |
| `--block_len` | missing block length | 0 | length of the missing block in each dimension; 0 for none |
| `--sequence_len` | | 600 | number of instances to stream |
| `--p` | *p* | 10 | new instances per window |
| `--T` | T | 40, or 150 for MICE, MF, BRITS, SAITS, and CD | history window length; a window holds T + *p* instances |
| `--tau` (wTFP) | τ | 5 | retrospect length |
| `--k` (wTFPd) | *k* | 5 | τ at window sparsity 1 |
| `--epochs` (wTFP, wTFPd) | L | 100 | number of propagation iterations |

The first four describe the stream: give them to the producer, or to the imputer together with
`--local`. `--help` lists the remaining method-specific arguments.

## Reproducing the experiments

The commands use `--local`. To run them through Kafka, move the stream arguments to the producer.

**Table 4 (overall comparison)**

```
for d in motion water gas; do
  for f in imputeStream_*.py baselines/imputeStream_*.py; do
    python3 $f --local --dataset $d
  done
done
```

Add `--memory` to measure memory. This is a separate run because tracing allocations slows down the
imputation, by up to 10 times for CD.

Expected MAE / RMSE / MRE:

| Method | Motion | Water | Gas |
|---|---|---|---|
| MEAN | 0.60 / 0.67 / 0.57 | 0.30 / 0.36 / 0.53 | 0.49 / 0.58 / 0.60 |
| KNN | 0.74 / 0.82 / 0.70 | 0.42 / 0.54 / 0.76 | 0.58 / 0.72 / 0.74 |
| MF | 0.28 / 0.41 / 0.26 | 0.22 / 0.29 / 0.40 | 0.28 / 0.38 / 0.33 |
| MICE | 0.21 / 0.35 / 0.20 | 0.09 / 0.15 / 0.16 | 0.21 / 0.32 / 0.25 |
| BRITS | 0.37 / 0.52 / 0.33 | 0.28 / 0.38 / 0.52 | 0.40 / 0.53 / 0.48 |
| SAITS | 0.20 / 0.31 / 0.19 | 0.10 / 0.14 / 0.19 | 0.17 / 0.24 / 0.21 |
| CD | 0.33 / 0.49 / 0.30 | 0.23 / 0.34 / 0.42 | 0.29 / 0.43 / 0.34 |
| MPIN | 0.21 / 0.33 / 0.21 | 0.08 / 0.13 / 0.15 | 0.12 / 0.18 / 0.15 |
| wTFP | 0.17 / 0.25 / 0.16 | 0.05 / 0.07 / 0.09 | 0.14 / 0.21 / 0.17 |
| wTFPd | 0.14 / 0.21 / 0.13 | 0.04 / 0.07 / 0.06 | 0.11 / 0.19 / 0.14 |

Small differences from Table 4 are expected.

**Other experiments**, shown for wTFP or wTFPd; the other imputers take the same stream arguments.

| Experiment | Command | Values |
|---|---|---|
| Fig. 5, missing ratio | `python3 imputeStream_wTFPd.py --local --miss_ratio 0.9` | 0.1, 0.3, 0.5, 0.7, 0.9; for CD at 0.9, add `--truncation 1` |
| Fig. 6, missing blocks | `python3 imputeStream_wTFPd.py --local --sequence_len 10000 --block_len 100` | 100, 200, 300, 400, 500 |
| Fig. 7, new instances | `python3 imputeStream_wTFPd.py --local --p 20` | 5, 10, 15, 20, 25 |
| Fig. 8, graph types | `python3 imputeStream_wTFP.py --local --graph knn --k 10`<br>`python3 imputeStream_wTFP.py --local --graph radius --r 3` | tune `--k` and `--r` per dataset |
| Fig. 9, window length | `python3 imputeStream_wTFP.py --local --miss_ratio 0.95 --T 40` | 0 to 300 |
| Fig. 10a, effect of τ | `python3 imputeStream_wTFP.py --local --miss_ratio 0.95 --tau 5` | 1 to 10 |
| Fig. 10b, dynamic τ | `python3 imputeStream_wTFPd.py --local --dataset gas --miss_ratio 0.5` | 0.1 to 0.9; compare with wTFP and `--tau` 1, 5, 10 |

**Case study (Section 5.4)**

The Wi-Fi dataset is not part of this repository. Place it at `Datasets/fp_sample_KDM.csv`: an index
column, one column per access point, then `floor`, `x`, `y`, and `ts`. Its values are missing
naturally, so none are removed and the reported errors are 0.

```
W="--local --dataset wifi --miss_ratio 0 --sequence_len 1000"
python3 imputeStream_wTFP.py $W
python3 imputeStream_wTFPd.py $W
python3 baselines/imputeStream_MPIN.py $W
python3 baselines/imputeStream_SAITS.py $W
python3 baselines/imputeStream_MICE.py $W --col_batch 40
python3 case_study/evaluate_localization.py impute_detail/impu_wifi_*.csv
```

(In zsh, write `${=W}` instead of `$W`.)

## Output

| Folder | Content |
|---|---|
| `exp_results/` | averages over all windows: `mae`, `rmse`, `mre`, `time` (ms per window), `total_energy` (kWh over the stream; the paper reports Wh), and with `--memory` instead `memo` (MB) |
| `exp_results_detail/` | errors and time of every window |
| `impute_detail/` | the imputed instances |

`memo` is the peak of Python and NumPy allocations plus the size of the neural network, if any.
It does not include the memory of PyTorch tensors.
