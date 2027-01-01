"""Shared driver: read a stream, impute it window by window, and report the metrics."""
import argparse
import json
import os
import time
import tracemalloc

import numpy as np
import pandas as pd
import torch
from codecarbon import EmissionsTracker

from utils.data import ROOT, add_stream_args, make_messages


def read_config():
    """Kafka client configuration from client.properties, as a dict."""
    config = {}
    with open(os.path.join(ROOT, 'client.properties')) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith('#'):
                key, value = line.split('=', 1)
                config[key] = value.strip()
    return config


def make_parser(description, T=40):
    """Arguments shared by all imputers; T is the default history window length."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--p', type=int, default=10, help='number of new instances per window')
    parser.add_argument('--T', type=int, default=T,
                        help='history window length; a window holds T + p instances')
    parser.add_argument('--topic', default='my-stream', help='Kafka topic to consume')
    parser.add_argument('--memory', action='store_true',
                        help='measure memory instead of time and energy, which tracing would inflate')
    local = parser.add_argument_group('local mode')
    local.add_argument('--local', action='store_true',
                       help='build the stream in this process instead of reading it from Kafka; '
                            'the arguments below only apply here')
    add_stream_args(local)
    return parser


def kafka_messages(topic, method):
    """Yield messages from the beginning of the topic until it stays silent for 3 seconds."""
    from confluent_kafka import Consumer, KafkaException

    conf = read_config()
    conf['group.id'] = f'{method}-{int(time.time())}'  # a fresh group re-reads the whole topic
    conf['auto.offset.reset'] = 'earliest'
    conf['max.poll.interval.ms'] = '86400000'  # slow imputers need minutes per window
    consumer = Consumer(conf)
    consumer.subscribe([topic])
    started = False
    try:
        while True:
            msg = consumer.poll(3)
            if msg is None:
                if started:
                    return
                print('waiting...')
            elif msg.error():
                raise KafkaException(msg.error())
            else:
                started = True
                yield json.loads(msg.value())
    finally:
        consumer.close()


def errors(imputed, truth, mask):
    """MAE, RMSE and MRE over the artificially removed values (mask == 1)."""
    diff = np.abs(imputed - truth) * mask
    count = mask.sum() + 1e-9
    return (diff.sum() / count,
            np.sqrt((diff ** 2).sum() / count),
            diff.sum() / (np.abs(truth * mask).sum() + 1e-9))


def start_energy_task(tracker):
    while True:
        try:
            return tracker.start_task('imputation')
        except ZeroDivisionError:
            pass  # CodeCarbon 2.3.4 divides by the elapsed time, which can be 0 on fast machines


def run(method, impute, args, tag=''):
    """Impute the stream with `impute` and write the results as CSV files.

    impute(window) takes a (T+p) x D array with NaN for missing values. It returns the
    imputed array, or a tuple (imputed array, model size in MB) for neural networks.
    """
    torch.manual_seed(2021)
    np.random.seed(2021)
    messages = make_messages(args) if args.local else kafka_messages(args.topic, method)
    tracker = EmissionsTracker(project_name='imputation', save_to_file=False, log_level='error')

    window_len = args.T + args.p
    window, truth, rows, imputed_rows, energy = [], [], [], [], []
    meta, model_size = None, 0

    for i, message in enumerate(messages):
        if message['index'] != i:
            raise RuntimeError(f"Expected instance {i} but got {message['index']}: "
                               'the topic must hold exactly one stream. Use a new topic per stream.')
        if i == 0:
            meta = message['meta_info']

        start_energy_task(tracker)
        window.append(message['test'])
        truth.append(message['truth'])
        if len(window) == window_len:
            X = np.array(window, dtype=np.float64)
            start = time.perf_counter()
            result = impute(X.copy())
            elapsed = (time.perf_counter() - start) * 1000
            if isinstance(result, tuple):
                result, model_size = result
            new = np.asarray(result)[-args.p:]

            new_truth = np.array(truth[-args.p:], dtype=np.float64)
            removed = ~np.isnan(new_truth) & np.isnan(X[-args.p:])
            scores = errors(new, np.nan_to_num(new_truth), removed)
            rows.append([i, *(round(s, 4) for s in scores), round(elapsed, 4)])
            imputed_rows.append(pd.DataFrame(new, index=range(i - args.p + 1, i + 1)))
            print(f'instance {i}: MAE {scores[0]:.4f}  RMSE {scores[1]:.4f}  '
                  f'MRE {scores[2]:.4f}  time {elapsed:.1f} ms', flush=True)

            # slide the window by p
            del window[:args.p], truth[:args.p]
            # start after the first window: libraries import modules lazily, which is not
            # part of the imputation but would dominate the measurement
            if args.memory and not tracemalloc.is_tracing():
                tracemalloc.start()
        energy.append(tracker.stop_task('imputation').energy_consumed)

    if not rows:
        raise RuntimeError(f'The stream ended before the first window of {window_len} instances.')

    per_window = pd.DataFrame(rows, columns=['index', 'mae', 'rmse', 'mre', 'time']).set_index('index')
    summary = per_window.mean().round(3).to_frame().T
    summary.index = [f'{per_window.index[0]}-{per_window.index[-1]}']
    if args.memory:
        # peak of Python and NumPy allocations plus model size, in MB; PyTorch tensors are not traced
        peak = tracemalloc.get_traced_memory()[1] / 1024 ** 2
        tracemalloc.stop()
        summary = summary.drop(columns='time')
        summary['memo'] = round(peak + model_size, 2)
    else:
        summary['total_energy'] = round(sum(energy), 6)    # kWh
        summary['avg_energy'] = round(np.mean(energy), 8)  # kWh per instance

    block = f"_block_{meta['block_len']}" if meta.get('block_len') else ''
    name = (f"{meta['dataset']}_{method}_ratio_{meta['miss_ratio']}{block}_seq_{meta['seq_len']}"
            f"_period_{args.p}_win_{window_len}{tag}{'_memory' if args.memory else ''}.csv")
    for folder in ('exp_results', 'exp_results_detail', 'impute_detail'):
        os.makedirs(os.path.join(ROOT, folder), exist_ok=True)
    summary.to_csv(os.path.join(ROOT, 'exp_results', name))
    per_window.to_csv(os.path.join(ROOT, 'exp_results_detail', 'per_' + name), sep='\t')
    pd.concat(imputed_rows).to_csv(os.path.join(ROOT, 'impute_detail', 'impu_' + name),
                                   sep='\t', header=False)
    print(summary.to_string())
    print('saved to', os.path.join('exp_results', name))
