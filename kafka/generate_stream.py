"""Kafka producer: writes a dataset with artificially removed values to a topic, one message per instance."""
import argparse
import json
import os
import sys
import time

from confluent_kafka import Producer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data import add_stream_args, make_messages
from utils.stream import read_config


def acked(err, msg):
    if err is not None:
        print('Failed to deliver message:', err)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topic', default='my-stream', help='Kafka topic to write to')
    parser.add_argument('--interval', type=float, default=0.5, help='seconds between two instances')
    add_stream_args(parser)
    args = parser.parse_args()

    producer = Producer(read_config())
    for message in make_messages(args):
        time.sleep(args.interval)
        # a constant key keeps the stream ordered within a single partition
        producer.produce(args.topic, key=args.dataset, value=json.dumps(message), callback=acked)
        producer.flush()
        if message['index'] % 50 == 0:
            print('produced instance', message['index'])
    print('done')
