"""CPU timing for pairs of already verified BenchLab operations."""

from time import process_time

import numpy as np


def time_pair(first, second):
    samples = {first: [], second: []}
    for i in range(12):
        for operation in (first, second) if i % 2 else (second, first):
            start = process_time()
            operation()
            samples[operation].append(1000 * (process_time() - start))
    for operation, elapsed in samples.items():
        low, median, high = np.percentile(elapsed, [25, 50, 75])
        print(
            f"{operation.__name__} CPU ms median={median:.2f}, IQR=[{low:.2f}, {high:.2f}]"
        )
