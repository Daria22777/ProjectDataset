import numpy as np


def bootstrap(values, repeats=1000, statistic=np.mean, seed=42):
    rng = np.random.default_rng(seed)
    results = []

    for _ in range(repeats):
      sample = [rng.choice(values) for _ in range(len(values))]
      sort_values = np.sort(sample)
      procent_index = int(len(sample) * 0.025)
      stat_array = sort_values[procent_index: len(sample) - procent_index]
      stat = round(sum(stat_array) / len(stat_array),2)
      results.append(stat)

    return np.array(results)