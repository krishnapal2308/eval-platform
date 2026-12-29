import math
import random
from collections.abc import Callable, Sequence


def bootstrap_interval[T](
    items: Sequence[T],
    statistic: Callable[[list[T]], float],
    resamples: int = 1000,
) -> tuple[float, float]:
    """A 95% interval, from recomputing the statistic on resampled items.

    Each resample draws as many items as there are, with replacement. The items must be
    independent of each other, or the interval comes out too narrow.
    """
    rng = random.Random(0)
    values = []
    for _ in range(resamples):
        value = statistic(rng.choices(items, k=len(items)))
        if not math.isnan(value):
            values.append(value)
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]
