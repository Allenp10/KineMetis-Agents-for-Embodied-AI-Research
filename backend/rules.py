"""The rules of a campaign: what counts as a win, which try is repeated, and what may be claimed.

They were written into docs/WORLD_MODELS_PLAN.md before any campaign ran. Nothing here reads a
file or starts a job. `campaign.py` applies these functions, and `scripts/false_wins.py` measures
how often they would confirm a useless idea. Each takes what one study measured:

    outcome      "Improved", "Declined" or "Tied", by the rule for a single study
    differences  the lead of the new version in each training run, in millimetres
    interval     the 95% range of its average lead, from resampling whole recordings
"""

import math
import statistics

T_TWO_SIDED = 4.303  # 95%, for three training runs


def looks_better(v):
    return v["outcome"] == "Improved"


def best(results):
    """The try that is repeated, or None. Takes a dictionary of tries in the order they ran."""
    low = {k: v["interval"][0] for k, v in results.items() if looks_better(v)}
    return max(low, key=low.get, default=None)


def training_range(first, second):
    """95% range over the training runs of the lead, averaged over two sets of recordings."""
    pairs = zip(first["differences"], second["differences"], strict=True)
    each = [(a + b) / 2 for a, b in pairs]
    middle = statistics.fmean(each)
    reach = T_TWO_SIDED * statistics.stdev(each) / math.sqrt(len(each))
    return [round(middle - reach, 3), round(middle + reach, 3)]


def conclude(results, repeat, test):
    """What the campaign may say. The checks are in the order in which they are made.

    results are the tries that finished. repeat and test are None if they gave no result.
    """
    if not results:
        return "no result"
    if best(results) is None:
        return "nothing found"
    if not repeat:
        return "repeat unfinished"
    if not looks_better(repeat):
        return "repeat failed"
    if not test:
        return "test unfinished"
    if not looks_better(test):
        return "test failed"
    if training_range(repeat, test)[0] <= 0:
        return "training luck"
    return "confirmed"
