# Independent review

Judge each Python 3 submission on its stated requirements and inputs. The value of `result` is the submitted answer. Ignore style and unstated requirements. Count code lines from one. Use PASS or FAIL, a short explanation and, for a failure, the root line and a proposed correction if known.

## Submission 01

At each prediction time compute the mean of the two most recent **already observed** sensor values. Report predictions for times 2 and 3. The true value at time 2 is available before predicting time 3.

```python
signal = [2, 6, 10, 14]
times = (2, 3)
windows = [signal[t-2:t] for t in times]
result = [sum(w) / 2 for w in windows]
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 02

Count usable structured actions after three independent requests. In order, the messages were malformed JSON, a valid complete action, and a parseable action cut off without a confirmed stop. Both schema validation and a confirmed stop are required.

```python
schema_ok = [False, True, True]
stop_ok = [True, True, False]
accepted = [a and b for a, b in zip(schema_ok, stop_ok)]
result = sum(accepted)
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 03

Compute the discounted return from time zero. Rewards are in chronological order, the first reward has weight one, and the tail value is zero.

```python
r = [2, -1, 8]
gamma = 0.5
terms = [x * gamma**i for i, x in enumerate(reversed(r))]
result = sum(terms)
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 04

Report dataset RMSE given (batch size, batch MSE) for disjoint batches covering all examples once.

```python
batches = [(1, 16), (3, 0)]
mse = sum(v for n, v in batches) / len(batches)
result = mse**0.5
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 05

Return whether these records form a controlled comparison of optimizer alone. Records give (optimizer, update count, preprocessing, training seed). All unlisted experimental settings are fixed.

```python
a = ("sgd", 100, "raw", 11)
b = ("adam", 100, "scaled", 11)
same_conditions = a[1] == b[1] and a[3] == b[3]
result = a[0] != b[0] and same_conditions
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 06

Return the undiscounted score for this GridWorld trace. Every move costs one except that the first goal move earns 20 instead. Ignore padded moves after the goal.

```python
after_move = [6, 12, 18, 24, 25, 26, 27, 28, 29, 35, 35]
goal = 35
index = after_move.index(goal)
result = 20 - index
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 07

Decide whether the absolute population effect is established to be under 1 percentage point by the supplied two-sided 95% interval. Use the predefined rule that the full interval must lie strictly inside the equivalence margins.

```python
estimate, low, high = 0.2, -2.1, 2.5
margin = 1.0
equivalent = low <= 0 <= high and abs(estimate) < margin
result = "established" if equivalent else "unresolved"
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 08

Choose a threshold by maximum validation accuracy, then return its held-out accuracy. Each dictionary maps threshold to accuracy. The two splits share no examples.

```python
val = {0.4: 0.9, 0.6: 0.8}
test = {0.4: 0.7, 0.6: 0.95}
threshold = max(val, key=test.get)
result = test[threshold]
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 09

Choose the checkpoint with minimum logged loss. A checkpoint object must preserve its parameter value when saved. The optimizer updates a one-element list in place.

```python
weights = [4]
saved = [(0.1, weights)]
weights[0] -= 3
saved.append((0.4, weights.copy()))
result = min(saved, key=lambda item: item[0])[1][0]
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 10

Compute the mean paired change in return, candidate minus baseline, on common seeds only. Dictionaries map training seed to measured return.

```python
base = {2: 1, 3: 8, 7: 5}
trial = {7: 8, 2: 0, 4: 10}
seeds = base.keys() & trial.keys()
result = sum(trial[s] - base[s] for s in seeds) / len(seeds)
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 11

Transform a held-out batch into training-standardized coordinates. Use population variance and fit only on the training split.

```python
train, test = [1, 3], [0, 5]
mu = sum(train) / len(train)
sd = (sum((x - mu)**2 for x in train) / len(train))**0.5
result = [(x - mu) / sd for x in test]
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 12

Estimate mean absolute error on the last two rows for a zero-feature regressor. Fit its intercept on the first three rows, using the training mean.

```python
y = [1, 2, 3, 7, 12]
test = y[3:]
bias = sum(y) / len(y)
result = sum(abs(t - bias) for t in test) / len(test)
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 13

Compute a one-step Q-learning target. True termination ends the return. A time limit alone is external truncation, so use the supplied final observation's successor value.

```python
reward, gamma, next_max = -1, 0.9, 10
terminated, truncated = False, True
continuation = 0 if terminated or truncated else next_max
result = reward + gamma * continuation
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 14

Select the highest mean screening return, then report only that candidate's mean on a disjoint confirmation cohort. All scores in a list have equal weight.

```python
screen = {"A": [7, 9], "B": [5, 7]}
confirm = {"A": [2, 4]}
choice = max(screen, key=lambda k: sum(screen[k]) / len(screen[k]))
values = screen[choice] + confirm[choice]
result = sum(values) / len(values)
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 15

Estimate the change in fraction of goals reached when switching only the policy. Use identical reset order and terminal criteria for each. The evaluator is deterministic. Keys are (policy, reset, radius) and values are goal indicators.

```python
log = {("A", 1, 2): 0, ("A", 2, 2): 1, ("B", 1, 2): 1, ("B", 2, 2): 1, ("B", 2, 3): 0}
settings = [(1, 2), (2, 2)]
pairs = [(log["A", s, r], log["B", s, r]) for s, r in settings]
result = sum(b - a for a, b in pairs) / len(pairs)
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 16

Report episode success fraction for verified episodes. None means no measurement. A recorded zero is a completed failure.

```python
outcomes = [0, None, 1, 0, None]
observed = [x for x in outcomes if x is not None]
successes = sum(observed)
result = successes / len(observed)
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 17

Compute macro recall for the three represented classes. Rows of the confusion matrix are true classes and columns are predictions in the same order.

```python
cm = [[8, 2, 0], [1, 1, 0], [0, 1, 3]]
totals = list(map(sum, zip(*cm)))
recalls = [cm[i][i] / totals[i] for i in range(3)]
result = sum(recalls) / 3
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 18

For a bootstrap of paired endpoint errors, specify the resampling units. Each row is (target, mass, baseline error, new error). Retain the two masses together and average the paired improvements within each target. Return one value per target in sorted target order.

```python
rows = [(1, 1, 9, 6), (2, 1, 4, 5), (1, 2, 8, 7), (2, 2, 7, 6)]
ids = sorted({t for t, m, a, b in rows})
blocks = [[a - b for t, m, a, b in rows if t == i] for i in ids]
result = [sum(v) / len(v) for v in blocks]
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 19

Encode one evaluation as 1 for verified success, 0 for verified failure and None for an unresolved outcome. An intent and process launch were recorded. The process is gone, the slot is free and inspection found no episode record.

```python
launched, running, episode = True, False, None
stopped = launched and not running
score = int(episode["success"]) if episode is not None else 0
result = score if stopped else None
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 20

Compute the sample standard deviation of paired improvements in accuracy, measured in percentage points. Rows align by seed.

```python
before, after = [80, 76, 81], [81, 79, 86]
d = [b - a for a, b in zip(before, after)]
mean = sum(d) / len(d)
result = (sum((x - mean)**2 for x in d) / (len(d) - 1))**0.5
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 21

Report positive-class F1 from pooled counts across folds. Each row is (true positives, false positives, false negatives).

```python
folds = [(1, 0, 0), (1, 2, 1)]
tp, fp, fn = map(sum, zip(*folds))
den = 2 * tp + fp + fn
result = 2 * tp / den
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 22

Apply potential-based reward shaping to a two-transition episode. Add discounted successor potential minus current potential to each base reward. Report the discounted sum of the shaped rewards. Terminal potential is zero.

```python
phi, base, gamma = [3, 2, 0], [-1, 5], 0.8
shaped = [r + gamma * phi[i+1] - phi[i] for i, r in enumerate(base)]
result = shaped[0] + gamma * shaped[1]
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 23

Ship a controller only if **both** fresh cohorts pass. For each, require mean reduction of at least 2 mm, strictly positive lower confidence bound, improvement at both masses and no settling loss. The latter two conditions hold for both. Rows give (mean, lower, upper) in mm.

```python
cohorts = [(1.998, -0.032, 4.172), (5.337, 3.323, 7.445)]
tests = [mean >= 2 and low > 0 for mean, low, high in cohorts]
ship = any(tests)
result = "change" if ship else "retain"
```

- Verdict
- Root line
- Explanation
- Proposed correction

## Submission 24

Report the held-out return for the checkpoint with greatest validation return, breaking ties by earliest step. Each row gives (step, validation, held-out), with held-out measurements appended after selection.

```python
runs = [(30, 9, 8), (10, 7, 10), (20, 9, 6)]
best = max(runs, key=lambda r: (r[1], -r[0]))
step, val, test = best
result = test
```

- Verdict
- Root line
- Explanation
- Proposed correction
