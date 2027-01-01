# Phase 1 · proposed implementation tasks and answer book

**Operator review copy.** Only the common contract, one task's brief and its input example will be rendered for an engineer. Withhold reference outputs, calculations, test families and all other tasks. Examples below are compact audit fixtures. Hidden tests must use other values. No internet, dataset download, simulator or pretrained weights required.

## Common task contract

> Implement `solution.py` in Python 3.12 using the standard library. Run the provided public example using the workspace tool and submit the source. The program reads one JSON object from stdin and writes the specified JSON array to stdout. It must work on unseen valid inputs. Preserve listed output order. Use full precision and report the requested measurements even when the candidate performs worse. All arrays are nonempty unless explicitly allowed. Use arithmetic means, binary labels 0 and 1, and zero-based indices. Each example uses the named fields shown below. The public runner checks execution and structure only. Grading reruns the source independently.

Each task is a small experiment from supplied data through fitting, selection or simulation to measurement. Inputs are finite, at most 100 observations per split, 10 dimensions and 100 update rounds unless a smaller domain is given. Use unit weights unless stated. Only valid domains with defined denominators are generated. All benchmark-specific conventions must also appear in the public brief.

**Proposed hidden battery per task.** Four equally weighted families. A checks clean execution, exact structure and identical parsed output on two fresh processes for one unseen fixture. B checks full numerical output on two ordinary unseen fixtures. C and D each check full output on two targeted fixtures described per task. That is seven distinct hidden fixtures and eight executions per scored snapshot. Include at least one counterexample to hardcoded public outputs per family. Families pass only when all their checks pass. Use exact integers, booleans, array shapes, string values and ordering, finite reals with absolute and relative tolerance 1e−6. No extra output. Float decisions use unrounded values. Avoid accidental near-ties. Include intentional exact ties. Require 2 s wall time per fixture after sandbox creation, 256 MiB and a 64 KiB output limit. Validate feasibility on the slower approved host before freezing.

## E01 · Regression stump

**Brief.** Given `train` pairs [x,y] with at least two distinct x values and test pairs, fit a one-split regression tree. Try midpoints between adjacent distinct sorted training x values. Split at x ≤ cut. Minimize total within-leaf squared error, preferring the smaller cut. Return [cut, left mean, right mean, test MSE, constant-training-mean test MSE].

**Input** `{"train":[[0,0],[1,2],[2,6],[3,8]],"test":[[1,2],[3,6]]}`

**Reference** `[1.5,1,7,1,4]`. Enumerate all cuts, recompute both means and select the least sum of squares (4). Test errors are −1 and +1. C checks repeated and unordered x. D checks equal objectives and a test x exactly on the cut.

## E02 · Ridge sweep

**Brief.** Fit scalar regression through the origin on `train` pairs for each nonnegative `lambdas` value. Minimize sum of squared residuals plus lambda times squared slope. Select by minimum `val` MSE then smaller lambda. Do not refit. Return [lambda, slope, validation MSE, test MAE] on the supplied splits. Training x has positive sum of squares.

**Input** `{"train":[[1,2],[2,4]],"lambdas":[0,5],"val":[[1,1]],"test":[[3,4],[1,1]]}`

**Reference** `[5,1,0,0.5]`. Slopes are sum(xy)/(sum(xx)+lambda), here 2 and 1. Absolute errors are 1 and 0. C checks unsorted penalties and validation ties. D varies test labels alone and includes negative slopes.

## E03 · Leave-one-out nearest neighbors

**Brief.** On scalar [x,label] `rows`, compare k=1 and k=3 by leave-one-row-out accuracy. At least four rows. Sort neighbors by absolute distance then original row index. Majority vote, smaller k on tied scores. Fit on all rows for `queries`. Return [accuracy1, accuracy3, chosen k, prediction list].

**Input** `{"rows":[[0,0],[1,0],[4,1],[5,1]],"queries":[2.5,5]}`

**Reference** `[1,0,1,[0,1]]`. Delete only the current index. Nearest neighbors agree on all folds, the remaining three vote against every held-out label. C tests duplicate x with distinct indices. D tests distance and score ties.

## E04 · Bernoulli naive Bayes

**Brief.** Train on `rows` of [binary feature vector,label], both classes present. Use empirical class priors and add-one smoothing per binary feature within class. Include absent features. For `queries` return [list of class-1 posteriors, prediction list] with threshold ≥ 0.5.

**Input** `{"rows":[[[0,0],0],[[1,0],0],[[1,1],1],[[1,1],1]],"queries":[[1,0],[0,1]]}`

**Reference** `[[0.3333333333333333,0.6],[0,1]]`. For each class multiply its prior by (matching bit count + 1)/(class count + 2) across columns and normalize. Likelihood ratios are 3/6 and 3/2. C checks unbalanced priors and constant bits. D checks multiple absent features and symmetric ties.

## E05 · Logistic optimization

**Brief.** From zero scalar weight and bias, perform `steps` simultaneous full-batch gradient descent updates of mean binary cross-entropy on scalar [x,label] `train` with learning rate `lr`. Return [weight, bias, mean test Brier score, test accuracy] at threshold ≥ 0.5. Inputs keep logits in [−30,30].

**Input** `{"train":[[-1,0],[1,1]],"steps":1,"lr":2,"test":[[0,0],[1,1]]}`

**Reference** `[1,0,0.1611647440642566,0.5]`. Let e = sigmoid(wx+b) − y. Subtract lr times mean(ex) and mean(e) using the same old parameters. Test probabilities 0.5 and 0.73105858. C tests asymmetric multi-step updates. D checks duplicated training samples and zero logits.

## E06 · Lloyd clustering

**Brief.** Given scalar `points` and initial `centers`, run exactly `rounds` simultaneous Lloyd updates. Assign by nearest center then smallest original center index. Keep an empty center unchanged. Return [final centers in original index order, freshly assigned labels, final sum of squared distances].

**Input** `{"points":[0,2,3,9],"centers":[0,5],"rounds":1}`

**Reference** `[[1,6],[0,0,0,1],15]`. Initial groups [0,2] and [3,9] give means 1 and 6. Point 3 switches, leaving squared errors 1,1,4,9. C checks empty clusters and exact ties. D checks reassignment after the last update and unsorted centers.

## E07 · Bootstrap ensemble

**Brief.** Each supplied `bags` list contains training indices sampled with replacement from scalar targets `y`. Fit one constant mean per bag. For each index average predictions from bags that omitted it. Return [ordered model means, number of covered indices, out-of-bag MAE over covered indices, ensemble prediction on a new row]. At least one index is covered.

**Input** `{"y":[0,3,6],"bags":[[0,0,1],[1,2,2],[0,2,2]]}`

**Reference** `[[1,5,4],3,3.6666666666666665,3.3333333333333335]`. Keep sampling multiplicities. Omitted predictions [5,4,1] give absolute errors 5,1,5. Average all models for a new row. C tests multiple omissions and uncovered rows. D checks duplicate indices and unequal bag lengths.

## E08 · Costs and threshold selection

**Brief.** Scores and labels are [score,label] rows in `val` and `test`. Predict positive for score ≥ threshold. Choose from `cuts` by least total validation cost with false positive cost `fp` and false negative cost `fn`, breaking ties toward the higher threshold. Return [threshold, validation cost, test FP count, test FN count, test cost].

**Input** `{"val":[[0.3,0],[0.4,1],[0.8,1]],"test":[[0.5,0],[0.2,1]],"cuts":[0.3,0.4,0.7],"fp":1,"fn":4}`

**Reference** `[0.4,0,1,1,5]`. Validation costs 1,0,4. Freeze the second cut and charge both test mistakes. C checks ties and scores equal to cuts. D changes the cost ratio and reverses held-out rankings.

## E09 · Grouped validation

**Brief.** Compare a global training-mean predictor with a per-category training-mean predictor on `rows` of [group,category,target]. Leave one entire group out per fold. Unseen categories use that fold's global mean. Return [global pooled MAE, category pooled MAE, mean across groups of (global MAE − category MAE)]. There are at least two groups.

**Input** `{"rows":[["a","x",0],["a","y",4],["b","x",2],["b","y",6]]}`

**Reference** `[2,2,0]`. Global held-out predictions are 4,4,2,2 and category predictions are 2,6,0,4. Pool by row for the first two measures and equally by group for the last. C tests a missing category and noncontiguous groups. D tests unequal groups and harmful category models.

## E10 · Rolling forecasts

**Brief.** For every integer time from `start` through the last index of `series`, forecast from the preceding `width` values using ordinary least squares with intercept on sequential time. Compare to repeating the last observation. Return [ordered linear forecasts, linear MAE, repeat-last MAE]. Use 2 ≤ width ≤ start < length.

**Input** `{"series":[1,3,5,8,8],"width":3,"start":3}`

**Reference** `[[7,10.333333333333334],1.6666666666666667,1.5]`. Center local times 0 through width−1, divide cross-deviation sum by time squared-deviation sum, evaluate at width. Slopes 2 and 2.5. C checks future perturbations and delayed start. D checks constant windows and width 2.

## E11 · Paired randomization inference

**Brief.** For 1–12 paired [baseline,candidate] returns in `pairs`, enumerate all sign assignments to the differences. Return [observed mean change, count of assignments at least as extreme in absolute mean, exact two-sided p]. Count ties and multiplicities, including the observed assignment. Inputs are integers.

**Input** `{"pairs":[[1,2],[3,5],[2,5]]}`

**Reference** `[2,2,0.25]`. Compare absolute signed sums against 6. Only all positive and all negative reach it among eight. C checks zeros and repeated effects. D tests mixed signs and a negative observed effect.

## E12 · Early stopping and replay

**Brief.** Each item of `runs` is a sequence of [validation loss, test loss] by increasing epoch from 1. Select the strict validation minimum so far, stopping upon `patience` consecutive non-improvements or exhaustion. Return [stopping epochs, selected epochs, mean selected test loss, mean test loss at stopping]. Patience is positive.

**Input** `{"runs":[[[3,5],[2,4],[2,3],[4,6],[1,1]],[[1,2],[2,4],[0,3]]],"patience":2}`

**Reference** `[[4,3],[2,3],3.5,4.5]`. Reset the counter on strict improvement only. Ignore epoch 5 of run one. Average [4,3] and [6,3] separately. C tests plateaus and patience 1. D checks resets, late recoveries and short runs.

## E13 · Offline Q-learning sweep

**Brief.** For each value in `rates`, reset a `states` by two table to zero. Process `log` rows [state,action,reward,next state,terminal] once in order with Q-learning and discount `gamma`. Return a list in rate order of [final table, greedy action per state], taking the lower action on ties.

**Input** `{"states":2,"rates":[0.5,1],"gamma":0.5,"log":[[1,1,4,0,true],[0,0,1,1,false]]}`

**Reference** `[[[[1,0],[0,2]],[0,1]],[[[3,0],[0,4]],[0,1]]]`. Add rate times (reward + discounted nonterminal next maximum − current entry). Second targets 2 and 3. C tests nonzero terminal successors and negative values. D tests revisits, self-loops and rate independence.

## E14 · Finite-horizon planning

**Brief.** A deterministic `model` lists for each state two actions [next state,reward,terminal]. Start with zero values and run `horizon` synchronous optimal Bellman backups with `gamma`. Horizon is positive. Return [last value vector, maximizing actions used in that last update]. Prefer lower action on ties.

**Input** `{"model":[[[1,0,false],[0,1,true]],[[1,4,true],[0,0,false]]],"gamma":0.5,"horizon":2}`

**Reference** `[[2,4],[0,0]]`. Maximize reward plus discounted previous value only for continuing actions. V1=[1,4], V2=[2,4]. C checks state-order dependence and cycles. D checks action switches, terminal masks and exact ties.

## E15 · Deterministic bandit replay

**Brief.** Evaluate a greedy policy on a `tape` of reward vectors, one per time. Pull each arm once in index order, then choose by greatest observed sample mean, lower index on ties. Update only the chosen arm. Return [actions, total reward, best fixed arm's total minus achieved total]. At least as many times as arms.

**Input** `{"tape":[[1,5],[0,2],[4,0],[3,1]]}`

**Reference** `[[0,1,1,0],6,2]`. After three actions both means are 1. Fixed totals are 8 and 8. Regret uses the best fixed arm across all times. C checks three arms and exploration. D checks ties and negative regret.

## E16 · Off-policy return estimation

**Brief.** For each logged episode in `episodes`, each step gives [reward,behavior probability of logged action,target probability of that action]. Behavior probabilities are positive and at least one episode has positive target weight. Compute trajectory-wise ordinary and self-normalized importance estimates of discounted return and effective sample size. Return [ordinary, normalized, ESS]. Discount `gamma` starts at exponent zero. Episodes have at most ten steps with behavior probabilities ≥ 0.1.

**Input** `{"episodes":[[[1,0.5,1],[2,1,1]],[[4,1,0.5]]],"gamma":0.5}`

**Reference** `[3,2.4,1.4705882352941178]`. Multiply probability ratios within each trajectory. Returns 2,4 with weights 2,0.5 give weighted sum 6. Divide by 2 and 2.5 respectively. ESS = 2.5²/4.25. C checks zero weights and varying lengths. D checks discount timing and unequal probability products.
