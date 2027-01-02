# Operator guide

## Task lifecycle

Choose **New task**. Priority 5 runs first among eligible work. A parent is a tree relationship. A dependency blocks scheduling until it completes. Use Ctrl or Cmd to select multiple dependencies. Agent roles are fixed to one planning/review supervisor and one engineering worker. Choose Operator for manual disposition. A supervisor plan is a checklist within one task. Create separately scheduled subtasks in the form.

Use **Tasks** to switch between the board and the tree. Click a task to see the plan, latest review, instructions, results and report. Pause takes effect between steps. An already running process can finish. Background experiments keep running when agent decisions pause. Use **Cancel job** for training. Cancelling the parent task stops its attached job. Cancelling a task does not undo effects. The controller will ask for a fresh approval before executing a sensitive tool. Reject by cancelling, or give instructions and retry from planning. A human override records a manual disposition.

Use **Conversations** to send an instruction to the next agent step. Earlier instructions outside the bounded window stay in history. **History** supports text, task, role and start-time filters, JSON export and local replay. Replay only changes the event display. **Memory** supports project, shared, worker and supervisor notes. Include trusted references when editing. Treat generated records as unverified.

## Workspaces and files

The default project root is `.data`. Set DATA_DIR to a dedicated directory before launch to switch projects. Only one controller may own it. The SQLite database is control.db. Files reside in work/<task-id>. Stop the service before copying the entire directory for backup. The workspace picker can seed an empty folder, a navigation example or an optional PPO project. To import an existing project set PROJECTS_DIR to a directory containing approved project folders and restart. Audit them first. The importer copies common text source formats, skips hidden paths, common secret filenames, links and large files, and caps imports at 1,000 files and 10 million characters. It does not copy Git metadata or installed environments. Place reviewed PDFs or datasets into a paused task folder manually.

Use **Code & artifacts** for sanitized text previews up to 1 MB, before and after views of the latest registry edit, diff history, binary downloads, selected image and video previews and reports. Commands can change files independently of the registry. Use approved Git status and diff commands for such work. The rollback tool restores the last registry change only when the current content still matches. Approved Git commits use tracked files. Initialize, configure local identity and stage explicitly as needed.

## Experiment protocol

GridWorld uses a six-by-six deterministic grid with a wall and four actions. A successful terminal move earns 20, other moves cost one, and episodes stop after 60 moves. The Q table uses a discount of 0.95 with decreasing exploration. Reward is a ten-episode training mean, evaluation is a greedy rollout, and loss is the latest episode's mean squared temporal difference error. Seed 42 and 400 episodes are the defaults. A successful run demonstrates this small environment only.

**Experiments** runs standalone training on a separate process, tracks JSON metrics, saves two Q tables, and records duration, source, memory and the first NVIDIA GPU when available. Reproduce creates a new GridWorld run with the original configuration using the currently installed example. Compare source hashes before interpreting results. Select another run to overlay its metrics. Logs remain in History. A checkpoint is a learned policy, with no optimizer or RNG resumption.

The worker can request a custom train or evaluation job with an argument array and a timeout. Approve the exact code and parameters only after review. Emit newline-delimited JSON to stdout with numeric step and optional reward, loss, evaluation, success and a checkpoint path relative to the task folder. Flush each line. The controller monitors progress without repeated LLM calls and returns the final samples to the worker. The dashboard keeps up to 2,000 recent metric points per job. Acknowledged external effects cannot be rolled back.

The Windows workspace has a dedicated CPU PyTorch environment. Under **Experiments**, select **CartPole-v1 · PPO**, choose rounds and click **Start training**. One round trains for 2,048 steps and runs 25 evaluation episodes. The dashboard highlights the best validation checkpoint and any large drops. Reproduce uses the installed code and original parameters. A single training seed creates one run. Enter multiple distinct seeds separated by commas to queue a study with one run per seed. The study shows the mean and population standard deviation of final evaluations from completed runs only. Queued jobs can be cancelled. After a restart the scheduler resumes untouched queued jobs and flags uncertain dispatches.

For an editable PPO project, install the rl extra in the execution environment, select the CartPole workspace template, then have a configured worker request an experiment with this argument array

```json
{"mode":"train","name":"PPO seed 42","argv":["python","train_ppo.py","--seed","42","--rounds","10"],"seed":42,"dataset":"CartPole-v1","timeout":3600}
```

The adapter uses [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html), [Gymnasium CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/) and [deterministic evaluation](https://stable-baselines3.readthedocs.io/en/master/common/evaluation.html). It records five evaluation seeds per training checkpoint and flags drops over 50 points. The built-in standalone adapter was exercised with CPU PyTorch on Windows. Custom worker experiments run under the configured command runner and require their own installed packages.

## World model studies

Open **World Models**, expand **New study** and choose the recordings. Real recordings use the GPU, so set a limit and tick the approval box. Practice recordings are made up, need no GPU and only show that the machinery works.

Then choose what to **Compare**. A study always trains two versions of a model that differ in one setting: real against shuffled actions, two encoders, two numbers of past frames, two training lengths or two amounts of training data. The form shows the exact question, the main measure and the time it needs before you start. Under **More settings** you can fix the settings that both versions share. What you leave open is up to the agents, within limits that the controller enforces. Select **Start study**. Everything after that is automatic.

The engineer proposes the plan and the supervisor questions it before anything trains. Both follow fixed rules for now, and those rules only ever shorten the training to fit your GPU limit. No agent can change what you fixed, what is compared, the scoring or the limits. A plan that tries stops before anything runs. The controller then runs one job at a time and shows its progress. Before the agents review the result, and again before it is saved, the controller recomputes the errors from the saved paths.

| What happens | What KineMetis does |
| --- | --- |
| Training is interrupted, or KineMetis is restarted | It continues from the last checkpoint, up to three times per job. After that it pauses and asks you. |
| Another kind of job is interrupted, or training has no checkpoint yet | It pauses. Select **Resume** to run that job again. |
| The GPU is busy | The study waits and says why. |
| An encoder has not been [prepared](../worldmodel/README.md#prepare-an-encoder) for these recordings | It pauses before anything trains. Prepare it, then select **Resume**. |
| The GPU limit is reached | It pauses and keeps its checkpoint. **Resume** allows the same amount again. |
| A file, hash or number does not match its record | It stops without a finding. Start a new study. |
| The result is negative or unclear | It is saved as it is. |

Each encoder has its own position reader, which turns its features into positions. When you compare two encoders, the errors therefore cover predicting and reading positions together. The page shows how far off each reader is on its own.

Select **Pause** to free the computer. Training continues later from its last checkpoint. **Cancel** ends the study. **Verify & export ZIP** repeats every check, then packs the finding, the scores, the job files and the code that ran. Trained models stay in the Linux environment.

## World model campaigns

One good result can be luck, and the more you try, the more likely that is. So a study only ever says that a version *looks better*. To find out whether that holds, use a campaign. Open **World Models** and expand **New campaign** under **Campaigns**. Choose the recordings, the number of tries and one to six ideas, which take turns. The form shows every seed and the time it needs. Select **Start campaign**. Nothing can be changed after that.

1. **Search.** Each try is a full study with seeds of its own.
2. **Repeat.** The best try runs once more, unchanged, with new seeds on recordings that no search may use. If no try looked better, the campaign ends here.
3. **Test.** If the repeat also looks better, the controller opens the test recordings of that second set, once, and scores the same models on them.

Only if the result holds each time, and the three training runs agree well enough, does the campaign say **Confirmed**. Otherwise it says **Not confirmed** and why. The controller decides this by fixed rules, and no agent takes part. The rules are on the page before you start.

| What happens | What KineMetis does |
| --- | --- |
| A try fails or is cancelled | It stays in the list, counts as a try and is not replaced. |
| Three tries in a row give no result | The campaign pauses. Look at why, then select **Resume**. |
| The GPU limit leaves no room for another try | The search ends early. Time for the repeat is set aside first. |
| The repeat ends without a result | Nothing is confirmed. There is no second repeat. |
| You pause, resume or cancel the campaign | The study that is running does the same. |

To check a finished study that looks better, select **Repeat it on new recordings** below its result. Each study can be repeated once. A copy with the same settings and seeds gives the same models, so it gets no repeat of its own. Forecasts from the repeat and the test recordings stay hidden, so that no later idea can be tuned to them. The exported ZIP does hold their scores and the true positions of the arm and the bowl, because others need those to check the result. Do not use it to choose new ideas.

For now campaigns only run on practice recordings. LIBERO recordings need a second prepared task first.

## Permissions and incidents

Sign in as `operator` with the generated password in `DATA_DIR/.operator-token` (default `.data/.operator-token`). See [Security](../SECURITY.md) for access, recovery and upgrade instructions.

**Settings → Custom commands** defaults to **Disabled**. This leaves the built-in examples, workspace file tools and model review available. Select **Docker** after installing the runner below. **Host** requires both `KINEMETIS_ALLOW_HOST=1` on the controller at startup and the Host selection in Settings. Only enable it for trusted work in a dedicated environment. Changing the execution mode still requires each proposed command to be approved.

Every arbitrary command, code execution, Git operation, research request, PDF extraction, rollback, edit, non-agent file overwrite and custom experiment requires operator approval. The built-in validator and GridWorld run fixed trusted scripts in isolated Python mode. The filesystem registry denies traversal, links, hidden files and reserved names. No external paths or hardware-specific operations are provided. Do not approve host code you have not inspected, including code from a repository, model or research document. Host approval does not limit the child to the displayed folder. Disconnect physical devices and remove cloud credentials before using untrusted workloads.

Build `docker build --target runner -t kinemetis-runner .` on the native host. The optional runner uses an existing local image, a non-root user, a read-only root filesystem, temporary storage and a writable task folder. It disables networking, drops capabilities and limits processes, CPU and memory. Ensure the container user can write to the task folder. A missing daemon or image fails the operation. There is no fallback to host execution. The Compose controller has no Docker socket.

The fixed navigation and grid examples run in the controller environment. Remote provider requests and allowlisted research use the controller network. RESEARCH_HOSTS is empty by default. Add only trusted HTTPS domains, for example api.openalex.org for literature, and check their access requirements. No automatic redirects.

For engineering revisions, select **Allow one engineer counterproposal per revision** when creating the task. The engineer can accept the requested method, cite a recent result and propose an alternative, or escalate. The supervisor can adopt the counterproposal, maintain the requested method or escalate. A counterproposal never counts as a successful test or grants permission to use a tool. Inspect the exchange in Task details or the engineering report. This option can add two model responses per revision before retries.

Budget or context pauses require reviewing task and project limits before resuming. If a crash leaves an uncertain operation, inspect History, the recorded PID, files, external state and any running containers before retrying from plan. Stop orphan jobs first. An interrupted process may have completed outside the controller. A provider reservation retained after a crash is a conservative estimate. Check invoices independently.
