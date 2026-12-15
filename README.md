# g4q

A SLURM-style queue and live monitor for Google Colab GPUs, run from your Mac.

You submit a Python project. g4q asks Colab for a G4 until one is free, runs your
script there, brings the results back, and releases the GPU. It drives Google's
official [`colab` CLI](https://github.com/googlecolab/google-colab-cli) and does
not modify it.

## Install

```bash
brew install uv google-colab-cli
colab usage                       # first time: sign in with the link it prints
uv tool install ./g4q             # from the folder that contains this one
g4q doctor                        # checks the setup
g4q autostart on                  # optional: survive restarts
```

After changing g4q's code: `uv tool install --reinstall ./g4q`

## Use it in a project

```bash
cd ~/my-project
g4q init                          # creates g4q.toml; set `script` in it
g4q submit                        # or: g4q submit train.py --epochs 3
g4q monitor                       # live dashboard in your browser
```

| SLURM | g4q |
|---|---|
| `sbatch` | `g4q submit` |
| `squeue` | `g4q list` |
| `tail -f slurm-1.out` | `g4q log 1 -f` |
| `scancel 1` | `g4q cancel 1` |

A folder with `g4q.toml` is sent whole, minus `.git`, `.venv`, `.env`, `outputs`
and anything in `exclude`. Without `g4q.toml`, only the script is sent, plus any
`-f FILE`. Options for g4q go before the script name.

## Rules for your script

- **Save results in `outputs/`.** Nothing else comes back. Results land in
  `~/.g4q/jobs/<id>/outputs`.
- **Use `cuda`, relative paths and no `input()`.** It runs on Linux, not your Mac.
- **Download big data inside the script** instead of sending it from your Mac.

### Surviving the Colab time limit

`outputs/` is copied to your Mac every 15 minutes while the job runs. With
`retries = 2`, a job that Colab ends early starts again with the last copy of
`outputs/` put back. Your script has to pick up from there:

```python
import os, torch
CKPT = "outputs/last.pt"
start = 0
if os.path.exists(CKPT):
    saved = torch.load(CKPT)
    model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
    start = saved["epoch"] + 1

for epoch in range(start, epochs):
    train_one_epoch()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}, CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)      # never leaves a half-written file
```

Keep only the checkpoints you need: every change to `outputs/` sends all of it again.

### API keys

List names, never values: `secrets = ["HF_TOKEN"]`. The value comes from your
terminal or the project's `.env`. It is kept in a file only your account can read,
deleted when the job ends, and hidden in the job's output.

### Notebooks and shell scripts

```bash
jupyter nbconvert --to script notebook.ipynb     # then remove `!pip` and `%` lines
```

For `run.sh`, queue a `run.py` containing:

```python
import subprocess
subprocess.run(["bash", "run.sh"], check=True)
```

## What happens when something goes wrong

| Problem | What g4q does |
|---|---|
| No G4 free | Waits, and asks again every 5 minutes |
| Mac sleeps or goes offline while a job runs | The job keeps running; g4q catches up later |
| Mac sleeps while waiting for a GPU | Waiting pauses until it wakes |
| Sign-in expires | Notifies you and waits for `colab usage` |
| Upload or setup fails | Tries again, 3 times in all |
| Colab ends the session | Fails, or starts again if `retries` allows |
| Machine stops responding (often out of memory) | The same |
| g4q itself crashes or the Mac restarts | `g4q start` (or autostart) picks up where it was |
| Results fail to download | Keeps the GPU on, marks the job `HELD`; run `g4q fetch ID` |
| GPU idle for 15 minutes, or under 1 hour of compute units | Notifies you; does not stop the job |

A `HELD` job still uses compute units until you run `g4q fetch` or `g4q cancel`.

## The code

| File | Job |
|---|---|
| `colab.py` | The only file that calls `colab`. If a CLI update breaks something, look here |
| `worker.py` | Background process: waits, launches, follows, recovers |
| `remote_job.py` | Runs inside Colab: output, GPU readings, copies of `outputs/` |
| `monitor.py`, `monitor.html` | Dashboard, only reachable from your own computer |
| `store.py`, `cli.py` | Job files, commands |

Run the tests with `uv run pytest`. They use a simulated Colab, so they cost nothing.
