# g4q

A SLURM-style queue and live monitor for Google Colab GPUs, run from your Mac.

Give it any `.py` or `.ipynb` file. g4q asks Colab for a GPU every 60 seconds until one
is free, runs your file there, brings everything back, and releases the GPU. It drives
Google's official [`colab` CLI](https://github.com/googlecolab/google-colab-cli) and does
not modify it, and it never writes to your project.

## Install

```bash
brew install uv google-colab-cli
colab usage                       # first time: sign in with the link it prints
uv tool install ./g4q             # from the folder that contains this one
g4q doctor                        # checks the setup
g4q autostart on                  # optional: survive restarts
```

After changing g4q's code: `uv tool install --reinstall ./g4q`

## Run a file

```bash
g4q run train.py                        # on a CPU; or: g4q run ~/anywhere/notebook.ipynb
g4q run --gpu A100 train.py --epochs 3  # g4q options first, then the file and its arguments
g4q run --gpu A100,L4,G4 train.py       # takes whichever is free first, asking in this order
g4q run --gpu T4 -r requirements.txt -f data.csv train.py
```

Without `--gpu` it runs on a CPU machine. GPUs: `T4`, `L4`, `G4`, `A100`, `H100`, if your
Colab plan has them.

`run` shows the output live; Ctrl-C stops watching, not the job. `submit` is the same
without watching. `.py` files next to yours that it imports are sent too. Send data files
and folders with `-f`, or a whole folder with `-p FOLDER`.

Everything is kept in `~/.g4q/jobs/<id>/`:

| File | What |
|---|---|
| `output.log` | Everything the script printed |
| `errors.log` | Why it failed, with the last traceback (only if it failed) |
| `outputs/` | What the script saved in `outputs/`, and `NAME.executed.ipynb` for notebooks |
| `files/` | Every other file it made or changed in its folder |
| `content/` | The same, for files written straight to `/content` |
| `events.log` | What g4q did: waiting, GPU given, GPU released |

`output.log` and `errors.log` are written when the job ends; until then use `g4q log ID -f`.

## All commands

| Command | What it does | SLURM |
|---|---|---|
| `g4q run FILE` | Queue a file and watch it | `srun` |
| `g4q submit FILE` | Queue a file without watching | `sbatch` |
| `g4q list` | Show all jobs | `squeue` |
| `g4q log ID` | Show a job's history and output; `-f` keeps following | `tail -f slurm-1.out` |
| `g4q cancel ID` | Cancel a job and release its GPU | `scancel` |
| `g4q fetch ID` | Retry a `HELD` job's download now | |
| `g4q monitor` | Live dashboard in your browser; `--port N`, `--no-browser` | |
| `g4q start` | Start the queue if it is not running | |
| `g4q autostart on` / `off` | Start the queue at login, or stop doing so | |
| `g4q doctor` | Check the setup and list active Colab sessions | |
| `g4q init` | Create `g4q.toml` in this folder (optional) | |

Options for `run` and `submit`, always before the file name:

| Option | What it does | Default |
|---|---|---|
| `--gpu NAME[,NAME]` | GPU to ask for, or several in order | `CPU` |
| `-r`, `--requirements FILE` | Install these packages first | none |
| `-f`, `--file PATH` | Also send this file or folder (repeatable) | none |
| `-p`, `--project FOLDER` | Send this whole folder; the file name is then relative to it | none |
| `-s`, `--secret NAME` | Pass this API key (repeatable) | none |
| `--every MIN` | Minutes between requests for a GPU, at least 1 | 1 |
| `--hours N` | Stop the script after this many hours | no limit |
| `--sync MIN` | Minutes between copies of the results; 0 = only at the end | 15 |
| `--retries N` | Restarts allowed if Colab ends the session | 0 |
| `--linger MIN` | How long the GPU waits for a sleeping Mac, at least 1 | 30 |

### Optional: settings for a project

`g4q init` creates `g4q.toml` in a folder, to keep settings there. Such a folder is then
sent whole, minus `.git`, `.venv`, `.env`, `outputs` and anything in `exclude`.

## Closing the laptop

| When you close the lid | What happens |
|---|---|
| Waiting for a GPU | The job is **not** cancelled, but a sleeping Mac cannot ask. It continues when you open the lid |
| Script running | It keeps running on Colab. g4q catches up when you open the lid |
| Script ends while the Mac sleeps | The GPU waits 30 minutes for your Mac, then releases itself. **Results not copied yet are lost** |

For the last case choose how long with `--linger MINUTES`: higher is safer, lower is
cheaper. To keep the Mac working with the lid closed, connect power and an external
display. With the lid open, g4q already prevents idle sleep while jobs are queued.

After a restart, `g4q start` continues the queue; `g4q autostart on` does it for you.

## Rules for your script

- **Big files belong in `outputs/`.** Files elsewhere come back only up to 2 GB in total
  (`extra_mb` in `g4q.toml`); g4q tells you what it left out.
- **Use `cuda`, relative paths and no `input()`.** It runs on Linux, not your Mac.
- **Download big data inside the script** instead of sending it from your Mac.

### Surviving the Colab time limit

Results are copied to your Mac every 15 minutes while the job runs. With
`--retries 2`, a job that Colab ends early starts again with the last copy of
the results put back. Your script has to pick up from there:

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

List names, never values: `g4q run -s HF_TOKEN train.py`, or `secrets = ["HF_TOKEN"]` in
`g4q.toml`. The value comes from your
terminal or the project's `.env`. It is kept in a file only your account can read,
deleted when the job ends, and hidden in the job's output.

### Notebooks

`!pip install` and `%` lines work. Things that need a browser do not: `drive.mount`,
`files.upload`, `userdata.get` and `input()`. Use `-f` and `-s` instead.

### Shell scripts

For `run.sh`, queue a `run.py` containing:

```python
import subprocess
subprocess.run(["bash", "run.sh"], check=True)
```

## What happens when something goes wrong

| Problem | What g4q does |
|---|---|
| Colab gives no GPU | Shows Colab's answer and asks again every 60 seconds (`--every MIN` changes it) |
| Colab answers `HTTP 503` 5 times in a row | Keeps asking, and notifies you. See below |
| Mac sleeps or goes offline while a job runs | The job keeps running; g4q catches up later |
| Mac sleeps while waiting for a GPU | Waiting pauses until it wakes |
| Sign-in expires | Notifies you and waits for `colab usage` |
| Upload or setup fails | Tries again, 3 times in all |
| Colab ends the session | Fails, or starts again if `--retries` allows |
| Machine stops responding (often out of memory) | The same |
| g4q itself crashes or the Mac restarts | `g4q start` (or autostart) picks up where it was |
| Results fail to download | Marks the job `HELD` and keeps trying for 30 minutes (`--linger`), then releases the GPU |
| Releasing the GPU fails | Keeps trying for 30 minutes, then notifies you. A finished script's VM also releases itself |
| GPU idle for 15 minutes, or under 1 hour of compute units | Notifies you; does not stop the job |

A `HELD` job still uses compute units. `g4q fetch ID` tries again at once, `g4q cancel ID` gives up.

## Checking the connection

When a GPU does not connect, test it alone, without the queue or your script:

```bash
python3 checks/check_cpu.py       # also: check_t4.py, check_l4.py, check_g4.py, check_a100.py
```

Each one asks Colab once, prints the machine's CPU, memory and GPU (or Colab's exact
answer), deletes the runtime, and checks that it is gone. **Connecting uses a small amount
of compute units.**

| Result | Meaning |
|---|---|
| CPU works, GPUs answer `HTTP 503` | Sign-in and setup are fine. Open [Colab](https://colab.research.google.com) once with the same account and accept its terms. If the GPU works there but not here, it is a [known problem of the CLI](https://github.com/googlecolab/google-colab-cli/issues/282) |
| CPU fails too | Sign-in, connection or account problem: run `g4q doctor` |

## The code

| File | Job |
|---|---|
| `colab.py` | The only file that calls `colab`. If a CLI update breaks something, look here |
| `worker.py` | Background process: waits, launches, follows, recovers |
| `remote_job.py` | Runs inside Colab: output, GPU readings, results, releasing itself |
| `remote_notebook.py` | Runs a notebook inside Colab |
| `monitor.py`, `monitor.html` | Dashboard, only reachable from your own computer |
| `store.py`, `cli.py` | Job files, commands |
| `checks/` | One connection test for each kind of machine |

Run the tests with `uv run pytest`. They use a simulated Colab, so they cost nothing.
