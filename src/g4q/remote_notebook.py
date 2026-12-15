"""Runs a notebook inside the Colab VM: live output to the log, results to a copy.

Usage: remote_notebook.py NOTEBOOK COPY. The copy is saved after every cell, so it
has all outputs up to an error. `!commands` and `%magics` work as in Jupyter.
"""
import json
import os
import re
import subprocess
import sys

try:
    import ipykernel  # noqa: F401
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, DeadKernelError
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nbclient", "ipykernel"], check=True)
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, DeadKernelError

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def show(text, end=""):
    sys.stdout.write(ANSI.sub("", text) + end)
    sys.stdout.flush()


class Live(NotebookClient):
    """Prints what each cell says as it says it."""

    def process_message(self, msg, cell, cell_index):
        kind, content = msg["msg_type"], msg["content"]
        if kind == "stream":
            show(content["text"])
        elif kind == "error":
            show("\n".join(content["traceback"]) or "%s: %s" % (content["ename"], content["evalue"]), "\n")
        elif kind in ("execute_result", "display_data"):
            show(content["data"].get("text/plain", ""), "\n")
        return super().process_message(msg, cell, cell_index)


def main(source, copy):
    nb = nbformat.read(source, as_version=4)
    secrets = [os.environ.get(n, "") for n in os.environ.get("G4Q_SECRETS", "").split(",") if n]

    def save(**_):
        text = nbformat.writes(nb)
        for value in secrets:
            if len(value) >= 6:
                text = text.replace(json.dumps(value)[1:-1], "[hidden]")
        with open(copy + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(copy + ".tmp", copy)

    # Always python3: the notebook may name an environment that exists only on your computer.
    client = Live(nb, timeout=None, kernel_name="python3",
                  resources={"metadata": {"path": os.path.dirname(os.path.abspath(source))}},
                  on_cell_start=lambda cell, cell_index: cell.cell_type == "code" and show(
                      "[g4q] cell %d of %d" % (cell_index + 1, len(nb.cells)), "\n"),
                  on_cell_executed=save)
    try:
        client.execute()
    except CellExecutionError as e:
        return 0 if e.ename == "SystemExit" and e.evalue in ("", "0", "None") else 1
    except DeadKernelError:
        show("[g4q] the notebook's kernel died (often out of memory)", "\n")
        return 1
    finally:
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
