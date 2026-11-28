"""Build and execute a percent-format notebook using this Python interpreter."""

import argparse
import hashlib
import pathlib
import sys
import time

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


def convert(source):
    cells, kind, lines = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(lines).strip("\n")
        if kind == "markdown":
            text = "\n".join(
                line[2:] if line.startswith("# ") else "" if line == "#" else line
                for line in text.splitlines()
            )
            cell = nbformat.v4.new_markdown_cell(text)
        else:
            cell = nbformat.v4.new_code_cell(text)
        cell.id = f"cell-{len(cells):02d}"
        cells.append(cell)

    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        else:
            lines.append(line)
    flush()
    return nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3 (photonics-dl)",
                       "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("destination", type=pathlib.Path)
    args = parser.parse_args()
    destination = args.destination.resolve()
    notebook = convert(args.source)
    # Use the invoking environment, regardless of the user's installed kernelspec.
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher",
                                "-f", "{connection_file}"]
    client = NotebookClient(notebook, km=manager, timeout=120,
                            resources={"metadata": {"path": str(destination.parent)}})
    start = time.perf_counter()
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    elapsed = time.perf_counter() - start
    notebook.metadata["build_record"] = {
        "execution_seconds": elapsed,
        "python": sys.executable,
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
    }
    nbformat.validate(notebook)
    nbformat.write(notebook, destination)
    print(f"Executed {destination.name} in {elapsed:.2f} s with {sys.executable}")


if __name__ == "__main__":
    main()
