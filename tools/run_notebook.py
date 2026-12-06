"""
Runs a notebook from top to bottom and reports each code cell, for the notebook smoke test.

The notebook is executed with nbclient in the working folder given, as "Run all" would. Settings
can be changed for the run without editing the file: `--set NAME=VALUE` adds the assignment at
the end of the cell that first assigns NAME (for example a smaller number of questions on a
machine without a GPU). The executed copy, with its outputs, is written to `--out`.

Run it in an environment that has nbclient and ipykernel:

    python tools/run_notebook.py notebooks/thai_qgen_pipeline.ipynb --cwd notebooks --out executed.ipynb

It prints one line per code cell and exits with 1 when a cell fails, 0 otherwise.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ERROR_TAIL_CHARS = 4000
"""How much of a failed cell's error text is printed."""


def apply_settings(notebook: nbformat.NotebookNode, settings: list[str]) -> None:
    """
    Overrides settings of a notebook, in place.

    Each setting is appended as a line to the first code cell that assigns the name at the start
    of a line, so the value holds for every later cell and the original line stays readable.

    @param notebook the notebook to change
    @param settings NAME=VALUE strings; VALUE is Python source
    @throws ValueError when a setting has no "=" or no cell assigns the name
    """
    for setting in settings:
        name, separator, value = setting.partition("=")
        name = name.strip()
        if not separator or not name.isidentifier():
            raise ValueError(f"expected NAME=VALUE, got {setting!r}")
        for cell in notebook.cells:
            if cell.cell_type == "code" and any(
                    line.startswith(f"{name} =") for line in cell.source.splitlines()):
                cell.source += f"\n{name} = {value.strip()}"
                break
        else:
            raise ValueError(f"no code cell assigns {name}")


def cell_report(notebook: nbformat.NotebookNode) -> list[str]:
    """
    Describes the state of every code cell after a run.

    @param notebook the executed notebook
    @return one line per code cell: its index, whether it ran, and its number of outputs
    """
    lines = []
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        kinds = [output.output_type for output in cell.get("outputs", [])]
        if "error" in kinds:
            state = "ERROR"
        elif cell.get("execution_count"):
            state = "ran"
        else:
            state = "not run"
        lines.append(f"cell {index:2d}  {state:7s}  {len(kinds)} outputs")
    return lines


def main(argv: list[str] | None = None) -> int:
    """
    Command-line entry point.

    @param argv the arguments, or None for sys.argv
    @return 0 when every cell ran, 1 when a cell failed
    """
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--cwd", type=Path, default=None,
                        help="folder to run the notebook in (default: the notebook's folder)")
    parser.add_argument("--out", type=Path, default=None, help="where to write the executed copy")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="settings",
                        help="override a setting of the notebook for this run (repeatable)")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds allowed per cell")
    args = parser.parse_args(argv)

    notebook = nbformat.read(args.notebook, as_version=4)
    apply_settings(notebook, args.settings)
    cwd = args.cwd or args.notebook.parent
    client = NotebookClient(notebook, timeout=args.timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(cwd)}})
    started = time.time()
    failed = False
    try:
        client.execute()
    except CellExecutionError as error:
        failed = True
        print("A cell failed:\n" + str(error)[-ERROR_TAIL_CHARS:])
    if args.out:
        nbformat.write(notebook, args.out)
    print("\n".join(cell_report(notebook)))
    print(f"{'failed' if failed else 'all cells ran'} in {time.time() - started:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
