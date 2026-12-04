"""Reproduce the HW3 results by running the notebook's Python cells in order."""

import json
import os
from pathlib import Path

import matplotlib


def main():
    matplotlib.use("Agg")
    notebook = Path(__file__).resolve().with_name("code.ipynb")
    os.chdir(notebook.parent)
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    namespace = {"__name__": "__main__"}
    for number, cell in enumerate(cells, start=1):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{notebook.name} cell {number}", "exec"), namespace)


if __name__ == "__main__":
    main()
