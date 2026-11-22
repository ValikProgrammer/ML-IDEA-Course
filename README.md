# Mathematics in Deep Learning: local setup

Python with torch, numpy and jupyter lives in `/home/vector/Desktop/NUP/ML/venv`.
All commands below are run from this folder (the course root).

```sh
PY=/home/vector/Desktop/NUP/ML/venv/bin/python
```

## Quick start (open in the browser)

```sh
PYTHONPATH="$PWD" /home/vector/Desktop/NUP/ML/venv/bin/python -m jupyter lab
```

```sh
PYTHONPATH="$PWD" /home/vector/Desktop/NUP/ML/venv/bin/python -m marimo edit .
```

## Open the whole course in the browser (Jupyter)

Start Jupyter **from the course root**, not from a task folder. The file browser
then shows the entire tree (`Calculus`, `Linear Algebra`, `Probability`,
`Training a Network`) and you open any `task.ipynb` from it.

```sh
PYTHONPATH="$PWD" $PY -m jupyter lab        # or: ... -m jupyter notebook
```

- Opens on <http://localhost:8888/> (the URL with `?token=...` is printed in the terminal).
  If port 8888 is busy it picks 8889, and so on; add `--port 8888` to force one.
- `PYTHONPATH="$PWD"` is required: notebooks do `import utils`, and `utils/`
  sits in the course root. Without it you get `ModuleNotFoundError: No module named 'utils'`.
- To open one notebook directly: `PYTHONPATH="$PWD" $PY -m jupyter notebook "Training a Network/2. Gradient Descent Practice/task.ipynb"`.
  The file tree is still reachable from the root of that same server (click the folder icon / "Files" tab).
- Use `task.ipynb`, not `.task.ipynb` (the hidden dot-file is the teacher's version).
- Stop the server with `Ctrl+C` in the terminal.

## Tasks that are `task.py` (marimo), not notebooks

Roughly half of the tasks are marimo apps, so they do **not** appear as notebooks in Jupyter
(you will see a plain `task.py`). Open those with marimo:

```sh
PYTHONPATH="$PWD" $PY -m marimo edit "Calculus/<lesson>/task.py"
```

Quiz-style tasks have neither file; they are answered in the IDE plugin.

## Check a task without the IDE

```sh
$PY check.py --list                                              # list tasks
$PY check.py "Training a Network/2. Gradient Descent Practice"   # run its checker
```

- Argument is a path or a unique part of the name; ambiguous names list the matches.
- Takes about a minute per task. Prints how many checks passed and groups the failures.
- Nothing is sent anywhere. (The IDE Check button, in contrast, also posts your
  submission to JetBrains' server.)
- Float32 checks use an absolute tolerance of `1e-4` (`eps` in `utils/checker.py`), so
  values around 1000 can fail by a single rounding bit even when the code is right.

## Layout

```
check.py                  checker runner (see above)
utils/                    checker, notebook executor (imported by every task)
<Course>/<N. Lesson>/
    task.ipynb | task.py  the one you edit
    .task.ipynb | .task.py   teacher version, don't touch
    xinputs.npz           inputs;  yanswer.npz  public reference answers
    tests/test_task.py    empty on disk: the IDE plugin fills it only during Check
```
