# AGENTS.md — startup runbook

Project: **Mathematics in Deep Learning** (JetBrains Academy / EduTools course).

When starting work on this course, do the steps below.

## 1. Python environment

- Use the project venv `.venv` (Python **3.12**). The course requires 3.12.
- It is built with `uv` from `requirements.txt`.
- Rebuild it if it is missing or broken:
  ```bash
  uv venv --python 3.12 .venv --clear
  uv pip install --python .venv/bin/python -r requirements.txt
  ```
- In IntelliJ IDEA / PyCharm set the project interpreter to `.venv/bin/python`.
- The EduTools **Check** button needs this interpreter. A wrong interpreter makes the checker fail on `import torch`.

## 2. Start the notebook servers

Run both commands from the course root.

### Jupyter — for `.ipynb` tasks
Used by: Fully Connected NNs, Training a Network, Optimizers, Deep Fully Connected NNs.
```bash
.venv/bin/jupyter lab --no-browser --port=8888 --ServerApp.ip=127.0.0.1 \
    --IdentityProvider.token='' --ServerApp.password=''
```
Open: `http://127.0.0.1:8888/lab` (no token; localhost only).

### Marimo — for `task.py` tasks
Used by: Calculus, Probability (these `task.py` files are Marimo apps).
```bash
.venv/bin/marimo edit --headless --host 127.0.0.1 --port 2718 --no-token
```
Open: `http://localhost:2718`

## 3. Open in browser

- After each server prints its URL, open it in the default browser:
  ```bash
  xdg-open <url>
  ```

## Notes

- `.ipynb` tasks run in Jupyter or inside IntelliJ IDEA (Ultimate has Jupyter).
- `task.py` tasks are Marimo apps, not plain scripts.
- Grading always uses a tiny offline dataset and 1 epoch (`IS_UNITTEST = True`).
- `tests/test_task.py` is empty on purpose. The EduTools plugin injects the real tests at check time.
