"""Run one task's checker from the terminal, without the IDE plugin.

Usage
-----
    python check.py --list
    python check.py "Training a Network/2. Gradient Descent Practice"
    python check.py "Gradient Descent"      # unique part of the path
    python check.py 2                       # "2. ..." -- only if one lesson has it

Run it with the interpreter that has torch/numpy/jupyter installed
(e.g. /home/vector/Desktop/NUP/ML/venv/bin/python).

It does what the plugin's Check button does -- utils.checker.check_code_task()
in the task directory -- and prints a short summary instead of one line per
checked value. Nothing is sent anywhere. Like the plugin run, it rewrites
xinputs.npz / yanswer.npz in the task directory.
"""

import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".venv", "venv", ".idea", "__pycache__", ".ipynb_checkpoints"}


def find_tasks():
    tasks = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        if "task-info.yaml" in filenames and (".task.ipynb" in filenames or ".task.py" in filenames):
            tasks.append(Path(dirpath))
    return sorted(tasks)


def resolve(query, tasks):
    direct = (ROOT / query).resolve()
    if direct in tasks:
        return direct
    # a file inside a task folder (e.g. the notebook open in the IDE)
    for parent in direct.parents:
        if parent in tasks:
            return parent
    q = query.lower()
    matches = [
        t for t in tasks
        if q in str(t.relative_to(ROOT)).lower() or t.name.lower().startswith(q + ".")
    ]
    return matches


def summarize(status):
    """Group 'public -> fn_history_4 -> 17' style entries by their key."""
    failed = [e for e in status if not e["ok"]]
    groups = defaultdict(list)
    for e in failed:
        m = re.match(r"^(.*) -> (\d+)$", e["name"])
        key, idx = (m.group(1), int(m.group(2))) if m else (e["name"], None)
        groups[key].append((idx, e.get("status", "")))

    print(f"\n{len(status) - len(failed)} passed, {len(failed)} failed (of {len(status)} checks)")
    for key, items in groups.items():
        idxs = [i for i, _ in items if i is not None]
        where = f" at {len(idxs)} positions, first: {sorted(idxs)[:8]}" if idxs else ""
        print(f"\nFAILED  {key}{where}")
        msg = next((s for _, s in items if s), "")
        if msg:
            print("  " + msg.strip().replace("\n", "\n  "))
    return not failed


def main():
    parser = argparse.ArgumentParser(description="Run a task's checker without the IDE.")
    parser.add_argument("task", nargs="*", help="task path, or a unique part of its name")
    parser.add_argument("--list", action="store_true", help="list available tasks")
    args = parser.parse_args()
    # an unquoted path with spaces (e.g. from an IDE run configuration) arrives in pieces
    args.task = " ".join(args.task)

    tasks = find_tasks()
    if args.list:
        for t in tasks:
            print(t.relative_to(ROOT))
        return 0

    if not args.task:
        # no path given (an IDE run configuration may pass an empty one):
        # take the task whose notebook was edited last
        def edited(t):
            files = [f for f in (t / "task.ipynb", t / "task.py") if f.is_file()]
            return max((f.stat().st_mtime for f in files), default=0)
        task_dir = max(tasks, key=edited)
        print(f"No task given, using the one edited last: {task_dir.relative_to(ROOT)}")
        matches = task_dir
    else:
        matches = resolve(args.task, tasks)
    if isinstance(matches, Path):
        task_dir = matches
    elif len(matches) == 1:
        task_dir = matches[0]
    else:
        print(f"{args.task!r} matches {len(matches)} tasks, be more specific:" if matches
              else f"No task matches {args.task!r}. Use --list.")
        for t in matches:
            print("  ", t.relative_to(ROOT))
        return 2

    print(f"Checking {task_dir.relative_to(ROOT)}")
    sys.path.insert(0, str(ROOT))
    # the notebooks run in a separate Jupyter kernel, which needs `import utils` too
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.chdir(task_dir)
    import utils.checker

    status = utils.checker.check_code_task()
    return 0 if summarize(status) else 1


if __name__ == "__main__":
    sys.exit(main())
