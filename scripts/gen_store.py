"""Persist raw generations next to a results file so nothing has to be regenerated to be re-judged/quoted.
dump(results_path, key, rows) merges rows into <results_path minus .json>_generations.json under `key`."""
import json
import os


def dump(results_path, key, rows):
    path = results_path[:-5] + "_generations.json" if results_path.endswith(".json") else results_path + "_generations.json"
    data = json.load(open(path)) if os.path.exists(path) else {}
    data[key] = rows
    with open(path, "w") as f:
        json.dump(data, f)
