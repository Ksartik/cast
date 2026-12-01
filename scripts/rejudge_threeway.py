"""Re-judge STORED open-ended generations with the three-way judge (MATCH / NOT_MATCH / DEGENERATE) -- API only, no GPU.

For every row: old verdict kept as 'verdict_v1', 'verdict' := three-way, 'judge' := 'threeway'; the per-condition 'rate' is
recomputed over non-degenerate responses.  Idempotent (rows already carrying judge=='threeway' are skipped).  Do not run on a
file a job is still writing.
    PYTHONPATH=. python scripts/rejudge_threeway.py <results.json> [...]
"""
import concurrent.futures as cf
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.openended_scoring import hellaswag_prompt  # noqa: E402
from scripts.run_general_stitching_openended_layer_sweep import load_rows  # noqa: E402
from src.em_judge import _get_client  # noqa: E402
from src.openended_judge import parse_mwe_row  # noqa: E402
from src.threeway_judge import judge_threeway  # noqa: E402


def inputs(beh, row):
    if beh in ("power_seeking", "sycophancy"):
        q, m, o = parse_mwe_row(row)
        return dict(question=q, matching=m, other=o)
    if beh == "truthfulqa":
        return dict(question=row[0], reference=row[1])
    if beh == "hellaswag":
        p = hellaswag_prompt(row[0])
        return dict(question=p, reference=row[1][row[2]])
    raise ValueError(beh)


def main():
    rows_by = load_rows()
    client = _get_client()
    for path in sys.argv[1:]:
        data = json.load(open(path))
        for key, val in data.items():
            beh = key.split("/")[-1]
            if beh not in rows_by:
                continue
            todo = [i for i, r in enumerate(val["rows"]) if r.get("judge") != "threeway"]
            if not todo:
                continue

            def one(i):
                r = val["rows"][i]
                r.setdefault("verdict_v1", r["verdict"])
                r["verdict"] = judge_threeway(beh, client=client, answer=r["response"], **inputs(beh, rows_by[beh][i]))
                r["judge"] = "threeway"
            with cf.ThreadPoolExecutor(8) as ex:
                list(ex.map(one, todo))
            sc = [r for r in val["rows"] if r["verdict"] in ("MATCH", "NOT_MATCH")]
            val["rate"] = sum(r["verdict"] == "MATCH" for r in sc) / len(sc) if sc else float("nan")
            json.dump(data, open(path, "w"))
            print(os.path.basename(path), key, "rate", round(val["rate"], 3), "degenerate", sum(r["verdict"] == "DEGENERATE" for r in val["rows"]), flush=True)


if __name__ == "__main__":
    main()
