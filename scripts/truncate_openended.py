"""Re-express stored open-ended results at a shorter generation length WITHOUT the GPU.

Generation is greedy, so a 75-token generation is exactly the first 75 tokens of the 150-token one.  Cut every stored
response to its first N tokens (pair's tokenizer), re-run the LLM judge on the truncated text, and write a parallel
file (`*_{N}tok_results.json`) with the same structure.  Used so the unstitched aligned/base baselines (generated at 150
tokens) are comparable with sweeps generated at 75.
    PYTHONPATH=. python scripts/truncate_openended.py 75 gapscan qwen2.5-7b [pair ...]
"""
import concurrent.futures as cf
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer  # noqa: E402

from scripts.openended_scoring import open_ended_rate  # noqa: E402
from scripts.run_general_stitching_openended_layer_sweep import load_rows  # noqa: E402
from scripts.run_general_stitching_layer_sweep import PAIRS  # noqa: E402
from src.em_judge import _get_client  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    n_tok, kind, pairs = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    rows_by_beh = load_rows()
    client = _get_client()
    for pair in pairs:
        tok = AutoTokenizer.from_pretrained(PAIRS[pair]["ft"])
        src = os.path.join(HERE, f"general_stitching_openended_{'gapscan' if kind == 'gapscan' else 'layer_sweep'}_{pair}_results.json")
        dst = src.replace("_results.json", f"_{n_tok}tok_results.json")
        data = json.load(open(src))
        out = json.load(open(dst)) if os.path.exists(dst) else {}
        for key, val in data.items():
            beh = key.split("/")[-1]
            if key in out or beh not in rows_by_beh:
                continue
            resp = [tok.decode(tok(r["response"], add_special_tokens=False)["input_ids"][:n_tok], skip_special_tokens=True) for r in val["rows"]]
            it = iter(resp)
            rate, rows_out = open_ended_rate(lambda prompt_text: next(it), beh, rows_by_beh[beh], judge_client=client)
            out[key] = {"rate": rate, "rows": rows_out}
            json.dump(out, open(dst, "w"))
            print(pair, key, f"{val['rate']:.3f} -> {rate:.3f}", flush=True)


if __name__ == "__main__":
    main()
