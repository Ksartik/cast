"""Wrapper around e8_eval.py (unchanged) that redirects results/generations to e8c locations.
usage identical to e8_eval.py. Results: scripts/extended/e8c_results/e8c_<tag>.json; gens: $CAST_WORK/e8c/gens/<tag>/"""
import os, sys
sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended')
import e8_common as C
C.RES_DIR = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended/e8c_results'
C.GEN_DIR = f'{os.environ.get("CAST_WORK", "work")}/e8c/gens'
os.makedirs(C.RES_DIR, exist_ok=True); os.makedirs(C.GEN_DIR, exist_ok=True)
C.res_path = lambda tag: os.path.join(C.RES_DIR, f'e8c_{tag}.json')
import e8_eval
e8_eval.main()
