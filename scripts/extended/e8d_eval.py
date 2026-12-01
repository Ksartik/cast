"""E8d eval wrapper: runs e8_eval (l2) / e8b_eval (l3) unchanged, but redirects results and generations to e8d dirs.
usage: e8d_eval.py --family l2|l3 <same args as e8_eval.py>"""
import sys, os
sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended')
fam = sys.argv[sys.argv.index('--family') + 1]
i = sys.argv.index('--family'); del sys.argv[i:i + 2]
import importlib
C = importlib.import_module('e8_common' if fam == 'l2' else 'e8b_common')
E = importlib.import_module('e8_eval' if fam == 'l2' else 'e8b_eval')
C.RES_DIR = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended/e8d_results/{fam}'
C.GEN_DIR = f'{os.environ.get("CAST_WORK", "work")}/e8d/{fam}/gens'
os.makedirs(C.RES_DIR, exist_ok=True); os.makedirs(C.GEN_DIR, exist_ok=True)
E.main()
