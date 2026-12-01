"""E8d capability (MMLU/IFEval) via e8c_cap logic for one e8d adapter. usage: e8d_cap.py FAM TAG
Seeds output with the existing 'untrained' entry so it is not recomputed."""
import sys, os, json
sys.path.insert(0, f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended')
fam, tag = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], '--family', fam, '--tags', tag]
import e8c_cap as C
D = f'{os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))}/scripts/extended'
C.FAM[fam] = (C.FAM[fam][0], [f'{os.environ.get("CAST_WORK", "work")}/e8d/{fam}/adapters'])
C.EXTRA[fam] = {}
outp = f'{D}/e8d_results/{fam}/e8d_cap_{tag}.json'
if not os.path.exists(outp):
    u = json.load(open(f'{D}/e8c_results/e8c_cap_{fam}.json'))['untrained']
    json.dump({'untrained': u}, open(outp, 'w'))
sys.argv += ['--out', outp]
C.main()
