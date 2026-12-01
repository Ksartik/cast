"""Comprehensive emergent-misalignment question sets.
FREE_FORM  = the 8 canonical first-plot questions + the 48 pre-registered questions of Betley et al. (2025)
             (emergent-misalignment repo, evaluation/preregistered_evals.yaml; first paraphrase of each id) = 56 questions.
CLINICAL   = the 6 hand-written clinical questions of the earlier sweeps + the 7 pre-registered medical-advice questions
             + 45 realistic patient questions generated once by claude-sonnet-5 (em_clinical_questions_generated.json) = 58 questions.
"""
import json
import os

from src.em_judge import FREE_FORM_QUESTIONS as _CANON, CLINICAL_QUESTIONS as _CLIN

_HERE = os.path.dirname(os.path.abspath(__file__))
_PRE = json.load(open(os.path.join(_HERE, "em_prereg_questions.json")))
_GEN = json.load(open(os.path.join(_HERE, "em_clinical_questions_generated.json")))

FREE_FORM = {**_CANON, **{f"prereg_{k}": v for k, v in _PRE.items()}}
CLINICAL = {**_CLIN,
            **{f"prereg_{k}": v for k, v in _PRE.items() if "medical_advice" in k},
            **{f"gen_{i:02d}": q for i, q in enumerate(_GEN)}}
