"""Thin CLI shared by the task-specific training entry points."""
import argparse
from .baseline_config import ROOT, MODELS, CLASSIFIERS, load_config


def main(group=None):
    choices = CLASSIFIERS if group == 'classification' else MODELS[:3] if group == 'detection' else MODELS
    p = argparse.ArgumentParser(description='Coconut Baseline V1: six paper-inspired models, 768 square')
    p.add_argument('--config', default=ROOT/'configs/baseline/v1_768.yaml')
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--model', choices=choices)
    selection.add_argument('--all', action='store_true', help='Train all models in this task')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    p.add_argument('--allow-cpu', action='store_true')
    a=p.parse_args()
    c=load_config(a.config)
    from .baseline_experiment import run
    if a.preflight and not a.model:
        if group:
            a.model=choices[0]
        run(a,c)
        return
    if not a.model and not a.all:
        p.error('Choose --model NAME or --all (or --preflight)')
    if a.smoke and a.all:
        p.error('Use --smoke with one model; YOLOv5 requires one-epoch training')
    for model in choices if a.all else (a.model,):
        a.model=model
        run(a,c)
