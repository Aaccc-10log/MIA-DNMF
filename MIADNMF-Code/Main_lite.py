"""Compatibility entry point: use the existing V4 Stats implementation unchanged."""
import sys, runpy
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent
    if not (root/'Main_test.py').is_file():
        raise SystemExit('Place this file beside the original V4 Main_test.py')
    args = sys.argv[1:]
    fixed = {'--lambda_reg':'0','--lambda_diff':'0','--diffusion_type':'stats','--mode':'community'}
    for a in args:
        if a.split('=')[0] in fixed or a == '--joint':
            raise SystemExit('Lite fixes diffusion mode, detach and removed losses: '+a)
    sys.argv = [str(root/'Main_test.py'), *args, *[v for pair in fixed.items() for v in pair]]
    runpy.run_path(str(root/'Main_test.py'), run_name='__main__')
if __name__ == '__main__': main()
