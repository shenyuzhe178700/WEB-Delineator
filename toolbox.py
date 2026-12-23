"""Unified lightweight entry point. No GIS dependencies imported for --help."""
import argparse
import sys

def main():
    ap=argparse.ArgumentParser(description='WEB-Delineator 1.1.0')
    ap.add_argument('module',choices=['gui','workflow','check','inventory','catchment','rivers','estuary','bay','spatial'])
    if len(sys.argv)==1 or sys.argv[1] in ('-h','--help'):
        ap.print_help()
        return 0
    args=ap.parse_args(sys.argv[1:2])
    remaining=sys.argv[2:]
    module=__import__(args.module)
    return module.main(remaining)

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr)
        raise SystemExit(1)
