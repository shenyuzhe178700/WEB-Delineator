# -*- coding: utf-8 -*-
"""Run exactly one step using the current ArcGIS Pro Python environment."""
import argparse,os,subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('step',type=int,choices=range(2,12));ap.add_argument('--config');args=ap.parse_args()
    if args.config:os.environ['BAY_WORKFLOW_CONFIG']=str(Path(args.config).resolve())
    from project_config import Workflow
    cfg=Workflow();folder=cfg.step_dir(args.step)
    script=next((ROOT/f'Step{args.step}').glob('*.py'))
    config_record=json.loads(cfg.data['config_path'].read_text(encoding='utf-8-sig'))
    (folder/'本次运行配置.json').write_text(json.dumps(config_record,ensure_ascii=False,indent=2),encoding='utf-8')
    with (folder/'运行日志.txt').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen([sys.executable,'-B',str(script)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf-8'})
        for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        code=proc.wait()
    (folder/'运行状态.json').write_text(json.dumps({'step':args.step,'exit_code':code,'status':'success' if code==0 else 'failed'},ensure_ascii=False,indent=2),encoding='utf-8')
    raise SystemExit(code)
if __name__=='__main__':main()
