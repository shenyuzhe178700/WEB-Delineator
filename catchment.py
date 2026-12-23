"""Conservative serial orchestration of unchanged Step2--11."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
from common import ROOT, digest, hashes, now, quality, read_json, resolve, write_json
from configuration import project_config

DEPENDENCIES = {2:[],3:[2],4:[2,3],5:[4],6:[4],7:[4,5,6],
                8:[4,5,6,7],9:[3,4,6,8],10:[9],11:[3,4,9,10]}

def expected_outputs(root, bay):
    names = {2:[bay+'流域_初筛.shp',bay+'河网_初筛.shp'],
             3:[bay+'流域_初筛_修正.shp',bay+'河网_初筛_修正.shp'],
             4:['待细分沿海流域.shp'],5:['标准河网.shp'],6:[bay+'沿海DEM.tif'],
             7:[bay+'沿海流域划分.shp'],8:[bay+'沿海流域合并.shp'],
             9:[bay+'沿海流域合并_修正.shp'],10:[bay+'流域_筛选.shp'],
             11:[bay+'子流域_最终.shp',bay+'流域边界_最终.shp',
                 bay+'流域_干流流域_最终.shp',bay+'河网_最终.shp']}
    return {s:[root / f'Step{s}' / n for n in nn] for s,nn in names.items()}

def launch(command, log):
    with Path(log).open('w', encoding='utf-8') as stream:
        proc = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                errors='replace', env={**os.environ,'PYTHONIOENCODING':'utf-8'})
        for line in proc.stdout:
            print(line, end='', flush=True)
            stream.write(line)
            stream.flush()
        return proc.wait()

def build_plan(project_path, run):
    project = project_config(project_path)
    module = resolve(project['modules']['catchment'], project_path)
    cfg_path = resolve(project['catchment_config'], project_path)
    cfg = read_json(cfg_path)
    bay = cfg['bay_name']
    if not bay or any(c in bay for c in '<>:"/\\|?*') or bay in ('.','..') or bay.endswith((' ','.')):
        raise ValueError('bay_name 不是安全目录名')
    cfg['water_polygon'] = str(resolve(cfg['water_polygon'], cfg_path))
    cfg['sources'] = {k:str(resolve(v,cfg_path)) for k,v in cfg['sources'].items()}
    cfg['output_root'] = str(run / 'data')
    outputs = expected_outputs(run / 'data' / bay, bay)
    commands = []
    python = project['environments']['arcgis_python']
    for step in DEPENDENCIES:
        scripts = list((module / f'Step{step}').glob('*.py'))
        if len(scripts) != 1:
            raise ValueError(f'Step{step} 需要恰好一个入口，实际 {len(scripts)}')
        commands.append({'step':step,'dependencies':DEPENDENCIES[step],
                         'script':str(scripts[0]),'outputs':list(map(str,outputs[step]))})
    return cfg, {'status':'planned','executed':False,'module':str(module),
                 'python':python,'steps':commands,'created_utc':now(),
                 'empty_branch_policy':'step4_empty_preserve_step3_with_review'}

def no_coast_branch(run_dir,plan,state):
    check=run_dir/'Step4_check.json'
    if not check.is_file():return None
    data=read_json(check).get('datasets',{})
    if not data or not all(row.get('count')==0 for row in data.values()):return None
    outputs=list(map(Path,plan['steps'][-1]['outputs']))
    final=state['steps'].get('11',{})
    if final.get('status')=='completed' and final.get('output_hashes'):
        if hashes(outputs)!=final['output_hashes']:raise ValueError('无细分分支成果已变化')
    else:
        command=[plan['python'],'-B',ROOT/'gis_check.py','--config',run_dir/'catchment_config.json',
                 '--finalize-no-coast','--record',run_dir/'no_coast_branch.json']
        if launch(command,run_dir/'no_coast_branch.log'):raise RuntimeError('无沿海细分分支生成失败')
        state['steps']['11']={'status':'completed','branch':'no_coastal_refinement','output_hashes':hashes(outputs)}
    for step in range(5,11):state['steps'][str(step)]={'status':'skipped','reason':'Step4没有待细分单元'}
    state.update(status='completed_with_review',finished_utc=now(),artifacts=list(map(str,outputs)),
                 quality=quality('catchment','requires_review',evidence_issues=['保留Step3；未执行沿海替换及Step11孔洞补齐']))
    write_json(run_dir/'status.json',state)
    return 2

def run(args):
    project_path = args.project.resolve()
    run_dir = args.output.resolve()
    cfg, plan = build_plan(project_path, run_dir)
    if not args.execute:
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json(run_dir/'plan.json', plan)
        write_json(run_dir/'catchment_config.json', cfg)
        print(f'已生成计划，未计算：{run_dir}')
        return 0
    if run_dir.exists() and not args.resume:
        raise FileExistsError('输出目录已存在；请用新目录或显式 --resume')
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / '.running.lock'
    lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(lock_fd, str(os.getpid()).encode())
    os.close(lock_fd)
    try:
        state_path = run_dir/'status.json'
        state = read_json(state_path) if state_path.exists() else {'steps':{}}
        previous_signature = state.get('signature')
        state.update(status='running', started_utc=now())
        write_json(state_path,state)
        plan.update(status='running',executed=True)
        write_json(run_dir/'plan.json',plan)
        write_json(run_dir/'catchment_config.json',cfg)
        if not plan['python'] or not Path(plan['python']).is_file():
            raise ValueError('请在项目配置中指定已授权 ArcGIS Pro Python')
        check = [plan['python'],'-B',ROOT/'gis_check.py','--config',run_dir/'catchment_config.json',
                 '--record',run_dir/'preflight.json']
        if launch(check,run_dir/'preflight.log'):
            raise ValueError('流域输入或环境检查未通过，见 preflight.json')
        # Full hashes are deliberately conservative; large DEM hashing may take time.
        source_paths = [Path(cfg['water_polygon']), *map(Path,cfg['sources'].values())]
        code_paths = sorted(Path(plan['module']).glob('*.py'))
        code_paths += [Path(s['script']) for s in plan['steps']]
        signature = {'config':cfg,'sources':hashes(source_paths),'code':hashes(code_paths),
                     'runner':hashes([ROOT/'catchment.py',ROOT/'gis_check.py',ROOT/'common.py'])}
        if previous_signature is not None and signature != previous_signature:
            raise ValueError('输入、参数或代码已变化；请新建运行目录，禁止复用旧检查点')
        state['signature'] = signature
        write_json(state_path,state)
        for item in plan['steps']:
            step = item['step']
            key = str(step)
            previous = state['steps'].get(key,{})
            outputs = list(map(Path,item['outputs']))
            if previous.get('status') == 'completed':
                if hashes(outputs) != previous['output_hashes']:
                    raise ValueError(f'Step{step} 成果已改变或缺失，请新建运行目录')
                print(f'Step{step}：校验后复用', flush=True)
                if step==4:
                    branch=no_coast_branch(run_dir,plan,state)
                    if branch is not None:return branch
                continue
            if any(state['steps'].get(str(s),{}).get('status') != 'completed' for s in item['dependencies']):
                raise ValueError(f'Step{step} 上游未完成')
            state['steps'][key] = {'status':'running','started_utc':now()}
            write_json(state_path,state)
            command = [plan['python'],'-B',Path(plan['module'])/'run_step.py',str(step),
                       '--config',run_dir/'catchment_config.json']
            code = launch(command,run_dir/f'Step{step}.log')
            state['steps'][key]['exit_code'] = code
            if code:
                state['steps'][key]['status'] = 'failed'
                raise RuntimeError(f'Step{step} 执行失败，退出码 {code}')
            check = [plan['python'],'-B',ROOT/'gis_check.py','--outputs',*outputs,
                     '--record',run_dir/f'Step{step}_check.json']
            if step==4:check.append('--allow-empty')
            if launch(check,run_dir/f'Step{step}_check.log'):
                state['steps'][key]['status'] = 'requires_review'
                state.update(status='blocked',stopped_at=step,
                             quality={**quality('catchment','requires_review'),
                                      'execution_status':'blocked'})
                write_json(state_path,state)
                return 2
            state['steps'][key].update(status='completed',output_hashes=hashes(outputs),finished_utc=now())
            write_json(state_path,state)
            if step==4:
                branch=no_coast_branch(run_dir,plan,state)
                if branch is not None:return branch
        state.update(status='completed',finished_utc=now(),
                     quality=quality('catchment','completed',geometry_checked=True),
                     artifacts=plan['steps'][-1]['outputs'])
        write_json(state_path,state)
        return 0
    except Exception as exc:
        current = read_json(run_dir/'status.json') if (run_dir/'status.json').exists() else {}
        current.update(status='failed',error=f'{type(exc).__name__}: {exc}',
                       quality=quality('catchment','failed'))
        # Preserve running-stage diagnostics in local state if available.
        if 'state' in locals():
            current['steps'] = state.get('steps',{})
        write_json(run_dir/'status.json',current)
        raise
    finally:
        lock.unlink()

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=ROOT/'configs/project.example.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--execute',action='store_true',help='不加时只生成计划')
    ap.add_argument('--resume',action='store_true')
    return run(ap.parse_args(argv))

if __name__ == '__main__':
    raise SystemExit(main())
