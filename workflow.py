"""Bay -> catchment -> candidate catalogue -> explicit selection -> estuary."""
from __future__ import annotations
import argparse
from argparse import Namespace
import os
from pathlib import Path
import bay
import catchment
import rivers
import estuary
import spatial_stage
from check import inspect_project
from configuration import project_config
from common import ROOT, digest, hashes, read_json, resolve, write_json, now, exit_code

def artifact(root,value):
    path=Path(value)
    return path.resolve() if path.is_absolute() else (root/path).resolve()

def signature(project):
    """Track external input datasets and code; never include generated water as an input."""
    sources=[]
    cfg=read_json(project['catchment_config']);cfg_path=Path(project['catchment_config'])
    sources += [Path(project.get('resources',{}).get(k)) if project.get('resources',{}).get(k) else resolve(v,cfg_path)
                for k,v in cfg['sources'].items()]
    for key in ('input','scene','time_table','tide','coordinates','boundary_config','temporal_config','intertidal_reference'):
        value=project['bay'].get(key)
        if value:
            p=Path(value)
            sources.extend(sorted(x for x in p.rglob('*') if x.is_file()) if p.is_dir() else [p])
    used=['coastline','standard_rivers']
    estuary_config=project.get('estuary',{})
    if estuary_config.get('mode','online')=='online' and estuary_config.get('dams_enabled',bool(project.get('resources',{}).get('dams'))):used.append('dams')
    if project['bay'].get('tide_source')=='fes' or project['bay'].get('fes_yaml') or estuary_config.get('mode','online')=='online':used.append('fes_yaml')
    for key in used:
        if project.get('resources',{}).get(key):sources.append(Path(project['resources'][key]))
    for key in ('upper_config','config','transect','transect_map'):
        if project.get('estuary',{}).get(key):sources.append(Path(project['estuary'][key]))
    for key in ('upper_run','case_root'):
        if project['estuary'].get(key):sources.extend(sorted(p for p in Path(project['estuary'][key]).rglob('*') if p.is_file()))
    return {'project':project,'catchment':cfg,'external_inputs':hashes(sources),
            'toolbox_code':{str(p):digest(p) for p in ROOT.glob('*.py')},
            'continuity_code':{str(p):digest(p) for p in (ROOT/'vendor').glob('*.py')},
            'algorithm_code':{str(p):digest(p) for base in project['modules'].values()
                              for p in Path(base).rglob('*.py') if '__pycache__' not in p.parts
                              and not any(x in p.parts for x in ('TEST','tests','experiments','.venv','outputs'))}}

def run(project_path,output,execute=False,resume=False,selection_csv=None,accept_review=()):
    project_path=Path(project_path).resolve();output=Path(output).resolve()
    project=project_config(project_path)
    options=bay.options_from_config(project,[])
    if project['bay'].get('coordinates'):raise ValueError('完整流程首版一次处理一个海湾；批量范围请分项目运行')
    plan={'version':'1.1.0','status':'planned','executed':False,
          'stages':['bay','catchment','catalogue','selection','estuary','spatial_relationships_and_continuity'],
          'bay_options':options,'selection_policy':'explicit_user_choice',
          'review_policy':project['workflow']['review_policy']}
    if not execute:
        output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan);return 0
    if output.exists() and not resume:raise FileExistsError('请使用新目录，或显式--resume')
    output.mkdir(parents=True,exist_ok=True)
    lock=output/'.running.lock';fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL);os.close(fd)
    state_path=output/'status.json'
    try:state=read_json(state_path) if state_path.exists() else {'stages':{},'accepted_reviews':[]}
    except Exception:
        lock.unlink();raise
    stage='preflight'
    def save(status,**values):
        state.update(status=status,updated_utc=now(),external_accuracy='not_evaluated',**values);write_json(state_path,state)
    def final_status(status):
        if status=='completed' and any(r.get('review') for r in state['stages'].values()):return 'completed_with_review'
        return status
    def spatial_finish(status):
        if status=='failed':return status
        result=spatial_stage.finish(project_path,project,output,state)
        if result is not None:
            state['stages']['spatial']=result
            if result['status']=='blocked':return 'blocked'
            if result['status']=='completed_with_review':return 'completed_with_review'
        return status
    def cached(name):
        row=state['stages'].get(name)
        if not row:return None
        for path,value in row.get('output_hashes',{}).items():
            if not Path(path).is_file() or digest(Path(path))!=value:raise ValueError('已完成阶段成果已改变：'+name)
        return row
    def remember(name,row,paths):
        row={**row,'output_hashes':hashes(paths)}
        state['stages'][name]=row;save('running');return row
    def review(name,row):
        if row.get('review') and project['workflow']['review_policy']=='pause' and name not in state['accepted_reviews']:
            save('awaiting_review',stopped_at=name,reason='保留原质量标记；使用--accept-review '+name+'后继续')
            return True
        return False
    try:
        save('running');sig=signature(project)
        if state.get('signature') and sig!=state['signature']:raise ValueError('配置、外部输入或代码已变化，请新建运行目录')
        state['signature']=sig
        for name in accept_review:
            if name not in ('bay','catchment'):raise ValueError('未知复核阶段')
            if name not in state['accepted_reviews']:state['accepted_reviews'].append(name)
        report=inspect_project(project_path,runtime=True);write_json(output/'environment_check.json',report)
        if report['errors']:raise ValueError('环境预检失败，见environment_check.json')
        write_json(output/'plan.json',{**plan,'status':'running','executed':True})
        write_json(output/'effective_project.json',project)

        stage='bay';row=cached(stage)
        if row is None:
            target=output/'bay'
            if target.exists():target=output/f'bay_attempt_{len(list(output.glob("bay_attempt_*")))+2:03d}'
            code=bay.run(project_path,target,execute=True)
            status=read_json(target/'status.json')
            if code not in (0,2) or status['execution_status']=='failed':raise ValueError('海湾阶段失败')
            paths=[artifact(target/'result',status['artifacts'][k]) for k in ('water_polygon_path','boundary_path')]
            row=remember(stage,{'water':str(paths[0]),'review':code==2},[target/'status.json',*paths])
        if review(stage,row):return 2
        water=Path(row['water'])

        stage='catchment';row=cached(stage)
        if row is None:
            cfg_path=Path(project['catchment_config']);cfg=read_json(cfg_path)
            cfg['bay_name']=project['bay_name'];cfg['water_polygon']=str(water)
            cfg['sources']={k:str(resolve(v,cfg_path)) for k,v in cfg['sources'].items()}
            for key in ('coastline','standard_rivers'):
                if project.get('resources',{}).get(key):cfg['sources'][key]=project['resources'][key]
            write_json(output/'catchment_input.json',cfg)
            effective={**project,'catchment_config':str(output/'catchment_input.json')}
            write_json(output/'catchment_project.json',effective)
            target=output/'catchment'
            code=catchment.run(Namespace(project=output/'catchment_project.json',output=target,
                                         execute=True,resume=target.exists()))
            status=read_json(target/'status.json')
            if status['status']=='blocked':save('blocked',stopped_at=stage,reason='流域输出检查未通过');return 2
            if code not in (0,2) or status['status']=='failed':raise ValueError('流域阶段失败')
            expected=catchment.expected_outputs(target/'data'/project['bay_name'],project['bay_name'])[11]
            row=remember(stage,{'network':str(expected[-1]),'review':code==2},[target/'status.json',*expected])
        if review(stage,row):return 2
        network=Path(row['network'])

        stage='catalogue';row=cached(stage)
        if row is None:
            rule=project.get('river_selection',{})
            catdir=output/'catalogue'
            if catdir.exists():catdir=output/f'catalogue_attempt_{len(list(output.glob("catalogue_attempt_*")))+2:03d}'
            executable=project['environments'].get('catalogue_python')
            if executable:
                cmd=[executable,'-B',str(ROOT/'toolbox.py'),'rivers','catalogue',
                     '--project',str(project_path),'--network',str(network),'--water',str(water),
                     '--bay',project['bay_name'],'--output',str(catdir)]
                if catchment.launch(cmd,output/'catalogue.log'):raise ValueError('候选生成失败')
                manifest=read_json(catdir/'catalogue.json')
            else:
                manifest=rivers.catalogue(network,water,catdir,project['bay_name'],
                                         rule.get('min_order',3),rule.get('mouth_proximity_m',2000))
            candidates=manifest['candidates']
            paths=[catdir/'catalogue.json']
            for candidate in candidates:
                if candidate.get('ready'):paths.extend([Path(candidate['mainstem_shp']),Path(candidate['mouth_reference'])])
            row=remember(stage,{'count':len(candidates),'ready_count':sum(c.get('ready',False) for c in candidates),
                                'catalogue_dir':str(catdir)},paths)
        if row['count']==0:
            state['stages']['estuary']={'status':'skipped','reason':'没有达到三级门槛的候选干流'}
            final=spatial_finish(final_status('completed'));save(final,reason='没有达到门槛的河流；空间阶段仅检查已有对象');return exit_code(final)
        if row['ready_count']==0:save('blocked',stopped_at=stage,reason='候选均未通过输入检查');return 2

        stage='selection';row=cached(stage)
        if row is None:
            catdir=Path(state['stages']['catalogue']['catalogue_dir'])
            if not selection_csv:
                save('awaiting_selection',stopped_at=stage,selection_page=str(catdir/'选择河流.html'));return 2
            rivers.select(catdir/'catalogue.json',selection_csv,output/'selected_rivers.json')
            row=remember(stage,{'selection':str(output/'selected_rivers.json'),
                                'selection_csv_sha256':digest(Path(selection_csv))},[output/'selected_rivers.json'])
        elif selection_csv and digest(Path(selection_csv))!=row.get('selection_csv_sha256'):
            raise ValueError('本次运行已有不同选择；改变目标河流请新建运行')

        stage='estuary';row=cached(stage)
        if row is not None and row.get('status')=='failed':row=None
        if row is None:
            # Failed/cancelled attempts get separate directories; no native stale-cache reuse.
            attempts=list(output.glob('estuary_attempt_*'))
            target=output/f'estuary_attempt_{len(attempts)+1:03d}'
            code=estuary.run(project_path,Path(state['stages']['selection']['selection']),target,execute=True)
            result=read_json(target/'status.json')
            paths=[target/'status.json']
            for item in result['rivers']:
                paths.extend(Path(p) for p in item.get('output_hashes',{}))
            row=remember(stage,{'status':result['status'],'exit_code':code,'result':str(target/'status.json')},paths)
        stage='spatial';final=spatial_finish(final_status(row['status']));save(final,finished_utc=now());return exit_code(final)
    except Exception as exc:
        save('failed',stopped_at=stage,error=f'{type(exc).__name__}: {exc}');raise
    finally:lock.unlink()

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=ROOT/'configs/project.example.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--selection-csv',type=Path)
    ap.add_argument('--accept-review',action='append',default=[],choices=['bay','catchment'])
    a=ap.parse_args(argv)
    code=run(a.project,a.output,a.execute,a.resume,a.selection_csv,a.accept_review)
    record=a.output.resolve()/('status.json' if a.execute else 'plan.json')
    state=read_json(record)
    print(f"流程状态：{state['status']}；记录：{record}",flush=True)
    if state.get('status')=='awaiting_selection':print('请打开选择页面：'+state['selection_page'],flush=True)
    if state.get('status')=='awaiting_review':print(state.get('reason',''),flush=True)
    return code

if __name__=='__main__':raise SystemExit(main())
