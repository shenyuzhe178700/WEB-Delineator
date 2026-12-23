"""A3B2T3 adapter: online/prepared inputs, explicit dams, verified outputs."""
from __future__ import annotations
import argparse
from pathlib import Path
from common import ROOT, exact_id, hashes, now, read_json, write_json, process_quality, aggregate, exit_code
from configuration import project_config
from catchment import launch

FINAL_LAYERS=('estuary_extent','river_water','axis','banks','lower_boundary',
              'upper_boundary_point','upper_boundary_transect','tidal_mainstem','tidal_roi')

def final_paths(output):
    summary=read_json(output/'summary.json')
    if not isinstance(summary,list) or not summary:raise ValueError('河口完成状态缺少非空summary.json')
    paths=[output/'summary.json'];completed=0
    for row in summary:
        if row.get('status')!='completed':continue
        rid=str(exact_id(row['river_id']))
        if int(rid)<=0:raise ValueError('非法河流编号')
        folder=output/'results'/rid
        paths.extend(folder/(n+'.shp') for n in FINAL_LAYERS)
        paths.append(folder/'result.json');completed+=1
    if completed!=len(summary):raise ValueError('顶层completed与逐河summary状态不一致')
    return paths

def build_plan(project_path,selection_path,output,upper_config=None):
    project=project_config(project_path)
    config=project.get('estuary',{});mode=config.get('mode','online')
    entry=Path(project['modules']['estuary'])/'run_pipeline.py'
    if not entry.is_file():raise FileNotFoundError(entry)
    env=project['environments'];jobs=[]
    upper=Path(upper_config or config.get('upper_config','')).resolve() if upper_config or config.get('upper_config') else None
    def base(target):
        cmd=[env.get('estuary_python') or '<ESTUARY_PYTHON>','-B',str(entry),'--output',str(target)]
        if config.get('config'):cmd+=['--config',config['config']]
        return cmd
    if mode=='online':
        if not selection_path:raise ValueError('在线河口模式需要用户确认的选择清单')
        selected=read_json(selection_path);rows=selected.get('rivers',[])
        if not rows:raise ValueError('选择清单为空')
        if upper is None:raise ValueError('缺少TWR upper_config')
        seen=set()
        for row in rows:
            rid=str(exact_id(row['river_id']))
            if int(rid)<=0 or rid in seen:raise ValueError('河流编号无效或重复')
            seen.add(rid)
            if not all(row.get(k) is True for k in ('selected','mouth_confirmed','ready')):raise ValueError('河流未明确确认：'+rid)
            if hashes([Path(row['mainstem_shp']),Path(row['mouth_reference'])])!=row['input_hashes']:raise ValueError('候选输入已变化：'+rid)
            target=output/'rivers'/rid
            cmd=base(target)+['--source',row['mainstem_shp'],'--river-id',rid,
                '--upper-python',env.get('upper_python') or '<UPPER_PYTHON>','--upper-config',str(upper),
                '--upper-options','--bay',selected['bay_name'],'--river-order',str(row['river_order']),
                '--mouth-reference',row['mouth_reference']]
            dams=config.get('dams_enabled',bool(project.get('resources',{}).get('dams')))
            if not isinstance(dams,bool):raise ValueError('dams_enabled必须是布尔值')
            if dams:
                dam=config.get('dam_shp') or project.get('resources',{}).get('dams')
                if not dam:raise ValueError('启用闸坝时需要我们提供的库存路径')
                cmd+=['--dam-shp',dam]
            else:cmd+=['--no-dams']
            jobs.append({'river_id':rid,'command':cmd,'output':str(target),'input_hashes':row['input_hashes']})
    elif mode in ('upper_run','case_root'):
        source=config.get(mode)
        if not source:raise ValueError('本地模式缺少 '+mode)
        selected=read_json(selection_path).get('rivers',[]) if selection_path else []
        if selection_path and not selected:raise ValueError('选择清单为空')
        if mode=='upper_run' and len(selected)>1:raise ValueError('单个upper_run只能对应一条所选河流')
        for row in selected or [{'river_id':config.get('river_id') or 'prepared'}]:
            if selection_path and not all(row.get(k) is True for k in ('selected','mouth_confirmed','ready')):
                raise ValueError('所选输入未确认')
            rid=str(exact_id(row['river_id'])) if row['river_id']!='prepared' else 'prepared'
            if rid!='prepared' and int(rid)<=0:raise ValueError('非法编号')
            target=output/rid;cmd=base(target)+['--'+mode.replace('_','-'),source]
            if rid!='prepared':cmd+=['--river-id',rid]
            for key in ('transect','transect_map'):
                if config.get(key):cmd+=['--'+key.replace('_','-'),str(config[key])]
            jobs.append({'river_id':rid,'command':cmd,'output':str(target)})
    else:raise ValueError('河口mode只能为online/upper_run/case_root')
    return {'version':'0.2.0','status':'planned','executed':False,'created_utc':now(),
            'mode':mode,'selection':str(Path(selection_path).resolve()) if selection_path else None,
            'upper_config':str(upper) if upper else None,'jobs':jobs}

def run(project_path,selection_path,output,upper_config=None,execute=False):
    output=Path(output).resolve();plan=build_plan(project_path,selection_path,output,upper_config)
    output.mkdir(parents=True,exist_ok=False);write_json(output/'plan.json',plan)
    if not execute:return 0
    project=project_config(project_path);env=project['environments'];cfg=project['estuary']
    status={'status':'running','rivers':[],'started_utc':now()};write_json(output/'status.json',status)
    try:
        keys=['estuary_python']+(['upper_python'] if plan['mode']=='online' else [])
        for key in keys:
            if not env.get(key) or not Path(env[key]).is_file():raise ValueError('缺少解释器：'+key)
        if cfg.get('config'):read_json(cfg['config'])
        if plan['mode']=='online':
            upper=read_json(plan['upper_config'])
            if not upper.get('gee',{}).get('project_id') and project.get('gee',{}).get('project_id'):
                upper.setdefault('gee',{})['project_id']=project['gee']['project_id']
            if not upper.get('gee',{}).get('project_id'):raise ValueError('请配置GEE project_id')
            fes=upper.get('fes2022b',{})
            if fes.get('fes_yaml'):
                from common import resolve
                fes['fes_yaml']=str(resolve(fes['fes_yaml'],plan['upper_config']))
            if not fes.get('fes_yaml') and project.get('resources',{}).get('fes_yaml'):
                fes['fes_yaml']=project['resources']['fes_yaml'];upper['fes2022b']=fes
            if not fes.get('fes_yaml') or not Path(fes['fes_yaml']).is_file():raise ValueError('需要有效FES配置')
            write_json(output/'effective_upper_config.json',upper)
            for job in plan['jobs']:
                cmd=job['command'];cmd[cmd.index('--upper-config')+1]=str(output/'effective_upper_config.json')
                if '--dam-shp' in cmd:
                    from common import dataset_files
                    dataset_files(cmd[cmd.index('--dam-shp')+1])
        write_json(output/'plan.json',{**plan,'executed':True,'status':'running'})
        for job in plan['jobs']:
            rid=job['river_id'];target=Path(job['output'])
            try:
                code=launch(job['command'],output/f'river_{rid}.log')
                record=read_json(target/'pipeline_status.json');native=record.get('status')
                paths=final_paths(target) if native=='completed' else []
                assessment=process_quality('estuary',code,native,paths,target)
                item={'river_id':rid,'exit_code':code,**assessment,'native_record':str(target/'pipeline_status.json')}
            except Exception as exc:
                item={'river_id':rid,'execution_status':'failed','quality_status':'not_evaluated','external_accuracy':'not_evaluated','error':str(exc)}
            status['rivers'].append(item);write_json(output/'status.json',status)
        status['status']=aggregate(r['execution_status'] for r in status['rivers'])
        status['finished_utc']=now();write_json(output/'status.json',status)
        return exit_code(status['status'])
    except Exception as exc:
        status.update(status='failed',error=str(exc));write_json(output/'status.json',status);raise

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=ROOT/'configs/project.example.json')
    ap.add_argument('--selection',type=Path)
    ap.add_argument('--upper-config',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args(argv)
    return run(args.project,args.selection,args.output,args.upper_config,args.execute)

if __name__=='__main__':raise SystemExit(main())
