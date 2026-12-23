"""Configured local/online bay adapter with strict input and output contracts."""
import argparse
import json
import math
from datetime import date
from pathlib import Path
from common import ROOT, now, process_quality, read_json, write_json, exit_code, verified_paths
from configuration import project_config
from catchment import launch

VALUE_OPTIONS={'input','scene','bbox','polygon','coordinates','bay_name','time_table','tide',
 'noaa_station','intertidal_reference','fes_yaml','fes_python','fes_point','datum',
 'temporal_config','boundary_config','reference','start','end','scale','cloud','cloud_probability',
 'mode','project','transport','direct_tile_grid','client_secrets','credentials'}
FLAGS={'auto_noaa_station','compare_reference','allow_approximate_tide','force','reuse_download','reuse_optimized_stack'}
SOURCES={'input','scene','bbox','polygon','coordinates'}

def options_from_config(project, explicit):
    values=dict(project.get('bay',{}))
    values.pop('input_mode',None)
    values.setdefault('bay_name',project.get('bay_name','自定义海湾'))
    i=0;override={}
    while i<len(explicit):
        token=explicit[i]
        if not token.startswith('--'):raise ValueError('未知海湾参数：'+token)
        raw,sep,value=token[2:].partition('=');key=raw.replace('-','_')
        if key in FLAGS:
            if sep:raise ValueError('布尔开关不能带值：'+token)
            override[key]=True
        elif key in VALUE_OPTIONS:
            if not sep:
                i+=1
                if i>=len(explicit):raise ValueError('参数缺少值：'+token)
                value=explicit[i]
            override[key]=value
        else:raise ValueError('不支持或由总入口管理的海湾参数：'+token)
        i+=1
    if SOURCES.intersection(override):
        for key in SOURCES:values.pop(key,None)
    values.update(override)
    sources=[k for k in SOURCES if values.get(k)]
    if len(sources)!=1:raise ValueError('海湾必须明确且只选择一种输入：input/scene/bbox/polygon/coordinates')
    if sources[0]=='input':
        upstream={'tide','noaa_station','auto_noaa_station','intertidal_reference','fes_yaml','fes_python','fes_point','time_table','tide_source'}
        if any(k in override for k in upstream):raise ValueError('已有合成input模式不再运行潮位合成；请使用scene或范围入口')
        for key in upstream:values.pop(key,None)
    online=bool({'bbox','polygon','coordinates'}.intersection(sources))
    if online and not values.get('project'):
        values['project']=project.get('gee',{}).get('project_id')
    if values.get('bbox'):
        raw=values['bbox']
        bbox=[float(v) for v in (raw if isinstance(raw,(list,tuple)) else raw.split(','))]
        if len(bbox)!=4 or not all(math.isfinite(v) for v in bbox) or not (-180<=bbox[0]<bbox[2]<=180 and -90<=bbox[1]<bbox[3]<=90):
            raise ValueError('bbox须为有效的最小经度,最小纬度,最大经度,最大纬度')
        values['bbox']=','.join(map(str,bbox))
    if values.get('polygon'):
        polygon=values['polygon'] if isinstance(values['polygon'],list) else json.loads(values['polygon'])
        if len(polygon)<3 or not all(len(p)==2 and -180<=p[0]<=180 and -90<=p[1]<=90 for p in polygon):
            raise ValueError('polygon须为至少三个有效经纬度顶点')
        values['polygon']=json.dumps(polygon)
    if values.get('tide_source')=='fes' and not values.get('fes_yaml'):
        values['fes_yaml']=project.get('resources',{}).get('fes_yaml')
    values.pop('tide_source',None)
    if values.get('fes_yaml') and not values.get('fes_python'):
        values['fes_python']=project.get('environments',{}).get('fes_python') or project.get('environments',{}).get('upper_python')
    if online:
        if not all(values.get(k) for k in ('start','end','project')):raise ValueError('在线海湾模式需要 start/end/project')
        if date.fromisoformat(values['start'])>=date.fromisoformat(values['end']):raise ValueError('结束日期必须晚于开始日期')
    if values.get('scale') is not None and int(values['scale'])<=0:raise ValueError('scale必须为正数')
    if sources[0]!='input':
        tides=[k for k in ('tide','noaa_station','auto_noaa_station','intertidal_reference','fes_yaml') if values.get(k)]
        if len(tides)>1:raise ValueError('只能选择一种海湾潮位来源')
        if not tides and not values.get('allow_approximate_tide'):raise ValueError('时序/在线模式需要明确潮位方案')
        if values.get('scene') and values.get('fes_yaml') and not values.get('fes_point'):
            raise ValueError('本地scene配合FES时需要 fes_point')
    unknown=set(values)-VALUE_OPTIONS-FLAGS
    if unknown:raise ValueError('未知海湾配置字段：'+','.join(sorted(unknown)))
    result=[]
    for key,value in values.items():
        if value is None or value is False or value=='':continue
        option='--'+key.replace('_','-')
        if key in FLAGS:result.append(option)
        else:result.extend([option,str(value)])
    return result

def run(project_path,output,explicit=(),execute=False):
    project=project_config(project_path)
    options=options_from_config(project,list(explicit))
    entry=Path(project['modules']['bay'])/'scripts/run_workflow.py'
    if not entry.is_file():raise FileNotFoundError(entry)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    python=project['environments'].get('bay_python')
    command=[python or '<BAY_PYTHON>','-B',str(entry),'--output',str(output/'result'),
             '--process-record','--report',*options]
    write_json(output/'plan.json',{'status':'planned','executed':False,'command':command,'created_utc':now()})
    if not execute:return 0
    try:
        if not python or not Path(python).is_file():raise ValueError('请配置 bay_python')
        write_json(output/'status.json',{'execution_status':'running','started_utc':now()})
        write_json(output/'plan.json',{'status':'running','executed':True,'command':command})
        code=launch(command,output/'bay.log')
        result_path=output/'result/workflow_result.json';result=read_json(result_path)
        artifacts=result.get('artifacts',{})
        paths=[artifacts[k] for k in ('water_polygon_path','boundary_path') if artifacts.get(k)]
        if result.get('status') in ('PASS','REVIEW') and len(paths)!=2:raise ValueError('缺少海湾必要成果路径')
        status=process_quality('bay',code,result.get('status'),paths,output/'result')
        if result.get('status')=='REVIEW':status['output_hashes']=verified_paths(paths,output/'result')
        status.update(native_record=str(result_path),artifacts=artifacts)
        write_json(output/'status.json',status)
        return exit_code(status['execution_status'])
    except Exception as exc:
        write_json(output/'status.json',{'execution_status':'failed','quality_status':'not_evaluated','error':str(exc)})
        raise

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=ROOT/'configs/project.example.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('options',nargs=argparse.REMAINDER)
    args=ap.parse_args(argv)
    options=args.options[1:] if args.options[:1]==['--'] else args.options
    return run(args.project,args.output,options,args.execute)

if __name__=='__main__':raise SystemExit(main())
