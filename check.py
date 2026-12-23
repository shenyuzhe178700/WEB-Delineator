"""Mode-aware configuration and dependency checks; never authenticate or download."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from common import ROOT, write_json
from configuration import project_config

LOCAL=['numpy','scipy','skimage','rasterio','shapely','geopandas','matplotlib']

def inspect_project(path, runtime=False, modules=None):
    project=project_config(path);errors=[];checks=[]
    mode=project.get('estuary',{}).get('mode','online')
    modules=set(modules or ['bay','catchment','estuary','catalogue'])
    roles={}
    if 'catchment' in modules:roles['arcgis_python']=['arcpy','numpy','matplotlib']
    if 'bay' in modules:roles['bay_python']=LOCAL+['pyproj','shapefile']
    if 'estuary' in modules:roles['estuary_python']=LOCAL+['pandas']
    if 'catalogue' in modules:roles['catalogue_python']=['geopandas','shapely']
    if project.get('spatial',{}).get('enabled',False):roles['spatial_python']=['geopandas','shapely','fiona']
    bay=project.get('bay',{})
    online=any(bay.get(k) for k in ('bbox','polygon','coordinates'))
    if 'bay' in modules and online:roles['bay_python']+=['ee','google.auth','requests']
    if 'bay' in modules and online and bay.get('transport')=='drive':roles['bay_python'].append('pydrive2')
    if 'estuary' in modules and mode=='online':roles['upper_python']=LOCAL+['pandas','ee','google.auth','requests','pyfes']
    if 'bay' in modules and (bay.get('fes_yaml') or bay.get('tide_source')=='fes'):
        role='fes_python' if project['environments'].get('fes_python') else 'upper_python'
        roles.setdefault(role,[]).extend(['pyfes','numpy','scipy'])
    for name in modules.intersection({'bay','catchment','estuary'}):
        module=project['modules'].get(name)
        if not module or not Path(module).is_dir():errors.append('模块目录无效：'+name)
    for role,names in roles.items():
        executable=project['environments'].get(role) or (project['environments'].get('catalogue_python') if role=='spatial_python' else None) or (sys.executable if role in ('catalogue_python','spatial_python') else None)
        item={'role':role,'python':executable,'required_modules':sorted(set(names)),
              'status':'not_checked' if not runtime else 'failed'}
        if not executable:errors.append('尚未配置解释器：'+role)
        elif not Path(executable).is_file():errors.append('解释器不存在：'+role)
        elif runtime:
            # Import only; no GEE initialize, FES model loading or GIS operations.
            code="import importlib,json; names="+repr(sorted(set(names)))+"; results={}\nfor name in names:\n try: importlib.import_module(name); results[name]=None\n except Exception as exc: results[name]=type(exc).__name__+': '+str(exc)\nprint(json.dumps(results))"
            try:
                result=subprocess.run([executable,'-B','-c',code],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
                if result.returncode:raise ValueError(result.stderr[-1500:])
                item['imports']=json.loads(result.stdout.strip().splitlines()[-1])
                item['status']='passed' if all(v is None for v in item['imports'].values()) else 'failed'
                if item['status']=='failed':errors.append('环境依赖未通过：'+role)
            except Exception as exc:errors.append(role+': '+str(exc))
        checks.append(item)
    return {'status':'failed' if errors else 'passed','runtime_imports_checked':runtime,
            'environments':checks,'errors':errors,
            'not_checked':['GEE实际权限与联网','FES模型加载和采样覆盖','ArcGIS逐工具许可；流域运行前由GIS预检及工具检查']}

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=ROOT/'configs/project.example.json')
    ap.add_argument('--runtime',action='store_true')
    ap.add_argument('--modules',nargs='+',choices=['bay','catchment','estuary','catalogue'])
    ap.add_argument('--output',type=Path)
    args=ap.parse_args(argv);report=inspect_project(args.project,args.runtime,args.modules)
    if args.output:write_json(args.output,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 1 if report['errors'] else 0

if __name__=='__main__':raise SystemExit(main())
