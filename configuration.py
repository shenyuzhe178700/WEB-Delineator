"""Normalize paths without importing GIS dependencies or accessing credentials."""
from pathlib import Path
from common import read_json, resolve

def project_config(path):
    path=Path(path).resolve()
    project=read_json(path)
    project['modules']={k:str(resolve(v,path)) for k,v in project.get('modules',{}).items()}
    project['environments']={k:str(resolve(v,path)) if v else None for k,v in project.get('environments',{}).items()}
    if project.get('catchment_config'):
        project['catchment_config']=str(resolve(project['catchment_config'],path))
    for section,fields in {
        'resources':['dams','coastline','standard_rivers','fes_yaml'],
        'bay':['input','scene','coordinates','time_table','tide','intertidal_reference','fes_yaml',
               'fes_python','temporal_config','boundary_config','reference','client_secrets','credentials'],
        'estuary':['upper_config','config','case_root','upper_run','transect','transect_map','dam_shp']
    }.items():
        values=project.get(section,{})
        if not isinstance(values,dict):raise ValueError(section+' 必须是对象')
        for key in fields:
            if values.get(key):values[key]=str(resolve(values[key],path))
        project[section]=values
    workflow=project.setdefault('workflow',{})
    policy=workflow.setdefault('review_policy','pause')
    if policy not in ('pause','continue'):raise ValueError('review_policy 只能是 pause/continue')
    rule=project.get('river_selection',{})
    if rule.get('order_field','ORD_STRA')!='ORD_STRA' or rule.get('min_order',3)<3:
        raise ValueError('仅支持 ORD_STRA 且最低门槛不得低于三级')
    return project
