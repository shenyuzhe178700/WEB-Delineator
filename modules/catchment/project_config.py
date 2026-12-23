# -*- coding: utf-8 -*-
"""Portable input paths and isolated per-bay outputs; no water repair step."""
import json,os,re
from pathlib import Path
PACKAGE_ROOT=Path(__file__).resolve().parent
def load_config():
    path=Path(os.environ.get('BAY_WORKFLOW_CONFIG',str(PACKAGE_ROOT/'项目配置.json'))).resolve()
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    name=data['bay_name']
    if not name or name in ('.','..') or re.search(r'[<>:"/\\|?*]',name) or name.endswith((' ','.')):
        raise ValueError('bay_name须为安全的文件夹名称')
    def absolute(value):
        p=Path(value);return (path.parent/p).resolve() if not p.is_absolute() else p.resolve()
    output=absolute(data['output_root'])
    water=absolute(data['water_polygon'])
    sources={key:absolute(value) for key,value in data['sources'].items()}
    case=output/name
    for source in [water,*sources.values()]:
        if source==case or case in source.parents:raise ValueError('输入数据不得位于本湾输出目录内')
    return {'bay_name':name,'water_polygon':water,'sources':sources,'parameters':data['parameters'],'case_root':case,'config_path':path}
class Workflow:
    def __init__(self):
        self.data=load_config();self.bay_name=self.data['bay_name'];self.water=self.data['water_polygon']
        self.case_root=self.data['case_root'];self.sources=self.data['sources']
    def step_dir(self,number):
        if number not in range(2,12):raise ValueError('可执行步骤为Step2至Step11')
        p=self.case_root/f'Step{number}';p.mkdir(parents=True,exist_ok=True);return p
    def result(self,number,suffix):return self.case_root/f'Step{number}'/(self.bay_name+suffix)
