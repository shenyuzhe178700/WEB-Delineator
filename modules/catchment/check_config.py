# -*- coding: utf-8 -*-
"""Configuration, source schema and environment inspection only; no GIS outputs."""
import argparse,os,json,ast,sys
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config');ap.add_argument('--arcpy',action='store_true');args=ap.parse_args()
    if args.config:os.environ['BAY_WORKFLOW_CONFIG']=str(Path(args.config).resolve())
    from project_config import load_config
    data=load_config();root=Path(__file__).resolve().parent
    errors=[];report={'bay_name':data['bay_name'],'output':str(data['case_root']),'python_files':0,'sources':{},'errors':errors}
    for script in root.rglob('*.py'):
        ast.parse(script.read_text(encoding='utf-8'));report['python_files']+=1
    for key,path in {'water_polygon':data['water_polygon'],**data['sources']}.items():
        ok=path.is_file();report['sources'][key]={'path':str(path),'exists':ok}
        if not ok:errors.append('缺少源文件：'+key)
        if path.suffix.lower()=='.shp':
            for suffix in ('.shx','.dbf','.prj'):
                if not path.with_suffix(suffix).exists():errors.append('缺少配套文件：'+str(path.with_suffix(suffix)))
    if args.arcpy:
        import arcpy
        report['arcgis']=arcpy.GetInstallInfo().get('Version');report['spatial']=arcpy.CheckExtension('Spatial')
        required={'hydrobasins':['HYBAS_ID','NEXT_DOWN','MAIN_BAS','COAST'],'hydrorivers':['HYRIV_ID','NEXT_DOWN','HYBAS_L12','ENDORHEIC']}
        for key,names in required.items():
            if not data['sources'][key].is_file():continue
            fields={f.name.upper() for f in arcpy.ListFields(str(data['sources'][key]))}
            missing=set(names)-fields
            if missing:errors.append(key+'缺少字段：'+','.join(sorted(missing)))
        report['water_type']=arcpy.Describe(str(data['water_polygon'])).shapeType
        if report['water_type']!='Polygon':errors.append('water_polygon须为面')
        from workflow_parameters import load_parameters
        report['parameters']=load_parameters()
    print(json.dumps(report,ensure_ascii=True,indent=2));return 1 if errors else 0
if __name__=='__main__':raise SystemExit(main())
