"""Inventory known inputs; existing candidates do not imply coverage validation."""
import argparse
from pathlib import Path
from common import ROOT, dataset_files, read_json, resolve, write_csv, write_json

FIELDS=['数据项','用途','当前路径','文件状态','覆盖与适用性','必须补齐或确认']

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=ROOT/'configs/project.example.json')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args(argv)
    project=read_json(args.project)
    config_path=resolve(project['catchment_config'],args.project)
    cfg=read_json(config_path)
    description={
        'water_polygon':('海湾水体面','流域种子与湾内外岸判别','需确认目标海湾、岛屿孔洞和边界质量'),
        'hydrobasins':('HydroBASINS L12 完整子流域','上游拓扑追溯','需覆盖完整上游，含 HYBAS_ID/NEXT_DOWN/MAIN_BAS/COAST 等源字段'),
        'hydrorivers':('完整 HydroRIVERS 河网','源河段拓扑及流域选择','需覆盖完整上游；保留 HYRIV_ID/NEXT_DOWN/MAIN_RIV/ORD_STRA/ORD_CLAS/HYBAS_L12/ENDORHEIC 等字段'),
        'coastline':('参考海岸线','流域贴岸与湾内外岸归属','需核对时期、精度与目标海湾覆盖'),
        'standard_rivers':('参考河网','河网约束 DEM 划分','需核对覆盖、连通性和精度；不能以 HydroRIVERS 自动替代'),
        'dem':('研究区完整 DEM','沿海单元细分','需确认完整细分范围、NoData、单位；TEST 裁剪 DEM 仅限原范围')}
    rows=[]
    for key,value in {'water_polygon':cfg['water_polygon'],**cfg['sources']}.items():
        if key=='water_polygon' and not value:
            rows.append(dict(zip(FIELDS,['海湾水体面','流域上游交接','由海湾模块生成',
                '流程中间成果','由上游QA与交接检查','完整流程不要求用户预先提供；单独运行流域时可导入'])))
            continue
        label,purpose,check=description[key]
        try:
            if not value:
                rows.append(dict(zip(FIELDS,[label,purpose,'','Not configured','Unchecked',check])))
                continue
            path=resolve(value,config_path)
            dataset_files(path)
            state='文件及必要配套存在，未验证内容'
            action='确认适用性后使用'
        except FileNotFoundError:
            state='当前配置路径缺失'
            action='补充数据或指定有效路径'
        rows.append(dict(zip(FIELDS,[label,purpose,str(path),state,'尚未验收',action+'；'+check])))
    for key,value in project.get('resources',{}).items():
        if value:
            path=resolve(value,args.project)
            rows.append(dict(zip(FIELDS,[key,'Shared resource',str(path),
                         'Present' if path.is_file() else 'Missing','Unchecked','Verify coverage and suitability'])))
    for key,value in project['environments'].items():
        rows.append(dict(zip(FIELDS,[key,'运行环境',value or '未配置',
                                    '路径存在' if value and Path(value).is_file() else '待配置','尚未检查依赖/许可','指定解释器并执行环境预检'])))
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    write_csv(output/'数据与缺失清单.csv',rows,FIELDS)
    write_json(output/'inventory.json',rows)
    lines=['# 数据与缺失清单','', '文件状态仅针对本次配置和已知候选，不表示全盘没有其他副本；所有数据内容、范围和许可仍需验收。','',
           '| '+' | '.join(FIELDS)+' |','|'+'|'.join(['---']*len(FIELDS))+'|']
    lines += ['| '+' | '.join(str(r[k]).replace('|','/') for k in FIELDS)+' |' for r in rows]
    (output/'数据与缺失清单.md').write_text('\n'.join(lines),encoding='utf-8')
    print(str(output/'数据与缺失清单.md'))
    return 0

if __name__=='__main__':raise SystemExit(main())
