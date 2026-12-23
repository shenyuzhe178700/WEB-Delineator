"""Executed in ArcGIS Pro Python; does not execute catchment algorithms."""
import argparse
import json
from pathlib import Path
from common import dataset_files, read_json, write_json

def finalize_no_coast(config, record):
    """Explicit passthrough branch; retain Step3 units without inventing coastal units."""
    import arcpy
    cfg=read_json(config);bay=cfg['bay_name'];base=Path(cfg['output_root'])/bay
    source=base/'Step3'/(bay+'流域_初筛_修正.shp')
    folder=base/'Step11';folder.mkdir(parents=True,exist_ok=True)
    sub=folder/(bay+'子流域_最终.shp');boundary=folder/(bay+'流域边界_最终.shp')
    main=folder/(bay+'流域_干流流域_最终.shp');rivers=folder/(bay+'河网_最终.shp')
    if int(arcpy.management.GetCount(str(base/'Step4'/'待细分沿海流域.shp'))[0])!=0:
        raise ValueError('无细分分支只能用于Step4确认为空的情况')
    fields=['HYBAS_ID','NEXT_DOWN','MAIN_BAS','NEXT_SINK','COAST','ENDO']
    known={int(r[0]):dict(zip(fields,r)) for r in arcpy.da.SearchCursor(cfg['sources']['hydrobasins'],fields)}
    def group(a):
        if int(a['COAST']) or int(a['ENDO']):return int(a['MAIN_BAS']),'COAST'
        seen=set();cur=int(a['HYBAS_ID'])
        while True:
            if cur in seen or cur not in known:raise ValueError('源流域拓扑不完整或循环')
            seen.add(cur);row=known[cur]
            if int(row['COAST']) or int(row['ENDO']):raise ValueError('普通流域拓扑进入沿海/内流源组')
            down=int(row['NEXT_DOWN'])
            if not down:break
            cur=down
        if cur!=int(a['MAIN_BAS']) or cur!=int(a['NEXT_SINK']):raise ValueError('出口分组不一致')
        return cur,'HYDRO'
    with arcpy.EnvManager(overwriteOutput=True):
        arcpy.management.CopyFeatures(str(source),str(sub))
        for name,kind in [('UNIT_ID','LONG'),('OUTLET_ID','DOUBLE'),('GROUP_TYP','TEXT'),('FILL_KM2','DOUBLE')]:
            if name not in {f.name for f in arcpy.ListFields(str(sub))}:arcpy.management.AddField(str(sub),name,kind)
        cursor_fields=fields+['UNIT_ID','OUTLET_ID','GROUP_TYP','FILL_KM2']
        with arcpy.da.UpdateCursor(str(sub),cursor_fields) as cursor:
            for index,row in enumerate(cursor,1):
                outlet,kind=group(dict(zip(fields,row[:len(fields)])))
                row[len(fields):]=[index,outlet,kind,0.0];cursor.updateRow(row)
        arcpy.management.Dissolve(str(sub),str(boundary))
        arcpy.management.Dissolve(str(sub),str(main),['OUTLET_ID','GROUP_TYP'])
        layer='no_coast_river_selection'
        arcpy.management.MakeFeatureLayer(cfg['sources']['hydrorivers'],layer)
        try:
            arcpy.management.SelectLayerByLocation(layer,'INTERSECT',str(boundary))
            arcpy.management.CopyFeatures(layer,str(rivers))
        finally:arcpy.management.Delete(layer)
        for index,path in enumerate((sub,boundary,main,rivers)):
            check=f'in_memory/no_coast_check_{index}'
            try:
                arcpy.management.CheckGeometry(str(path),check)
                if int(arcpy.management.GetCount(check)[0]):raise ValueError('无细分分支输出几何检查失败')
            finally:
                if arcpy.Exists(check):arcpy.management.Delete(check)
    write_json(record,{'branch':'no_coastal_refinement','outputs':list(map(str,(sub,boundary,main,rivers))),
        'quality_status':'review_required','reason':'保留Step3分区及源出口分组；未执行Step11沿海替换与孔洞补齐，不声称与标准分支几何等价'})
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path)
    ap.add_argument('--outputs', nargs='*', type=Path)
    ap.add_argument('--record', type=Path, required=True)
    ap.add_argument('--allow-empty',action='store_true')
    ap.add_argument('--finalize-no-coast',action='store_true')
    args = ap.parse_args()
    if args.finalize_no_coast:return finalize_no_coast(args.config,args.record)
    import arcpy
    report = {'errors': [], 'datasets': {}, 'arcgis': arcpy.GetInstallInfo().get('Version')}
    if args.config:
        cfg = read_json(args.config)
        paths = {'water_polygon': cfg['water_polygon'], **cfg['sources']}
        report['spatial_license'] = arcpy.CheckExtension('Spatial')
        if report['spatial_license'] not in ('Available','CheckedOut'):
            report['errors'].append('Spatial Analyst 许可不可用')
        required = {'hydrobasins': ['HYBAS_ID','NEXT_DOWN','MAIN_BAS','NEXT_SINK','COAST','ENDO'],
                    'hydrorivers': ['HYRIV_ID','NEXT_DOWN','HYBAS_L12','ENDORHEIC']}
    else:
        paths = {str(p): str(p) for p in args.outputs or []}
        required = {}
    for key, value in paths.items():
        try:
            dataset_files(value)
            desc = arcpy.Describe(value)
            if desc.spatialReference.name == 'Unknown':
                raise ValueError('坐标系未知')
            info = {'crs': desc.spatialReference.name}
            if Path(value).suffix.lower() == '.shp':
                info['count'] = int(arcpy.management.GetCount(value)[0])
                if info['count'] == 0 and not args.allow_empty:
                    # Empty branches need domain-specific handling, never fake completion.
                    raise ValueError('空要素：首版停止并要求复核，不自动伪造后续成果')
                info['shape_type'] = desc.shapeType
                if args.config:
                    expected = 'Polygon' if key in ('water_polygon','hydrobasins') else 'Polyline'
                    if desc.shapeType != expected:
                        raise ValueError(f'需要 {expected}，实际 {desc.shapeType}')
                fields = {f.name.upper() for f in arcpy.ListFields(value)}
                missing = set(required.get(key, [])) - fields
                if missing:
                    raise ValueError('缺字段：' + ','.join(sorted(missing)))
                with arcpy.da.SearchCursor(value, ['SHAPE@']) as cursor:
                    if any(g is None or g.pointCount == 0 for (g,) in cursor):
                        raise ValueError('包含空几何')
            report['datasets'][key] = info
        except Exception as exc:
            report['errors'].append(f'{key}: {type(exc).__name__}: {exc}')
    write_json(args.record, report)
    print(json.dumps(report, ensure_ascii=True))
    return 1 if report['errors'] else 0

if __name__ == '__main__':
    raise SystemExit(main())
