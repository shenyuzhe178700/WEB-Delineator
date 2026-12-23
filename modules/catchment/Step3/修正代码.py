# -*- coding: utf-8 -*-
"""ArcGIS Pro / ArcPy Step3：标准海岸线修正流域、水体扣除河网。

海岸线与Step2流域边界构面：保护闭合岸线岛屿，保留内部有标准自然河流
的陆地区块，形成陆地掩膜，再裁剪原子流域。沿用原模块01的判别原则。
标准河流仅用来判别海陆；正式河网来自Step2 HydroRivers，用现成水体面
Erase，只保留水体外部分，不使用流域掩膜再次裁剪河网。
输出保留源坐标系与全部源属性字段。处理仅传递SRC_OID和几何，最终DBF
按SRC_OID复制源属性原始记录，避免特殊数值宽度/精度重写。系统FID重编；
源Shape_Area/Shape_Leng及HydroRivers长度、面积属性保留源值，不重算。
同一源要素的剩余部分合为一条multipart记录，全部删除时不再保留该记录。
参数读取项目配置.json中的parameters：WORK_EPSG、STEP3_COAST_SEARCH_M。
0.5米内缩只用于内部河流判别，不改变最终岸线；保持原流程固定质检容差。
所有中间文件位于本次独立临时目录，finally删除；只覆盖两个同名成果。
请在ArcGIS Pro Python环境执行，无需Spatial Analyst。
"""
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import arcpy

import sys as _workflow_sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_workflow_sys.path.insert(0,str(PACKAGE_ROOT))
from project_config import Workflow
CFG = Workflow()

HERE = CFG.step_dir(3)
BASINS = CFG.result(2,'流域_初筛.shp')
RIVERS = CFG.result(2,'河网_初筛.shp')
WATER = CFG.water
COAST = CFG.sources['coastline']
LAND_RIVERS = CFG.sources['standard_rivers']
BASIN_NAME = CFG.bay_name+'流域_初筛_修正.shp'
RIVER_NAME = CFG.bay_name+'河网_初筛_修正.shp'
INTERIOR_M = 0.5


def log(value):
    print(json.dumps(value, ensure_ascii=True) if isinstance(value, dict) else value, flush=True)


def count(fc):
    return int(arcpy.management.GetCount(str(fc))[0])


def project(source, target, sr):
    original_sr = arcpy.Describe(str(source)).spatialReference
    transforms = arcpy.ListTransformations(original_sr, sr, arcpy.Describe(str(source)).extent)
    arcpy.management.Project(str(source), str(target), sr, transforms[0] if transforms else '')


def geometry_only(source, target):
    """不让任何源属性通过地理处理工具重写或丢失精度。"""
    desc = arcpy.Describe(str(source))
    arcpy.management.CreateFeatureclass(str(Path(target).parent), Path(target).name,
                                       desc.shapeType.upper(), spatial_reference=desc.spatialReference)
    arcpy.management.AddField(str(target), 'SRC_OID', 'LONG')
    with arcpy.da.SearchCursor(str(source), ['OID@', 'SHAPE@']) as rows, \
            arcpy.da.InsertCursor(str(target), ['SRC_OID', 'SHAPE@']) as output:
        for oid, geom in rows:
            if geom is None or geom.pointCount == 0:
                raise ValueError('输入存在空几何：{}'.format(oid))
            output.insertRow((oid, geom))


def local_geometry(source, search, target, g, layers, sr, label):
    native_search = g(label + '_search_native')
    project(search, native_search, arcpy.Describe(str(source)).spatialReference)
    layer = arcpy.management.MakeFeatureLayer(str(source), 'step3_' + label + '_' + Path(g('x')).parent.parent.name).getOutput(0)
    layers.append(layer)
    arcpy.management.SelectLayerByLocation(layer, 'INTERSECT', native_search, selection_type='NEW_SELECTION')
    if not count(layer):
        raise ValueError('未找到局部' + label)
    geometry_only(layer, g(label + '_native'))
    project(g(label + '_native'), g(label + '_projected'), sr)
    arcpy.analysis.Clip(g(label + '_projected'), search, target)
    return target


def read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError('DBF文件长度错误')
    return data


def export_with_original_attributes(geometries, source, target, g, label):
    """几何可变化；字段描述和对应源属性记录必须逐字节相同。"""
    if not count(geometries):
        raise ValueError('修正结果为空：' + label)
    merged, native = g(label + '_merged'), g(label + '_native_result')
    arcpy.management.Dissolve(geometries, merged, ['SRC_OID'], multi_part='MULTI_PART', unsplit_lines='DISSOLVE_LINES')
    project(merged, native, arcpy.Describe(str(source)).spatialReference)
    arcpy.management.CopyFeatures(native, str(target))
    with arcpy.da.SearchCursor(str(target), ['OID@', 'SRC_OID']) as cursor:
        order = sorted((int(oid), int(src_oid)) for oid, src_oid in cursor)
    if [oid for oid, _ in order] != list(range(len(order))) or len({src for _, src in order}) != len(order):
        raise ValueError('输出FID或源记录对应关系异常')
    arcpy.management.ClearWorkspaceCache()
    with source.with_suffix('.dbf').open('rb') as original:
        prefix = read_exact(original, 32)
        n, header_len, record_len = struct.unpack_from('<IHH', prefix, 4)
        header = bytearray(prefix + read_exact(original, header_len - 32))
        struct.pack_into('<I', header, 4, len(order))
        with target.with_suffix('.dbf').open('wb') as output:
            output.write(header)
            for _, src_oid in order:
                if not 0 <= src_oid < n:
                    raise ValueError('源记录索引超出范围')
                original.seek(header_len + src_oid * record_len)
                record = read_exact(original, record_len)
                if record[:1] != b' ':
                    raise ValueError('源属性记录已删除')
                output.write(record)
            output.write(b'\x1a')
    for suffix in ('.prj', '.cpg'):
        if source.with_suffix(suffix).exists():
            shutil.copy2(source.with_suffix(suffix), target.with_suffix(suffix))
        elif target.with_suffix(suffix).exists():
            target.with_suffix(suffix).unlink()
    metadata = Path(str(target) + '.xml')
    if metadata.exists():
        metadata.unlink()
    arcpy.management.ClearWorkspaceCache()
    arcpy.management.AddSpatialIndex(str(target))
    with source.with_suffix('.dbf').open('rb') as original, target.with_suffix('.dbf').open('rb') as output:
        if read_exact(output, header_len) != header:
            raise ValueError('输出字段定义被改变')
        for _, src_oid in order:
            original.seek(header_len + src_oid * record_len)
            if read_exact(original, record_len) != read_exact(output, record_len):
                raise ValueError('输出属性记录被改变')
    describe_fields = lambda fc: [(f.name, f.type, f.length, f.precision, f.scale)
                                 for f in arcpy.ListFields(str(fc)) if f.type not in ('Geometry', 'OID')]
    if describe_fields(source) != describe_fields(target) or count(target) != len(order):
        raise ValueError('ArcGIS字段或数量检查失败')
    check = g(label + '_check')
    arcpy.management.CheckGeometry(str(target), check)
    if count(check):
        log({'geometry_errors': list(arcpy.da.SearchCursor(check, ['FEATURE_ID', 'PROBLEM']))})
        raise ValueError('输出几何检查失败')
    log({'dataset': label, 'features': len(order), 'source_features': count(source),
         'attribute_fields': len(describe_fields(target)), 'attributes': 'byte-for-byte verified'})
    return len(order)


def total_area(fc):
    return sum(geom.area for geom, in arcpy.da.SearchCursor(fc, ['SHAPE@']))


def total_length(fc):
    return sum(geom.length for geom, in arcpy.da.SearchCursor(fc, ['SHAPE@']))


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('step3_parameters', PACKAGE_ROOT/'workflow_parameters.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    params = reader.load_parameters(required=('WORK_EPSG', 'STEP3_COAST_SEARCH_M'))
    epsg, search_m = params['WORK_EPSG'], params['STEP3_COAST_SEARCH_M']
    if type(epsg) is not int or type(search_m) not in (int, float) or search_m <= 0:
        raise ValueError('投影须为整数EPSG代码，岸线搜索距离须为正数')
    sr = arcpy.SpatialReference(epsg)
    if sr.type != 'Projected' or sr.metersPerUnit != 1.0:
        raise ValueError('工作投影必须为米制投影')
    for source in (BASINS, RIVERS, WATER, COAST, LAND_RIVERS):
        if not arcpy.Exists(str(source)) or arcpy.Describe(str(source)).spatialReference.name == 'Unknown':
            raise ValueError('输入缺失或坐标系未知：' + str(source))
    work = Path(tempfile.mkdtemp(prefix='_step3_', dir=str(HERE)))
    layers = []
    try:
        with arcpy.EnvManager(overwriteOutput=True, extent=None, outputCoordinateSystem=None, addOutputsToMap=False):
            arcpy.management.CreateFileGDB(str(work), 'scratch.gdb')
            g = lambda name: str(work / 'scratch.gdb' / name)
            for source, label in ((BASINS, 'basins'), (RIVERS, 'rivers'), (WATER, 'water')):
                geometry_only(source, g(label + '_native_input'))
                project(g(label + '_native_input'), g(label), sr)
            arcpy.management.Dissolve(g('basins'), g('basin_union'))
            arcpy.management.Dissolve(g('water'), g('water_union'))
            arcpy.analysis.Buffer(g('basin_union'), g('search'), '{} Meters'.format(search_m), dissolve_option='ALL')
            local_geometry(COAST, g('search'), g('coast'), g, layers, sr, 'coast')
            local_geometry(LAND_RIVERS, g('search'), g('standard_river'), g, layers, sr, 'standard_river')
            # 水体内标准河流不参与陆地判别，避免把入海线段视为陆地证据。
            arcpy.analysis.Erase(g('standard_river'), g('water_union'), g('land_river'))
            arcpy.management.PolygonToLine(g('basins'), g('basin_boundary'), 'IGNORE_NEIGHBORS')
            arcpy.management.Merge([g('coast'), g('basin_boundary')], g('linework'))
            arcpy.management.FeatureToPolygon(g('linework'), g('faces'))
            arcpy.analysis.Clip(g('faces'), g('basin_union'), g('faces_inside'))
            arcpy.management.MultipartToSinglepart(g('faces_inside'), g('parts'))
            arcpy.management.AddField(g('parts'), 'PART_ID', 'LONG')
            with arcpy.da.UpdateCursor(g('parts'), ['OID@', 'PART_ID']) as cursor:
                for row in cursor:
                    row[1] = row[0]
                    cursor.updateRow(row)
            arcpy.management.FeatureToPolygon(g('coast'), g('coast_faces'))
            with arcpy.da.SearchCursor(g('basin_union'), ['SHAPE@']) as cursor:
                basin_union = next(cursor)[0]
            rings = [geom for geom, in arcpy.da.SearchCursor(g('coast_faces'), ['SHAPE@'])
                     if geom and geom.area > 0 and geom.within(basin_union)]
            arcpy.analysis.Buffer(g('parts'), g('inner'), '-{} Meters'.format(INTERIOR_M), dissolve_option='NONE')
            arcpy.analysis.SpatialJoin(g('inner'), g('land_river'), g('river_hits'),
                                       'JOIN_ONE_TO_ONE', 'KEEP_ALL', match_option='INTERSECT')
            hits = {int(pid) for pid, n in arcpy.da.SearchCursor(g('river_hits'), ['PART_ID', 'Join_Count']) if n > 0}
            arcpy.management.CreateFeatureclass(str(work / 'scratch.gdb'), 'kept', 'POLYGON', spatial_reference=sr)
            kept_count, island_count = 0, 0
            with arcpy.da.SearchCursor(g('parts'), ['PART_ID', 'SHAPE@']) as parts, \
                    arcpy.da.InsertCursor(g('kept'), ['SHAPE@']) as output:
                for pid, geom in parts:
                    island = any(geom.within(ring) or geom.equals(ring) for ring in rings)
                    if pid in hits or island:
                        output.insertRow((geom,))
                        kept_count += 1
                        island_count += int(island)
            if not kept_count:
                raise ValueError('陆地判别未保留任何分区')
            log({'coast_search_m': search_m, 'partition_count': count(g('parts')),
                 'land_partitions': kept_count, 'protected_island_partitions': island_count})
            arcpy.management.Dissolve(g('kept'), g('land_mask_raw'))
            arcpy.analysis.Erase(g('land_mask_raw'), g('water_union'), g('land_mask'))
            arcpy.analysis.Clip(g('basins'), g('land_mask'), g('basins_corrected'))
            # 正式河网只按水体Erase，不以修正流域/标准河流替换或二次筛选。
            arcpy.analysis.Erase(g('rivers'), g('water_union'), g('rivers_corrected'))
            arcpy.analysis.Intersect([g('basins_corrected'), g('water_union')], g('basin_water_overlap'), 'ONLY_FID')
            arcpy.analysis.Intersect([g('rivers_corrected'), g('water_union')], g('river_water_overlap'), 'ONLY_FID', output_type='LINE')
            overlap_area, overlap_length = total_area(g('basin_water_overlap')), total_length(g('river_water_overlap'))
            if overlap_area > 0.01 or overlap_length > 0.01:
                raise ValueError('修正成果仍与水体内部重叠：{} m2 / {} m'.format(overlap_area, overlap_length))
            # 新增外边界必须由岸线或水体边界支持，其他外边界须来自原流域。
            arcpy.management.Dissolve(g('basins_corrected'), g('corrected_union'))
            arcpy.management.PolygonToLine(g('corrected_union'), g('new_boundary'), 'IGNORE_NEIGHBORS')
            arcpy.management.PolygonToLine(g('water_union'), g('water_boundary'), 'IGNORE_NEIGHBORS')
            arcpy.management.Merge([g('coast'), g('basin_boundary'), g('water_boundary')], g('supported_boundary'))
            arcpy.analysis.Buffer(g('supported_boundary'), g('boundary_tolerance'), '0.02 Meters', dissolve_option='ALL')
            arcpy.analysis.Erase(g('new_boundary'), g('boundary_tolerance'), g('unsupported_boundary'))
            unsupported = total_length(g('unsupported_boundary'))
            if unsupported > 0.01:
                raise ValueError('修正后边界不受岸线/原流域/水体边界支持：{}m'.format(unsupported))
            basin_out, river_out = work / BASIN_NAME, work / RIVER_NAME
            basin_n = export_with_original_attributes(g('basins_corrected'), BASINS, basin_out, g, 'basin')
            river_n = export_with_original_attributes(g('rivers_corrected'), RIVERS, river_out, g, 'river')
            stats = {'basins': basin_n, 'rivers': river_n,
                     'original_basin_area_km2': total_area(g('basins')) / 1e6,
                     'corrected_basin_area_km2': total_area(g('basins_corrected')) / 1e6,
                     'river_original_length_km': total_length(g('rivers')) / 1000,
                     'river_corrected_length_km': total_length(g('rivers_corrected')) / 1000,
                     'water_overlap_m2': overlap_area, 'water_overlap_m': overlap_length,
                     'unsupported_boundary_m': unsupported}
            for final in (HERE / BASIN_NAME, HERE / RIVER_NAME):
                if arcpy.Exists(str(final)) and not arcpy.TestSchemaLock(str(final)):
                    raise RuntimeError('成果被其他程序锁定，请释放锁后重新运行：' + str(final))
            for dataset in (basin_out, river_out):
                final = HERE / dataset.name
                if arcpy.Exists(str(final)):
                    arcpy.management.Delete(str(final))
                for suffix in ('.shp', '.shx', '.dbf', '.prj', '.cpg', '.sbn', '.sbx'):
                    sidecar = dataset.with_suffix(suffix)
                    if sidecar.exists():
                        shutil.copy2(sidecar, final.with_suffix(suffix))
                if count(final) != count(dataset):
                    raise ValueError('最终复制成果数量不一致')
            log(stats)
    finally:
        for layer in reversed(layers):
            arcpy.management.Delete(layer)
        arcpy.management.ClearWorkspaceCache()
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step3_'):
            raise RuntimeError('临时目录校验失败')
        shutil.rmtree(work)
        log('Temporary data removed.')


if __name__ == '__main__':
    main()
