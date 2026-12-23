# -*- coding: utf-8 -*-
"""ArcGIS Pro Step10：按海湾岸线筛选完整Step9流域。

参考原模块13：现成水体面缓冲2000米选候选完整流域；局部标准岸线
以水体200米缓冲区切分为湾内、湾外岸线。两类岸线分别等宽缓冲200米。
未接触外海岸线缓冲区的候选流域按原规则保留（含两侧均未命中的候选）。
只接触外海者排除；两侧均命中时，比较完整流域与各自融合缓冲区的
相交投影面积，湾内严格大于湾外才保留，否则排除（等面积归外海）。
相交缓冲区先融合，避免重复计面积；两侧重叠带分别计入各侧。
边界接触也算INTERSECT命中，可产生零相交面积；不以流域总面积判断。
仅筛选，不裁切、合并或重编号；源几何、全部字段定义及DBF记录原样保留。
输出：三沙湾流域_筛选.shp；中间数据在隔离工作进程结束后全部删除。
参数从项目配置.json中的parameters读取：WORK_EPSG、STEP3_COAST_SEARCH_M、
STEP10_COAST_BUFFER_M、STEP10_BAY_SELECT_BUFFER_M。
需要ArcGIS Pro Advanced（Identity），不需要Spatial Analyst。
"""
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter

import arcpy

import sys as _workflow_sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_workflow_sys.path.insert(0,str(PACKAGE_ROOT))
from project_config import Workflow
CFG = Workflow()

HERE = CFG.step_dir(10)
ROOT = CFG.case_root
SOURCE = CFG.result(9,'沿海流域合并_修正.shp')
WATER = CFG.water
COAST = CFG.sources['coastline']
OUTPUT = CFG.bay_name+'流域_筛选.shp'


def log(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def count(fc):
    return int(arcpy.management.GetCount(str(fc))[0])


def project(source, target, sr):
    desc = arcpy.Describe(str(source))
    trans = arcpy.ListTransformations(desc.spatialReference, sr, desc.extent)
    arcpy.management.Project(str(source), str(target), sr, trans[0] if trans else '')


def geometry_only(source, target, selected=None):
    desc = arcpy.Describe(str(source))
    arcpy.management.CreateFeatureclass(str(Path(target).parent), Path(target).name,
                                        desc.shapeType.upper(), spatial_reference=desc.spatialReference)
    arcpy.management.AddField(target, 'SRC_OID', 'LONG')
    batches = [None] if selected is None else [selected[i:i+500] for i in range(0, len(selected), 500)]
    oidfield = arcpy.AddFieldDelimiters(str(source), desc.OIDFieldName)
    seen = set()
    with arcpy.da.InsertCursor(target, ['SRC_OID', 'SHAPE@']) as output:
        for batch in batches:
            where = None if batch is None else '{} IN ({})'.format(oidfield, ','.join(map(str, batch)))
            with arcpy.da.SearchCursor(str(source), ['OID@', 'SHAPE@'], where_clause=where) as rows:
                for oid, geom in rows:
                    if geom is None or geom.pointCount == 0:
                        raise ValueError('输入存在空几何')
                    output.insertRow((int(oid), geom))
                    seen.add(int(oid))
    if selected is not None and seen != set(selected):
        raise ValueError('局部数据读取与FID选择集合不一致')


def read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError('Shapefile/DBF文件被截断')
    return data


def lossless_subset(source, target, records):
    """records=[(源FID, 原几何范围)]；支持空结果，字段/几何原样复制。"""
    with source.open('rb') as shp, source.with_suffix('.shx').open('rb') as shx, \
            source.with_suffix('.dbf').open('rb') as dbf, target.open('wb') as out_shp, \
            target.with_suffix('.shx').open('wb') as out_shx, target.with_suffix('.dbf').open('wb') as out_dbf:
        shp_header, shx_header = bytearray(read_exact(shp, 100)), bytearray(read_exact(shx, 100))
        prefix = read_exact(dbf, 32)
        n, header_len, record_len = struct.unpack_from('<IHH', prefix, 4)
        header = bytearray(prefix + read_exact(dbf, header_len - 32))
        if any(struct.unpack_from('<i', h, 32)[0] != 5 for h in (shp_header, shx_header)):
            raise ValueError('输入须为标准二维Polygon Shapefile')
        if source.with_suffix('.shx').stat().st_size != 100 + n * 8:
            raise ValueError('SHX与DBF记录数不一致，无法可靠对应源FID')
        if struct.unpack_from('>i', shp_header, 24)[0] * 2 != source.stat().st_size:
            raise ValueError('源SHP头信息与实际文件长度不一致')
        struct.pack_into('<I', header, 4, len(records))
        out_dbf.write(header)
        out_shp.write(shp_header)
        out_shx.write(shx_header)
        offset_words = 50
        bounds = [math.inf, math.inf, -math.inf, -math.inf]
        for index, (oid, expected_bbox) in enumerate(records):
            if not 0 <= oid < n:
                raise ValueError('源FID超出物理记录范围')
            shx.seek(100 + oid * 8)
            offset, words = struct.unpack('>ii', read_exact(shx, 8))
            shp.seek(offset * 2)
            if struct.unpack('>ii', read_exact(shp, 8)) != (oid + 1, words):
                raise ValueError('FID与源物理记录不对应：{}'.format(oid))
            content = read_exact(shp, words * 2)
            if struct.unpack_from('<i', content)[0] != 5:
                raise ValueError('命中记录不是有效Polygon')
            bbox = struct.unpack_from('<4d', content, 4)
            if any(not math.isfinite(a) or abs(a - b) > 1e-9 for a, b in zip(bbox, expected_bbox)):
                raise ValueError('所选源几何与物理记录范围不一致')
            bounds = [min(bounds[0], bbox[0]), min(bounds[1], bbox[1]),
                      max(bounds[2], bbox[2]), max(bounds[3], bbox[3])]
            dbf.seek(header_len + oid * record_len)
            attrs = read_exact(dbf, record_len)
            if attrs[:1] != b' ':
                raise ValueError('源DBF记录标记为已删除')
            out_shp.write(struct.pack('>ii', index + 1, words))
            out_shp.write(content)
            out_shx.write(struct.pack('>ii', offset_words, words))
            out_dbf.write(attrs)
            offset_words += 4 + words
        if not records:
            bounds = [0.0] * 4
        for h, f, length_words in ((shp_header, out_shp, offset_words),
                                    (shx_header, out_shx, 50 + len(records) * 4)):
            struct.pack_into('>i', h, 24, length_words)
            struct.pack_into('<4d', h, 36, *bounds)
            f.seek(0)
            f.write(h)
        out_dbf.write(b'\x1a')
    for suffix in ('.prj', '.cpg'):
        if source.with_suffix(suffix).exists():
            shutil.copy2(source.with_suffix(suffix), target.with_suffix(suffix))
    if records:
        arcpy.management.AddSpatialIndex(str(target))
    # 输出读回，与源记录逐字节对照；只允许FID和文件头的数量/范围发生变化。
    with source.open('rb') as shp, source.with_suffix('.shx').open('rb') as shx, \
            source.with_suffix('.dbf').open('rb') as dbf, target.open('rb') as out_shp, \
            target.with_suffix('.dbf').open('rb') as out_dbf:
        out_shp.seek(100)
        if read_exact(out_dbf, header_len) != header:
            raise ValueError('输出字段定义发生变化')
        for index, (oid, _) in enumerate(records):
            shx.seek(100 + oid * 8)
            offset, words = struct.unpack('>ii', read_exact(shx, 8))
            shp.seek(offset * 2 + 8)
            dbf.seek(header_len + oid * record_len)
            if struct.unpack('>ii', read_exact(out_shp, 8)) != (index + 1, words):
                raise ValueError('输出几何记录头异常')
            if read_exact(shp, words * 2) != read_exact(out_shp, words * 2):
                raise ValueError('输出几何记录变化')
            if read_exact(dbf, record_len) != read_exact(out_dbf, record_len):
                raise ValueError('输出属性记录变化')
    fields = lambda fc: [(f.name, f.type, f.length, f.precision, f.scale)
                         for f in arcpy.ListFields(str(fc)) if f.type not in ('OID', 'Geometry')]
    if fields(source) != fields(target) or count(target) != len(records):
        raise ValueError('ArcGIS输出字段定义或数量校验失败')
    return len(fields(target))


def merged_geometry(fc):
    geoms = [geom for geom, in arcpy.da.SearchCursor(str(fc), ['SHAPE@']) if geom and geom.pointCount]
    if len(geoms) != 1:
        raise ValueError('融合缓冲区应为一条multipart记录：' + str(fc))
    return geoms[0]


def coast_buffer(lines, output, width):
    if count(lines) == 0:
        return None
    arcpy.analysis.Buffer(lines, output, '{} Meters'.format(width), dissolve_option='ALL', method='PLANAR')
    return merged_geometry(output)


def main(work):
    spec = importlib.util.spec_from_file_location('workflow_parameters', PACKAGE_ROOT/'workflow_parameters.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    keys = ['WORK_EPSG', 'STEP3_COAST_SEARCH_M', 'STEP10_COAST_BUFFER_M', 'STEP10_BAY_SELECT_BUFFER_M']
    p = module.load_parameters(required=keys)
    if any(p[k] <= 0 for k in keys):
        raise ValueError('本步投影及缓冲距离必须大于0')
    if arcpy.ProductInfo() != 'ArcInfo':
        raise RuntimeError('本步Identity需要ArcGIS Pro Advanced许可')
    for source in (SOURCE, WATER, COAST):
        if not arcpy.Exists(str(source)):
            raise FileNotFoundError(str(source))
    arcpy.management.CreateFileGDB(str(work), 'working.gdb')
    g = lambda name: str(work / 'working.gdb' / name)
    sr = arcpy.SpatialReference(p['WORK_EPSG'])
    if sr.type != 'Projected' or abs(sr.metersPerUnit - 1) > 1e-12:
        raise ValueError('WORK_EPSG须为米制投影')
    with arcpy.EnvManager(overwriteOutput=True, outputCoordinateSystem=sr):
        geometry_only(SOURCE, g('source'))
        project(g('source'), g('basins'), sr)
        geometry_only(WATER, g('water_source'))
        project(g('water_source'), g('water'), sr)
        arcpy.analysis.Buffer(g('water'), g('water_coast_buffer'), '{} Meters'.format(p['STEP10_COAST_BUFFER_M']), dissolve_option='ALL', method='PLANAR')
        arcpy.analysis.Buffer(g('water'), g('candidate_buffer'), '{} Meters'.format(p['STEP10_BAY_SELECT_BUFFER_M']), dissolve_option='ALL', method='PLANAR')
        selectgeom = merged_geometry(g('candidate_buffer'))
        candidates = []
        with arcpy.da.SearchCursor(g('basins'), ['SRC_OID', 'SHAPE@']) as cursor:
            for oid, geom in cursor:
                if not geom.disjoint(selectgeom):
                    candidates.append(int(oid))
        if not candidates:
            raise ValueError('海湾附近没有候选流域，请核对数据和参数')
        geometry_only(SOURCE, g('candidate_source'), sorted(candidates))
        project(g('candidate_source'), g('candidates'), sr)
        arcpy.analysis.Buffer(g('candidates'), g('local_search'), '{} Meters'.format(p['STEP3_COAST_SEARCH_M']), dissolve_option='ALL', method='PLANAR')
        # 在原岸线坐标系筛选，立刻冻结FID，不让后续Describe等操作改变选择。
        coast_sr = arcpy.Describe(str(COAST)).spatialReference
        project(g('local_search'), g('search_native'), coast_sr)
        layer = arcpy.management.MakeFeatureLayer(str(COAST), 'step10_national_coast')[0]
        arcpy.management.SelectLayerByLocation(layer, 'INTERSECT', g('search_native'), selection_type='NEW_SELECTION')
        frozen = arcpy.da.Describe(layer).get('FIDSet')
        selected_coast = sorted(int(x) for x in (frozen or []))
        arcpy.management.Delete(layer)
        if not selected_coast:
            raise ValueError('候选流域附近没有标准海岸线')
        geometry_only(COAST, g('coast_source'), selected_coast)
        project(g('coast_source'), g('coast_projected'), sr)
        arcpy.analysis.Clip(g('coast_projected'), g('local_search'), g('coast'))
        arcpy.management.AddField(g('water_coast_buffer'), 'BAY_TAG', 'SHORT')
        arcpy.management.CalculateField(g('water_coast_buffer'), 'BAY_TAG', '1', 'PYTHON3')
        arcpy.analysis.Identity(g('coast'), g('water_coast_buffer'), g('coast_split'))
        arcpy.analysis.Select(g('coast_split'), g('inner_coast'), 'BAY_TAG = 1')
        arcpy.analysis.Select(g('coast_split'), g('outer_coast'), 'BAY_TAG IS NULL OR BAY_TAG <> 1')
        length = lambda fc: math.fsum(geom.length for geom, in arcpy.da.SearchCursor(fc, ['SHAPE@']))
        full_length = length(g('coast'))
        inner_length, outer_length = length(g('inner_coast')), length(g('outer_coast'))
        if abs(inner_length + outer_length - full_length) > max(0.01, full_length * 1e-8):
            raise ValueError('湾内外岸线分割不完整或重复')
        inner = coast_buffer(g('inner_coast'), g('inner_buffer'), p['STEP10_COAST_BUFFER_M'])
        outer = coast_buffer(g('outer_coast'), g('outer_buffer'), p['STEP10_COAST_BUFFER_M'])
        if inner is None:
            raise ValueError('没有湾内海岸线，请核对修正水体与岸线是否一致')
        log({'stage':'coast_split', 'source_count':count(SOURCE), 'candidates':len(candidates),
             'inner_coast_km':inner_length/1000, 'outer_coast_km':outer_length/1000,
             'parameters':{key:p[key] for key in keys}})
        categories, keep, conflicts = Counter(), set(), []
        basin_ids = dict(arcpy.da.SearchCursor(str(SOURCE), ['OID@', 'BASIN_ID']))
        with arcpy.da.SearchCursor(g('candidates'), ['SRC_OID', 'SHAPE@']) as rows:
            for oid, geom in rows:
                hit_inner = inner is not None and not geom.disjoint(inner)
                hit_outer = outer is not None and not geom.disjoint(outer)
                if hit_inner and hit_outer:
                    a = geom.intersect(inner, 4).area
                    b = geom.intersect(outer, 4).area
                    if not all(math.isfinite(x) and x >= 0 for x in (a,b)):
                        raise ValueError('相交面积无效')
                    retained = a > b
                    category = 'both_inner_larger' if retained else 'both_outer_or_equal'
                    conflicts.append({'BASIN_ID':int(basin_ids[oid]), 'inner_selected_m2':a,
                                      'outer_selected_m2':b, 'retained':retained})
                elif hit_outer:
                    retained, category = False, 'outer_only'
                elif hit_inner:
                    retained, category = True, 'inner_only'
                else:
                    retained, category = True, 'neither_kept_original_rule'
                categories[category] += 1
                if retained:
                    keep.add(int(oid))
        if sum(categories.values()) != len(candidates) or not keep <= set(candidates):
            raise ValueError('分类集合不完整')
        for decision in conflicts:
            log({'conflict_decision':decision})
        records = []
        selected_area = 0.0
        with arcpy.da.SearchCursor(str(SOURCE), ['OID@', 'SHAPE@']) as rows:
            for oid, geom in rows:
                if int(oid) in keep:
                    e = geom.extent
                    records.append((int(oid), (e.XMin,e.YMin,e.XMax,e.YMax)))
                    selected_area += geom.getArea('GEODESIC', 'SQUAREKILOMETERS')
        records.sort(key=lambda r:r[0])
        if len(records) != len(keep):
            raise ValueError('保留FID与源几何读取不一致')
        staged = work / OUTPUT
        field_count = lossless_subset(SOURCE, staged, records)
        arcpy.management.CheckGeometry(str(staged), g('geometry_check'))
        if count(g('geometry_check')):
            raise ValueError('最终几何检查未通过')
        final_ids = [int(x[0]) for x in arcpy.da.SearchCursor(str(staged), ['BASIN_ID'])]
        if set(final_ids) != {int(basin_ids[x]) for x in keep} or len(set(final_ids)) != len(final_ids):
            raise ValueError('最终流域编号或归属校验失败')
        arcpy.management.ClearWorkspaceCache()
        final = HERE / OUTPUT
        if arcpy.Exists(str(final)):
            if not arcpy.TestSchemaLock(str(final)):
                raise RuntimeError('旧Step10成果被锁定，请释放锁后重新运行')
            arcpy.management.Delete(str(final))
        for suffix in ('.shp','.shx','.dbf','.prj','.cpg','.sbn','.sbx'):
            sidecar = staged.with_suffix(suffix)
            if sidecar.exists():
                shutil.copy2(sidecar, final.with_suffix(suffix))
        if count(final) != len(keep):
            raise ValueError('最终发布记录数不一致')
        log({'output':str(final), 'source_count':count(SOURCE), 'candidates':len(candidates),
             'outside_candidate_count':count(SOURCE)-len(candidates), 'retained':len(keep),
             'excluded_candidates':len(candidates)-len(keep), 'categories':dict(categories),
             'selected_area_km2':selected_area, 'preserved_attribute_fields':field_count,
             'geometry_and_attribute_bytes':'unchanged', 'geometry_check':'passed'})
        arcpy.management.ClearWorkspaceCache()


def run_isolated():
    executable = Path(sys.executable)
    if executable.name.lower() not in ('python.exe','python'):
        executable = Path(arcpy.GetInstallInfo()['InstallDir'])/'bin'/'Python'/'envs'/'arcgispro-py3'/'python.exe'
    HERE.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='_step10_', dir=str(HERE)))
    try:
        result = subprocess.run([str(executable),'-B',str(Path(__file__).resolve()),'--worker',str(work)],check=False)
    finally:
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step10_'):
            raise RuntimeError('临时目录路径校验失败')
        shutil.rmtree(work)
        log({'temporary_data':'removed'})
    if result.returncode:
        raise RuntimeError('Step10工作进程失败：'+str(result.returncode))


if __name__ == '__main__':
    if '--worker' in sys.argv:
        main(Path(sys.argv[sys.argv.index('--worker')+1]))
    else:
        run_isolated()
