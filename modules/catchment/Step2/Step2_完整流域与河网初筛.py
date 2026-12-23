# -*- coding: utf-8 -*-
"""ArcGIS Pro：水体缓冲命中流域 -> 拓扑递归补齐全部上游 -> 河网初筛。

运行：ArcGIS Pro Python环境直接运行本文件，无需Spatial Analyst。
路径与参数读取本包项目配置.json和workflow_parameters.py。
输出保留原坐标系、全部属性字段和原始几何，不裁剪、不修复、不重算面积。
源DBF有F19,11等特殊数值定义，故仅用ArcPy筛选FID；输出直接复制所选
SHP记录和DBF记录，避免普通导出重新定义精度。FID作为系统行号重新编号。
输入必须是标准二维Polygon/Polyline Shapefile，物理记录与FID一一对应；
逐条检查这种对应关系和输出字节，遇到异常终止，不猜测或自动改写源数据。
输出空间索引按子集重新建立。几何检查若有问题则打印说明并停止发布，
不自动修复，以免改变源几何。
仅删除本次创建的临时目录；失败也清理。最终Shapefile配套文件必须保留。
移植时修改项目配置.json的输入路径和parameters，不修改算法代码。
"""
import importlib.util
from collections import defaultdict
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

HERE = CFG.step_dir(2)
WATER = CFG.water
BASINS = CFG.sources['hydrobasins']
RIVERS = CFG.sources['hydrorivers']
BASIN_NAME = CFG.bay_name+'流域_初筛.shp'
RIVER_NAME = CFG.bay_name+'河网_初筛.shp'


def message(text):
    print(text, flush=True)


def read_parameters():
    spec = importlib.util.spec_from_file_location('bay_parameters', PACKAGE_ROOT/'workflow_parameters.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = module.load_parameters(PACKAGE_ROOT/'项目配置.json',
                                    required=('WORK_EPSG', 'STEP2_WATER_BUFFER_M'))
    epsg, distance = values['WORK_EPSG'], values['STEP2_WATER_BUFFER_M']
    if type(epsg) is not int or type(distance) not in (float, int):
        raise ValueError('WORK_EPSG必须为整数，STEP2_WATER_BUFFER_M必须为数值')
    if epsg <= 0 or distance <= 0:
        raise ValueError('工作投影和缓冲距离必须大于0')
    sr = arcpy.SpatialReference(epsg)
    if sr.type != 'Projected' or sr.metersPerUnit != 1.0:
        raise ValueError('WORK_EPSG必须是适用于研究区的米制投影')
    return sr, distance


def project(source, target, spatial_reference):
    source_sr = arcpy.Describe(str(source)).spatialReference
    if source_sr.name == 'Unknown':
        raise ValueError('输入缺少坐标系：' + str(source))
    transforms = arcpy.ListTransformations(source_sr, spatial_reference,
                                           arcpy.Describe(str(source)).extent)
    arcpy.management.Project(str(source), str(target), spatial_reference,
                             transforms[0] if transforms else '')


def selected_records(layer):
    records = []
    with arcpy.da.SearchCursor(layer, ['OID@', 'SHAPE@']) as cursor:
        for oid, geometry in cursor:
            if geometry is None or geometry.pointCount == 0:
                raise ValueError('命中要素为空几何：FID={}'.format(oid))
            e = geometry.extent
            records.append((int(oid), (e.XMin, e.YMin, e.XMax, e.YMax)))
    records.sort()
    if not records:
        raise ValueError('未命中任何要素，请检查输入、坐标系和缓冲距离')
    if len({r[0] for r in records}) != len(records):
        raise ValueError('FID重复')
    return records


def read_exact(handle, length):
    data = handle.read(length)
    if len(data) != length:
        raise ValueError('Shapefile/DBF文件被截断')
    return data


def topology_id(value, field):
    # 源字段为Double，但HYBAS_ID/NEXT_DOWN语义为整数；不接受四舍五入。
    if value is None or not math.isfinite(value) or value < 0 or value != int(value) or value > 2**53:
        raise ValueError('拓扑字段{}不是可精确表示的非负整数：{}'.format(field, value))
    return int(value)


def complete_upstream(seed_records, source):
    """对完整源表建立NEXT_DOWN反向索引，直至没有遗漏的上游子流域。"""
    by_id, by_oid, upstream = {}, {}, defaultdict(list)
    with arcpy.da.SearchCursor(str(source), ['OID@', 'HYBAS_ID', 'NEXT_DOWN']) as cursor:
        for oid, basin_id, next_down in cursor:
            basin_id = topology_id(basin_id, 'HYBAS_ID')
            next_down = topology_id(next_down, 'NEXT_DOWN')
            if basin_id == 0 or basin_id in by_id:
                raise ValueError('HYBAS_ID为空标识或重复：{}'.format(basin_id))
            by_id[basin_id] = (int(oid), next_down)
            by_oid[int(oid)] = basin_id
            if next_down:
                upstream[next_down].append(basin_id)
    seeds = {by_oid[oid] for oid, _ in seed_records}
    included, pending = set(seeds), list(seeds)
    while pending:
        for parent in upstream.get(pending.pop(), ()):
            if parent not in included:
                included.add(parent)
                pending.append(parent)
    # 独立核验：任何直接流向成果的源流域都已纳入；每个补入流域都沿
    # NEXT_DOWN最终到达某个种子。既防漏支流，也防循环或错误扩大范围。
    omitted = [bid for bid, (_, downstream) in by_id.items()
               if downstream in included and bid not in included]
    if omitted:
        raise ValueError('上游闭包不完整：{}'.format(omitted[:10]))
    reaches_seed = set(seeds)
    for bid in included:
        path, visited = [], set()
        current = bid
        while current not in reaches_seed:
            if current in visited or current not in included:
                raise ValueError('上游拓扑存在循环或无法连接种子流域：{}'.format(bid))
            visited.add(current)
            path.append(current)
            current = by_id[current][1]
        reaches_seed.update(path)
    stats = {'seed_basins': len(seeds), 'upstream_added': len(included - seeds),
             'complete_basins': len(included), 'upstream_closure_check': 'passed',
             'seed_hybas_ids': sorted(seeds)}
    message(json.dumps(stats, ensure_ascii=True))
    return sorted(by_id[bid][0] for bid in included), included, stats


def select_oids(layer, oids):
    oid_field = arcpy.AddFieldDelimiters(layer, arcpy.Describe(layer).OIDFieldName)
    arcpy.management.SelectLayerByAttribute(layer, 'CLEAR_SELECTION')
    for start in range(0, len(oids), 500):
        expression = '{} IN ({})'.format(oid_field, ','.join(str(oid) for oid in oids[start:start + 500]))
        arcpy.management.SelectLayerByAttribute(layer, 'NEW_SELECTION' if start == 0 else 'ADD_TO_SELECTION',
                                                expression)


def raw_subset(source, target, records, expected_type):
    """逐条复制几何与属性，不经过任何字段类型转换；再逐条比对输出。"""
    source, target = Path(source), Path(target)
    with source.open('rb') as shp, source.with_suffix('.shx').open('rb') as shx, \
            source.with_suffix('.dbf').open('rb') as dbf, \
            target.open('wb') as out_shp, target.with_suffix('.shx').open('wb') as out_shx, \
            target.with_suffix('.dbf').open('wb') as out_dbf:
        shp_header, shx_header = bytearray(read_exact(shp, 100)), bytearray(read_exact(shx, 100))
        dbf_prefix = read_exact(dbf, 32)
        count, header_len, record_len = struct.unpack_from('<IHH', dbf_prefix, 4)
        dbf_header = bytearray(dbf_prefix + read_exact(dbf, header_len - 32))
        if any(struct.unpack_from('<i', h, 32)[0] != expected_type for h in (shp_header, shx_header)):
            raise ValueError('只支持标准二维Polygon/Polyline Shapefile')
        if source.with_suffix('.shx').stat().st_size != 100 + count * 8:
            raise ValueError('SHX/DBF记录数不一致，不能可靠对应FID')
        if struct.unpack_from('>i', shp_header, 24)[0] * 2 != source.stat().st_size:
            raise ValueError('SHP文件长度与头信息不一致')
        struct.pack_into('<I', dbf_header, 4, len(records))
        out_dbf.write(dbf_header)
        out_shp.write(shp_header)
        out_shx.write(shx_header)
        offset_words = 50
        bounds = [math.inf, math.inf, -math.inf, -math.inf]
        for new_id, (oid, expected_bbox) in enumerate(records, 1):
            if not 0 <= oid < count:
                raise ValueError('FID超出源物理记录范围')
            shx.seek(100 + oid * 8)
            offset, words = struct.unpack('>ii', read_exact(shx, 8))
            shp.seek(offset * 2)
            rec_num, shp_words = struct.unpack('>ii', read_exact(shp, 8))
            if rec_num != oid + 1 or words != shp_words or words < 22:
                raise ValueError('FID与源SHP记录不对应：{}'.format(oid))
            content = read_exact(shp, words * 2)
            if struct.unpack_from('<i', content)[0] != expected_type:
                raise ValueError('所选要素包含空几何或不同几何类型')
            bbox = struct.unpack_from('<4d', content, 4)
            if any(not math.isfinite(a) or abs(a - b) > 1e-9 for a, b in zip(bbox, expected_bbox)):
                raise ValueError('FID与ArcPy所选几何范围不一致：{}'.format(oid))
            bounds = [min(bounds[0], bbox[0]), min(bounds[1], bbox[1]),
                      max(bounds[2], bbox[2]), max(bounds[3], bbox[3])]
            dbf.seek(header_len + oid * record_len)
            attr = read_exact(dbf, record_len)
            if attr[:1] != b' ':
                raise ValueError('所选DBF记录标记为已删除：{}'.format(oid))
            out_shp.write(struct.pack('>ii', new_id, words))
            out_shp.write(content)
            out_shx.write(struct.pack('>ii', offset_words, words))
            out_dbf.write(attr)
            offset_words += 4 + words
        if not records:
            bounds = [0.0, 0.0, 0.0, 0.0]
        for header, handle, length_words in ((shp_header, out_shp, offset_words),
                                             (shx_header, out_shx, 50 + 4 * len(records))):
            struct.pack_into('>i', header, 24, length_words)
            struct.pack_into('<4d', header, 36, *bounds)
            handle.seek(0)
            handle.write(header)
        out_dbf.write(b'\x1a')
    for suffix in ('.prj', '.cpg'):
        if source.with_suffix(suffix).exists():
            shutil.copy2(source.with_suffix(suffix), target.with_suffix(suffix))
    # 索引必须按新子集重建，不能复制源索引，否则ArcGIS空间查询不可靠。
    if records:
        arcpy.management.AddSpatialIndex(str(target))
    verify_bytes(source, target, records)
    source_fields = [(f.name, f.type, f.length, f.precision, f.scale) for f in arcpy.ListFields(str(source))
                     if f.type not in ('OID', 'Geometry')]
    target_fields = [(f.name, f.type, f.length, f.precision, f.scale) for f in arcpy.ListFields(str(target))
                     if f.type not in ('OID', 'Geometry')]
    if source_fields != target_fields or int(arcpy.management.GetCount(str(target))[0]) != len(records):
        raise ValueError('ArcGIS输出字段定义或要素数量与源选择不一致')
    message('Lossless subset verified: {} features, {} attribute fields'.format(len(records), len(target_fields)))


def verify_bytes(source, target, records):
    with source.with_suffix('.dbf').open('rb') as src_dbf, target.with_suffix('.dbf').open('rb') as dst_dbf, \
            source.with_suffix('.shx').open('rb') as src_shx, target.with_suffix('.shx').open('rb') as dst_shx, \
            source.open('rb') as src_shp, target.open('rb') as dst_shp:
        prefix = read_exact(src_dbf, 32)
        _, header_len, record_len = struct.unpack_from('<IHH', prefix, 4)
        source_header = bytearray(prefix + read_exact(src_dbf, header_len - 32))
        struct.pack_into('<I', source_header, 4, len(records))
        if read_exact(dst_dbf, header_len) != source_header:
            raise ValueError('输出DBF头和字段描述发生变化')
        for index, (oid, _) in enumerate(records):
            src_dbf.seek(header_len + oid * record_len)
            if read_exact(src_dbf, record_len) != read_exact(dst_dbf, record_len):
                raise ValueError('输出属性原始记录发生变化')
            src_shx.seek(100 + oid * 8)
            dst_shx.seek(100 + index * 8)
            src_offset, src_words = struct.unpack('>ii', read_exact(src_shx, 8))
            dst_offset, dst_words = struct.unpack('>ii', read_exact(dst_shx, 8))
            src_shp.seek(src_offset * 2 + 8)
            dst_shp.seek(dst_offset * 2)
            if struct.unpack('>ii', read_exact(dst_shp, 8)) != (index + 1, dst_words):
                raise ValueError('输出SHP记录头错误')
            if src_words != dst_words or read_exact(src_shp, src_words * 2) != read_exact(dst_shp, dst_words * 2):
                raise ValueError('输出几何原始记录发生变化')


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    spatial_reference, distance = read_parameters()
    for path, shape in ((WATER, 'Polygon'), (BASINS, 'Polygon'), (RIVERS, 'Polyline')):
        if not arcpy.Exists(str(path)) or arcpy.Describe(str(path)).shapeType != shape:
            raise ValueError('输入不存在或几何类型错误：' + str(path))
        if arcpy.Describe(str(path)).spatialReference.name == 'Unknown':
            raise ValueError('输入坐标系未知：' + str(path))
    work = Path(tempfile.mkdtemp(prefix='_step2_', dir=str(HERE)))
    layers = []
    try:
        with arcpy.EnvManager(overwriteOutput=True, extent=None, outputCoordinateSystem=None):
            gdb = str(work / 'scratch.gdb')
            arcpy.management.CreateFileGDB(str(work), 'scratch.gdb')
            projected_water, buffered_water, selection_buffer = [str(Path(gdb) / n) for n in
                                                               ('water_projected', 'water_buffer', 'buffer_source_crs')]
            message('Step2 buffer={} meters; EPSG={}'.format(distance, spatial_reference.factoryCode))
            project(WATER, projected_water, spatial_reference)
            arcpy.analysis.Buffer(projected_water, buffered_water, '{} Meters'.format(distance),
                                  dissolve_option='ALL', method='PLANAR')
            project(buffered_water, selection_buffer, arcpy.Describe(str(BASINS)).spatialReference)
            basin_layer = arcpy.management.MakeFeatureLayer(str(BASINS), 'step2_basins_' + work.name).getOutput(0)
            layers.append(basin_layer)
            arcpy.management.SelectLayerByLocation(basin_layer, 'INTERSECT', selection_buffer,
                                                   selection_type='NEW_SELECTION')
            seed_records = selected_records(basin_layer)
            complete_oids, complete_ids, topology_stats = complete_upstream(seed_records, BASINS)
            select_oids(basin_layer, complete_oids)
            basin_records = selected_records(basin_layer)
            if [oid for oid, _ in basin_records] != complete_oids:
                raise ValueError('完整上游流域FID选择与拓扑结果不一致')
            basin_output = work / BASIN_NAME
            raw_subset(BASINS, basin_output, basin_records, 5)
            with arcpy.da.SearchCursor(str(basin_output), ['HYBAS_ID']) as cursor:
                exported_ids = {topology_id(bid, 'HYBAS_ID') for bid, in cursor}
            if exported_ids != complete_ids:
                raise ValueError('成果HYBAS_ID集合与上游闭包不一致')
            # 融合只作空间筛选掩膜，完整流域成果保留各源要素和全部源字段。
            mask = str(Path(gdb) / 'basin_mask')
            arcpy.management.Dissolve(str(basin_output), mask)
            river_layer = arcpy.management.MakeFeatureLayer(str(RIVERS), 'step2_rivers_' + work.name).getOutput(0)
            layers.append(river_layer)
            message('Selecting global HydroRivers with complete basin mask...')
            arcpy.management.SelectLayerByLocation(river_layer, 'INTERSECT', mask,
                                                   selection_type='NEW_SELECTION')
            river_records = selected_records(river_layer) if int(arcpy.management.GetCount(river_layer)[0]) else []
            river_output = work / RIVER_NAME
            raw_subset(RIVERS, river_output, river_records, 3)
            for number, dataset in enumerate((basin_output, river_output)):
                check = str(Path(gdb) / ('geometry_check_' + str(number)))
                arcpy.management.CheckGeometry(str(dataset), check)
                if int(arcpy.management.GetCount(check)[0]):
                    problems = [(int(fid), problem) for fid, problem in
                                arcpy.da.SearchCursor(check, ['FEATURE_ID', 'PROBLEM'])]
                    message('Output geometry check: ' + json.dumps(problems, ensure_ascii=True))
                    raise ValueError('输出几何检查未通过，停止发布；未自动修复以保持源几何')
            area = sum(geometry.getArea('GEODESIC', 'SQUAREKILOMETERS') for geometry, in
                       arcpy.da.SearchCursor(str(basin_output), ['SHAPE@']))
            # 所有校验通过后才替换成果；删除仅限两个明确的同名旧成果。
            for dataset in (basin_output, river_output):
                final = HERE / dataset.name
                if arcpy.Exists(str(final)):
                    arcpy.management.Delete(str(final))
                for suffix in ('.shp', '.shx', '.dbf', '.prj', '.cpg', '.sbn', '.sbx'):
                    file = dataset.with_suffix(suffix)
                    if file.exists():
                        shutil.copy2(file, final.with_suffix(suffix))
                if int(arcpy.management.GetCount(str(final))[0]) != len(basin_records if dataset == basin_output else river_records):
                    raise ValueError('最终成果数量校验失败')
            message(json.dumps({'buffer_m': distance, 'basins': len(basin_records),
                                'topology': topology_stats,
                                'rivers': len(river_records), 'basin_area_km2': area,
                                'geometry_check': 'passed',
                                'attributes_and_geometry': 'byte-for-byte verified'}, ensure_ascii=True))
    finally:
        for layer in reversed(layers):
            arcpy.management.Delete(layer)
        arcpy.management.ClearWorkspaceCache()
        # 只递归删除本次mkdtemp产生且位于Step2内的确定目录，不触碰源数据。
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step2_'):
            raise RuntimeError('临时目录路径校验失败，停止清理')
        shutil.rmtree(work)
        message('Temporary data removed.')


if __name__ == '__main__':
    main()
