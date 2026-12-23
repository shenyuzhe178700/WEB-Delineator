# -*- coding: utf-8 -*-
"""ArcGIS Pro Step5：Step4流域覆盖源完整标准河流长度>=90%时选中。

参考原模块03_extract_rivers.py，以GEODESIC测地长度计算：
覆盖比例 = 河流与Step4全部流域合并范围的交线长度 / 源完整河流长度。
先融合流域，避免重叠区重复计长；分子、分母采用同一工作坐标系和长度算法。
达到阈值（含90%）后输出完整源河流，不裁断、不分段。
随后参考05_river_system.py，按严格INTERSECT连通分量识别独立河系，
无额外Snap距离，按河系测地总长度降序编号；等长时按最小源FID排序。
新增RIVER_SYS（河系编号）、SYS_NSEG（河段数）、SYS_LEN_KM（总河长）。
保留源坐标系、完整源几何、全部源字段及特殊DBF数值/文字编码原始记录。
普通导出可能改变字段定义，因此按所选源FID复制SHP/SHX/DBF记录并核对。
系统FID在输出中重新编号。输入源记录对应异常或几何异常直接报错。
只有零长度/空几何不参与比例计算，运行窗口会报告其数量。
参数表项目配置.json中的parameters：WORK_EPSG、STEP5_RIVER_COVER_RATIO=0.9。
更改parameters对应数值并保存JSON后可重新运行；阈值以小数填写，例如95%填写0.95。
中间数据只在本次临时目录中生成，finally清理；仅替换同名标准河网成果。
在ArcGIS Pro Python环境直接运行，无需Spatial Analyst。
"""
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
from collections import defaultdict

import arcpy

import sys as _workflow_sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_workflow_sys.path.insert(0,str(PACKAGE_ROOT))
from project_config import Workflow
CFG = Workflow()

HERE = CFG.step_dir(5)
BASINS = CFG.case_root/'Step4'/'待细分沿海流域.shp'
RIVERS = CFG.sources['standard_rivers']
OUTPUT_NAME = '标准河网.shp'


def log(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def count(fc):
    return int(arcpy.management.GetCount(str(fc))[0])


def transformation(source_sr, target_sr, extent):
    choices = arcpy.ListTransformations(source_sr, target_sr, extent)
    return choices[0] if choices else ''


def project(source, target, sr):
    desc = arcpy.Describe(str(source))
    arcpy.management.Project(str(source), str(target), sr,
                             transformation(desc.spatialReference, sr, desc.extent))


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
        if any(struct.unpack_from('<i', h, 32)[0] != 3 for h in (shp_header, shx_header)):
            raise ValueError('输入须为标准二维Polyline Shapefile')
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
            if struct.unpack_from('<i', content)[0] != 3:
                raise ValueError('命中记录不是有效Polyline')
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


def number_river_systems(source, g, sr):
    """先仅用临时几何判连通，再扩展DBF，源字段描述符及属性字节原样保留。"""
    projected = g('numbering_rivers')
    arcpy.management.CreateFeatureclass(str(Path(projected).parent), Path(projected).name,
                                        'POLYLINE', spatial_reference=sr)
    arcpy.management.AddField(projected, 'SRC_OID', 'LONG')
    desc = arcpy.Describe(str(source))
    transform = transformation(desc.spatialReference, sr, desc.extent)
    lengths = {}
    with arcpy.da.SearchCursor(str(source), ['OID@', 'SHAPE@']) as rows, \
            arcpy.da.InsertCursor(projected, ['SRC_OID', 'SHAPE@']) as output:
        for oid, geom in rows:
            metric = geom.projectAs(sr, transform) if transform else geom.projectAs(sr)
            lengths[int(oid)] = metric.getLength('GEODESIC', 'KILOMETERS')
            output.insertRow((int(oid), metric))
    mapping = dict(arcpy.da.SearchCursor(projected, ['OID@', 'SRC_OID']))
    parents = {sid: sid for sid in lengths}

    def find(sid):
        while parents[sid] != sid:
            parents[sid] = parents[parents[sid]]
            sid = parents[sid]
        return sid

    edges = set()
    if lengths:
        arcpy.analysis.SpatialJoin(projected, projected, g('self_join'), 'JOIN_ONE_TO_MANY',
                                    'KEEP_ALL', match_option='INTERSECT')
        for left, right in arcpy.da.SearchCursor(g('self_join'), ['TARGET_FID', 'JOIN_FID']):
            if left not in mapping or right not in mapping:
                raise ValueError('河网自连接出现未知河段')
            a, b = mapping[left], mapping[right]
            edges.add(tuple(sorted((a, b))))
            ra, rb = find(a), find(b)
            parents[max(ra, rb)] = min(ra, rb)
    groups = defaultdict(list)
    for sid in sorted(lengths):
        groups[find(sid)].append(sid)
    totals = {root: math.fsum(lengths[sid] for sid in members) for root, members in groups.items()}
    ordered = sorted(groups, key=lambda root: (-totals[root], min(groups[root])))
    annotations = {sid: (rank, len(groups[root]), totals[root])
                   for rank, root in enumerate(ordered, 1) for sid in groups[root]}
    # 独立图遍历复核每个编号内连通，并确保相交的河段不会被分到不同编号。
    neighbors = {sid: set() for sid in lengths}
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
        if annotations[a][0] != annotations[b][0]:
            raise ValueError('相交河段编号不一致')
    for members in groups.values():
        visited, pending = set(), [members[0]]
        while pending:
            sid = pending.pop()
            if sid not in visited:
                visited.add(sid)
                pending.extend(neighbors[sid] - visited)
        if visited != set(members):
            raise ValueError('同编号河段不连通')

    target = source.with_name('numbered.shp')
    for suffix in ('.shp', '.shx', '.prj', '.cpg', '.sbn', '.sbx'):
        if source.with_suffix(suffix).exists():
            shutil.copy2(source.with_suffix(suffix), target.with_suffix(suffix))
    definitions = [('RIVER_SYS', 'N', 10, 0), ('SYS_NSEG', 'N', 10, 0), ('SYS_LEN_KM', 'F', 20, 10)]
    with source.with_suffix('.dbf').open('rb') as original:
        prefix = bytearray(read_exact(original, 32))
        n, header_len, record_len = struct.unpack_from('<IHH', prefix, 4)
        descriptors = read_exact(original, header_len - 32)
        if descriptors[-1:] != b'\r' or (header_len - 33) % 32 or n != len(annotations):
            raise ValueError('DBF结构或河段数量异常')
        names = [descriptors[i:i+11].split(b'\0')[0].decode('ascii').upper()
                 for i in range(0, len(descriptors)-1, 32)]
        if any(name in names for name, _, _, _ in definitions):
            raise ValueError('源数据已含同名河系字段，不覆盖源属性')
        added = bytearray()
        offset = record_len
        for name, kind, width, decimals in definitions:
            descriptor = bytearray(32)
            descriptor[:len(name)] = name.encode('ascii')
            descriptor[11] = ord(kind)
            struct.pack_into('<I', descriptor, 12, offset)
            descriptor[16], descriptor[17] = width, decimals
            added.extend(descriptor)
            offset += width
        struct.pack_into('<HH', prefix, 8, header_len + len(added), offset)
        with target.with_suffix('.dbf').open('wb') as output:
            output.write(prefix + descriptors[:-1] + added + b'\r')
            for oid in range(n):
                original_record = read_exact(original, record_len)
                rank, segments, length = annotations[oid]
                text = ['{:d}'.format(rank), '{:d}'.format(segments), '{:.10f}'.format(length)]
                fields = []
                for value, (_, _, width, _) in zip(text, definitions):
                    if len(value) > width:
                        raise ValueError('河系字段超出DBF宽度')
                    fields.append(value.rjust(width).encode('ascii'))
                output.write(original_record + b''.join(fields))
            output.write(b'\x1a')
    # 扩展属性后再次核对源字段定义及每条原属性记录，几何文件逐字节相同。
    with source.with_suffix('.dbf').open('rb') as original, target.with_suffix('.dbf').open('rb') as output:
        original.seek(32)
        output.seek(32)
        if read_exact(original, header_len - 33) != read_exact(output, header_len - 33):
            raise ValueError('河系编号改变了源字段定义')
        original.seek(header_len)
        output.seek(header_len + len(added))
        for _ in range(n):
            if read_exact(original, record_len) != read_exact(output, offset)[:record_len]:
                raise ValueError('河系编号改变了源属性记录')
    for suffix in ('.shp', '.shx', '.prj'):
        if source.with_suffix(suffix).read_bytes() != target.with_suffix(suffix).read_bytes():
            raise ValueError('河系编号改变了源几何或坐标系')
    original_fields = [(f.name, f.type, f.length, f.precision, f.scale) for f in arcpy.ListFields(str(source))
                       if f.type not in ('OID', 'Geometry')]
    numbered_fields = [(f.name, f.type, f.length, f.precision, f.scale) for f in arcpy.ListFields(str(target))
                       if f.type not in ('OID', 'Geometry')]
    if numbered_fields[:-3] != original_fields or [f[0] for f in numbered_fields[-3:]] != [d[0] for d in definitions]:
        raise ValueError('编号后的ArcGIS字段定义校验失败')
    seen = set()
    with arcpy.da.SearchCursor(str(target), ['OID@', 'RIVER_SYS', 'SYS_NSEG', 'SYS_LEN_KM']) as rows:
        for oid, rank, segments, length in rows:
            expected = annotations[int(oid)]
            if (rank, segments) != expected[:2] or abs(length - expected[2]) > 1e-9:
                raise ValueError('河系编号读回校验失败')
            seen.add(int(oid))
    if seen != set(annotations):
        raise ValueError('编号后的河段不完整')
    stats = {'river_systems': len(groups), 'isolated_single_segment_systems': sum(len(m) == 1 for m in groups.values()),
             'numbering': 'INTERSECT components; descending GEODESIC total length',
             'system_lengths_km': [totals[root] for root in ordered]}
    log(stats)
    return target, stats


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('step5_parameters', PACKAGE_ROOT/'workflow_parameters.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    params = reader.load_parameters(required=('WORK_EPSG', 'STEP5_RIVER_COVER_RATIO'))
    epsg, threshold = params['WORK_EPSG'], params['STEP5_RIVER_COVER_RATIO']
    if type(epsg) is not int or type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError('工作投影须为整数EPSG，覆盖阈值须为0至1之间的正数')
    sr = arcpy.SpatialReference(epsg)
    if sr.type != 'Projected' or sr.metersPerUnit != 1:
        raise ValueError('工作投影必须为米制投影')
    for path, shape in ((BASINS, 'Polygon'), (RIVERS, 'Polyline')):
        if not arcpy.Exists(str(path)) or arcpy.Describe(str(path)).shapeType != shape:
            raise ValueError('输入不存在或几何类型错误：' + str(path))
        if arcpy.Describe(str(path)).spatialReference.name == 'Unknown':
            raise ValueError('输入坐标系未知：' + str(path))
    work = Path(tempfile.mkdtemp(prefix='_step5_', dir=str(HERE)))
    layer = None
    try:
        with arcpy.EnvManager(overwriteOutput=True, extent=None, outputCoordinateSystem=None, addOutputsToMap=False):
            arcpy.management.CreateFileGDB(str(work), 'scratch.gdb')
            g = lambda name: str(work / 'scratch.gdb' / name)
            # 仅拷贝流域几何，不通过投影/融合工具重写源属性。
            desc = arcpy.Describe(str(BASINS))
            arcpy.management.CreateFeatureclass(str(work / 'scratch.gdb'), 'basins_native', 'POLYGON',
                                                spatial_reference=desc.spatialReference)
            with arcpy.da.SearchCursor(str(BASINS), ['SHAPE@']) as rows, \
                    arcpy.da.InsertCursor(g('basins_native'), ['SHAPE@']) as output:
                for geom, in rows:
                    if geom is None or geom.pointCount == 0:
                        raise ValueError('输入流域存在空几何')
                    output.insertRow((geom,))
            basin_count = count(BASINS)
            if basin_count:
                project(g('basins_native'), g('basins_projected'), sr)
                arcpy.management.Dissolve(g('basins_projected'), g('basin_union'))
                with arcpy.da.SearchCursor(g('basin_union'), ['SHAPE@']) as cursor:
                    basin_union = next(cursor)[0]
                native_sr = arcpy.Describe(str(RIVERS)).spatialReference
                project(g('basin_union'), g('basins_river_crs'), native_sr)
                layer = arcpy.management.MakeFeatureLayer(str(RIVERS), 'step5_rivers_' + work.name).getOutput(0)
                selected_layer = arcpy.management.SelectLayerByLocation(layer, 'INTERSECT', g('basins_river_crs'),
                                                                        selection_type='NEW_SELECTION').getOutput(0)
                # 立即冻结空间选择的源FID；后续游标显式按FID读取源数据，避免
                # Layer对象在Describe/投影查询后丢失选择状态而遍历全国河网。
                selected_fids = arcpy.da.Describe(selected_layer).get('FIDSet')
                if selected_fids is None:
                    raise ValueError('空间选择未产生可验证的FID集合')
                candidate_oids = sorted(int(oid) for oid in selected_fids)
                candidate_count = count(selected_layer)
                if len(candidate_oids) != candidate_count or len(set(candidate_oids)) != candidate_count:
                    raise ValueError('空间选择数量与FID集合不一致')
                transform = transformation(native_sr, sr, arcpy.Describe(layer).extent)
                log({'coverage_threshold': threshold, 'basins': basin_count, 'spatial_candidates': candidate_count,
                     'length_method': 'GEODESIC', 'output_geometry': 'complete source lines'})
                records, ratios = [], []
                degenerate, processed = 0, 0
                oid_field = arcpy.AddFieldDelimiters(str(RIVERS), arcpy.Describe(str(RIVERS)).OIDFieldName)
                for start in range(0, candidate_count, 500):
                    batch = candidate_oids[start:start + 500]
                    where = '{} IN ({})'.format(oid_field, ','.join(str(oid) for oid in batch))
                    with arcpy.da.SearchCursor(str(RIVERS), ['OID@', 'SHAPE@'], where_clause=where) as rows:
                      for oid, geom in rows:
                        processed += 1
                        if oid not in batch:
                            raise ValueError('游标读取了空间选择之外的源FID')
                        if geom is None or geom.pointCount == 0:
                            degenerate += 1
                            continue
                        metric = geom.projectAs(sr, transform) if transform else geom.projectAs(sr)
                        whole = metric.getLength('GEODESIC', 'METERS')
                        if whole <= 0:
                            degenerate += 1
                            continue
                        covered = metric.intersect(basin_union, 2).getLength('GEODESIC', 'METERS')
                        ratio = covered / whole
                        if not math.isfinite(ratio) or ratio < 0 or ratio > 1 + 1e-6:
                            raise ValueError('覆盖比例异常，源FID={}，比例={}'.format(oid, ratio))
                        if ratio >= threshold:
                            e = geom.extent
                            records.append((int(oid), (e.XMin, e.YMin, e.XMax, e.YMax)))
                            ratios.append(min(ratio, 1.0))
                        if processed % 500 == 0:
                            log({'processed': processed, 'selected': len(records)})
                if processed != candidate_count:
                    raise ValueError('游标读取数量与空间选择数量不一致')
                records.sort()
                if len({oid for oid, _ in records}) != len(records):
                    raise ValueError('命中源FID重复')
            else:
                records, ratios, candidate_count, degenerate = [], [], 0, 0
                log({'empty_input_basins': True})
            staged = work / OUTPUT_NAME
            field_count = lossless_subset(RIVERS, staged, records)
            staged, system_stats = number_river_systems(staged, g, sr)
            if records:
                arcpy.management.CheckGeometry(str(staged), g('geometry_check'))
                if count(g('geometry_check')):
                    log({'geometry_errors': list(arcpy.da.SearchCursor(g('geometry_check'), ['FEATURE_ID', 'PROBLEM']))})
                    raise ValueError('输出几何检查失败；不自动修改源几何')
            final = HERE / OUTPUT_NAME
            if arcpy.Exists(str(final)):
                if not arcpy.TestSchemaLock(str(final)):
                    raise RuntimeError('旧成果被锁定，请释放锁后重新运行')
                arcpy.management.Delete(str(final))
            for suffix in ('.shp', '.shx', '.dbf', '.prj', '.cpg', '.sbn', '.sbx'):
                file = staged.with_suffix(suffix)
                if file.exists():
                    shutil.copy2(file, final.with_suffix(suffix))
            if count(final) != len(records):
                raise ValueError('最终成果数量校验失败')
            log({'selected_rivers': len(records), 'spatial_candidates': candidate_count,
                 'excluded_candidates': candidate_count - len(records), 'zero_length_or_null': degenerate,
                 'minimum_selected_ratio': min(ratios) if ratios else None,
                 'source_attribute_fields': field_count, 'geometry_and_attributes': 'byte-for-byte verified'})
            log({'river_systems': system_stats['river_systems'], 'added_fields': ['RIVER_SYS', 'SYS_NSEG', 'SYS_LEN_KM']})
    finally:
        if layer is not None:
            arcpy.management.Delete(layer)
        arcpy.management.ClearWorkspaceCache()
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step5_'):
            raise RuntimeError('临时目录路径校验失败')
        shutil.rmtree(work)
        log({'temporary_data': 'removed'})


if __name__ == '__main__':
    main()
