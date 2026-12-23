# -*- coding: utf-8 -*-
"""ArcGIS Pro Step4：入海末级河流延长线未进入湾水体 -> 待细分沿海流域。

字段依据HydroRIVERS技术文档：NEXT_DOWN=0表示网络终点，联合ENDORHEIC=0
排除内流终点。HYBAS_L12关联HydroBASINS的HYBAS_ID。
https://data.hydrosheds.org/file/technical-documentation/HydroRIVERS_TechDoc_v10.pdf
输入：Step3修正河网/修正流域、现成水体面，Step2未裁河网作方向参照。
通过Step2原有NEXT_DOWN连接核实原线顶点流向。对Step3裁剪后的multipart
线，按在原线上的里程定位最下游剩余端点，沿其最后一段方向只向下游延长。
仅延长线进入水体内部才命中；单点接触和沿水体边界重合不算进入。
有任意一条入海河流未命中，就选其HYBAS_L12所指流域（不是整组MAIN_BAS
或全部上游，也不以延长线穿过的其他流域关联）。重复流域去重。
输出完整Step3流域，原几何和全部原属性记录逐字节保留，不新增属性字段。
若某未命中河流的HYBAS_L12不存在于Step3，报错说明，不猜测或静默遗漏。
参数来自项目配置.json：WORK_EPSG、STEP4_RIVER_EXTEND_M。只新增延长距离。
所有诊断信息打印到运行窗口；中间数据在finally清理，不保存延长线。
"""
from collections import Counter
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

HERE = CFG.step_dir(4)
BASINS = CFG.result(3,'流域_初筛_修正.shp')
RIVERS = CFG.result(3,'河网_初筛_修正.shp')
REFERENCE = CFG.result(2,'河网_初筛.shp')
WATER = CFG.water
OUTPUT_NAME = '待细分沿海流域.shp'


def log(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def integer_id(value):
    if value is None or not math.isfinite(value) or value < 0 or value != int(value) or value > 2**53:
        raise ValueError('源编号不是精确整数：{}'.format(value))
    return int(value)


def point_distance(a, b):
    return math.hypot(a.X - b.X, a.Y - b.Y)


def flow_direction(references):
    """用原有拓扑接点核实方向，不假设修正后线的first/lastPoint流向。"""
    votes = Counter()
    for rid, (down, geom) in references.items():
        if down not in references:
            continue
        other = references[down][1]
        first = min(point_distance(geom.firstPoint, other.firstPoint), point_distance(geom.firstPoint, other.lastPoint))
        last = min(point_distance(geom.lastPoint, other.firstPoint), point_distance(geom.lastPoint, other.lastPoint))
        if first <= 0.1 < last:
            votes['first'] += 1
        elif last <= 0.1 < first:
            votes['last'] += 1
    if not votes or len(votes) != 1:
        raise ValueError('源河网顶点流向不一致或无法通过NEXT_DOWN验证：{}'.format(dict(votes)))
    log({'source_direction_votes': dict(votes)})
    return next(iter(votes))


def extend_terminal(geometry, reference, downstream_end, distance, sr):
    if reference.partCount != 1:
        raise ValueError('源参照河段不是单段线，不能可靠恢复末端方向')
    candidates = []
    for part in geometry:
        pieces, points = [], []
        for point in part:
            if point is None:
                if points:
                    pieces.append(points)
                points = []
            elif not points or point_distance(points[-1], point) > 1e-8:
                points.append(point)
        if points:
            pieces.append(points)
        for points in pieces:
            if len(points) < 2:
                continue
            for tip, previous in ((points[0], points[1]), (points[-1], points[-2])):
                station = reference.measureOnLine(arcpy.PointGeometry(tip, sr), False)
                # 原线顶点流向经拓扑核实；downstream为first时原线里程越小越下游。
                score = station if downstream_end == 'last' else -station
                nearest, _, gap, _ = reference.queryPointAndDistance(arcpy.PointGeometry(tip, sr), False)
                if gap > 0.1:
                    raise ValueError('修正河流端点偏离对应源河段超过数值容差')
                candidates.append((score, tip, previous))
    if not candidates:
        raise ValueError('入海河流无有效末端线段')
    _, tip, previous = max(candidates, key=lambda item: item[0])
    dx, dy = tip.X - previous.X, tip.Y - previous.Y
    length = math.hypot(dx, dy)
    far = arcpy.Point(tip.X + distance * dx / length, tip.Y + distance * dy / length)
    extension = arcpy.Polyline(arcpy.Array([tip, far]), sr)
    if abs(extension.length - distance) > 0.01:
        raise ValueError('延长距离检查失败')
    return extension


def read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError('输入Shapefile文件被截断')
    return data


def lossless_subset(source, target, oids):
    """筛选完整面，保留特殊DBF字段定义和数值原始记录；支持空结果。"""
    with source.open('rb') as shp, source.with_suffix('.shx').open('rb') as shx, \
            source.with_suffix('.dbf').open('rb') as dbf, target.open('wb') as out_shp, \
            target.with_suffix('.shx').open('wb') as out_shx, target.with_suffix('.dbf').open('wb') as out_dbf:
        shp_header, shx_header = bytearray(read_exact(shp, 100)), bytearray(read_exact(shx, 100))
        prefix = read_exact(dbf, 32)
        n, header_len, record_len = struct.unpack_from('<IHH', prefix, 4)
        header = bytearray(prefix + read_exact(dbf, header_len - 32))
        if struct.unpack_from('<i', shp_header, 32)[0] != 5 or source.with_suffix('.shx').stat().st_size != 100 + n * 8:
            raise ValueError('输入须为二维Polygon且SHP/DBF记录一致')
        struct.pack_into('<I', header, 4, len(oids))
        out_dbf.write(header)
        out_shp.write(shp_header)
        out_shx.write(shx_header)
        offset_words = 50
        bounds = [math.inf, math.inf, -math.inf, -math.inf]
        expected_records = []
        for index, oid in enumerate(oids):
            if not 0 <= oid < n:
                raise ValueError('源FID越界')
            shx.seek(100 + oid * 8)
            offset, words = struct.unpack('>ii', read_exact(shx, 8))
            shp.seek(offset * 2)
            if struct.unpack('>ii', read_exact(shp, 8)) != (oid + 1, words):
                raise ValueError('FID与源物理记录不对应')
            content = read_exact(shp, words * 2)
            if struct.unpack_from('<i', content)[0] != 5:
                raise ValueError('源所选记录非有效Polygon')
            x0, y0, x1, y1 = struct.unpack_from('<4d', content, 4)
            bounds = [min(bounds[0], x0), min(bounds[1], y0), max(bounds[2], x1), max(bounds[3], y1)]
            dbf.seek(header_len + oid * record_len)
            attrs = read_exact(dbf, record_len)
            if attrs[:1] != b' ':
                raise ValueError('源属性记录标记为删除')
            out_shp.write(struct.pack('>ii', index + 1, words))
            out_shp.write(content)
            out_shx.write(struct.pack('>ii', offset_words, words))
            out_dbf.write(attrs)
            expected_records.append((content, attrs))
            offset_words += 4 + words
        if not oids:
            bounds = [0.0] * 4
        for h, f, words in ((shp_header, out_shp, offset_words), (shx_header, out_shx, 50 + len(oids) * 4)):
            struct.pack_into('>i', h, 24, words)
            struct.pack_into('<4d', h, 36, *bounds)
            f.seek(0)
            f.write(h)
        out_dbf.write(b'\x1a')
    for suffix in ('.prj', '.cpg'):
        if source.with_suffix(suffix).exists():
            shutil.copy2(source.with_suffix(suffix), target.with_suffix(suffix))
    if oids:
        arcpy.management.AddSpatialIndex(str(target))
    with target.open('rb') as shp, target.with_suffix('.dbf').open('rb') as dbf:
        shp.seek(100)
        if read_exact(dbf, header_len) != header:
            raise ValueError('输出DBF字段描述改变')
        for index, (content, attrs) in enumerate(expected_records):
            if struct.unpack('>ii', read_exact(shp, 8)) != (index + 1, len(content) // 2) or read_exact(shp, len(content)) != content:
                raise ValueError('输出几何记录改变')
            if read_exact(dbf, record_len) != attrs:
                raise ValueError('输出属性记录改变')
    fields = lambda p: [(f.name, f.type, f.length, f.precision, f.scale) for f in arcpy.ListFields(str(p)) if f.type not in ('OID', 'Geometry')]
    if fields(source) != fields(target) or int(arcpy.management.GetCount(str(target))[0]) != len(oids):
        raise ValueError('ArcGIS输出字段/记录数不一致')


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('step4_parameters', PACKAGE_ROOT/'workflow_parameters.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    params = reader.load_parameters(required=('WORK_EPSG', 'STEP4_RIVER_EXTEND_M'))
    epsg, distance = params['WORK_EPSG'], params['STEP4_RIVER_EXTEND_M']
    if type(epsg) is not int or type(distance) not in (float, int) or distance <= 0:
        raise ValueError('工作投影须为整数EPSG，延长距离须为正数')
    sr = arcpy.SpatialReference(epsg)
    if sr.type != 'Projected' or sr.metersPerUnit != 1:
        raise ValueError('工作坐标系须为米制投影')
    for source in (BASINS, RIVERS, REFERENCE, WATER):
        if not arcpy.Exists(str(source)) or arcpy.Describe(str(source)).spatialReference.name == 'Unknown':
            raise ValueError('输入不存在或坐标系未知：' + str(source))
    work = Path(tempfile.mkdtemp(prefix='_step4_', dir=str(HERE)))
    try:
        with arcpy.EnvManager(overwriteOutput=True, extent=None, outputCoordinateSystem=None, addOutputsToMap=False):
            references = {}
            with arcpy.da.SearchCursor(str(REFERENCE), ['HYRIV_ID', 'NEXT_DOWN', 'SHAPE@']) as cursor:
                for rid, down, geom in cursor:
                    rid = integer_id(rid)
                    if rid in references:
                        raise ValueError('参照河流HYRIV_ID重复')
                    references[rid] = (integer_id(down), geom.projectAs(sr))
            direction = flow_direction(references)
            with arcpy.da.SearchCursor(str(WATER), ['SHAPE@']) as cursor:
                water_parts = [geom.projectAs(sr) for geom, in cursor]
            if not water_parts:
                raise ValueError('水体为空')
            water = water_parts[0]
            for piece in water_parts[1:]:
                water = water.union(piece)
            basin_oids = {}
            with arcpy.da.SearchCursor(str(BASINS), ['OID@', 'HYBAS_ID']) as cursor:
                for oid, bid in cursor:
                    bid = integer_id(bid)
                    if bid in basin_oids:
                        raise ValueError('流域HYBAS_ID重复')
                    basin_oids[bid] = int(oid)
            rows, failed_basins = [], set()
            with arcpy.da.SearchCursor(str(RIVERS), ['HYRIV_ID', 'NEXT_DOWN', 'ENDORHEIC', 'HYBAS_L12', 'SHAPE@']) as cursor:
                for rid, down, endo, bid, geom in cursor:
                    if integer_id(down) != 0 or integer_id(endo) != 0:
                        continue
                    rid, bid = integer_id(rid), integer_id(bid)
                    if rid not in references:
                        raise ValueError('修正河流找不到Step2方向参照：{}'.format(rid))
                    extension = extend_terminal(geom.projectAs(sr), references[rid][1], direction, distance, sr)
                    interior = extension.intersect(water, 2).difference(water.boundary())
                    entered = interior.length > 0.01
                    rows.append({'HYRIV_ID': rid, 'HYBAS_L12': bid, 'extension_entered_bay': entered,
                                 'inside_length_m': interior.length, 'basin_in_step3': bid in basin_oids})
                    if not entered:
                        failed_basins.add(bid)
            log({'extend_m': distance, 'outlet_count': len(rows), 'outlets': rows})
            missing = sorted(failed_basins - set(basin_oids))
            if missing:
                raise ValueError('未入湾河流对应流域在Step3已被剔除，无法完整输出：{}'.format(missing))
            selected_oids = sorted(basin_oids[bid] for bid in failed_basins)
            staged = work / OUTPUT_NAME
            lossless_subset(BASINS, staged, selected_oids)
            output_ids = {integer_id(bid) for bid, in arcpy.da.SearchCursor(str(staged), ['HYBAS_ID'])}
            if output_ids != failed_basins:
                raise ValueError('成果流域编号与延长线判定不一致')
            if selected_oids:
                arcpy.management.CreateFileGDB(str(work), 'check.gdb')
                check = str(work / 'check.gdb' / 'geometry_check')
                arcpy.management.CheckGeometry(str(staged), check)
                if int(arcpy.management.GetCount(check)[0]):
                    raise ValueError('输出几何检查失败')
            final = HERE / OUTPUT_NAME
            if arcpy.Exists(str(final)):
                if not arcpy.TestSchemaLock(str(final)):
                    raise RuntimeError('旧成果被锁定，请释放后重新运行')
                arcpy.management.Delete(str(final))
            for suffix in ('.shp', '.shx', '.dbf', '.prj', '.cpg', '.sbn', '.sbx'):
                file = staged.with_suffix(suffix)
                if file.exists():
                    shutil.copy2(file, final.with_suffix(suffix))
            if int(arcpy.management.GetCount(str(final))[0]) != len(selected_oids):
                raise ValueError('最终成果数量校验失败')
            log({'outlets': len(rows), 'entered_bay': sum(row['extension_entered_bay'] for row in rows),
                 'not_entered_bay': sum(not row['extension_entered_bay'] for row in rows),
                 'selected_basins': len(failed_basins), 'selected_hybas_ids': sorted(failed_basins),
                 'geometry_and_attributes': 'byte-for-byte verified'})
    finally:
        arcpy.management.ClearWorkspaceCache()
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step4_'):
            raise RuntimeError('临时目录路径异常')
        shutil.rmtree(work)
        log({'temporary_data': 'removed'})


if __name__ == '__main__':
    main()
