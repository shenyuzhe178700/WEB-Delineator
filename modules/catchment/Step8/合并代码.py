# -*- coding: utf-8 -*-
"""ArcGIS Pro Step8：按原项目模块06至10的B→C→D→E规则合并。

输入：Step7基础分区、Step5带RIVER_SYS的标准河网、Step6 DEM和Step4边界。
B：按相交河长最大的河系归属基础分区，同河系融合；无河流为DIRECT。
C：重建Step7烧蚀DEM，粗化/填洼/D8/Basin形成Major Zone，按最大叠置
面积赋DIRECT分区，同Major Zone融合后转单部件。
D：河系为种子，小DIRECT沿共享边界传播收纳。首次连接要求Major Zone
属于种子实际覆盖分区，后续仅同Major Zone；不穿过大DIRECT。
E：剩余DIRECT以大单元为种子同分区收纳，剩余小单元按连通组件自成组。
优先级与原项目一致：最少邻接步数、累计共享边界最长；D再按河系编号，
E再按大种子面积和编号。仅点接触不建立邻接。面积阈值采用工作投影面积。
原DOMINANCE_WARN=0.7仅用于打印质量提示，不影响归属，不列入参数表。
原种子Major Zone有效覆盖要求>max(1平方米,种子面积的0.001)，作为固定
叠置容差。粗尺度分区为辅助约束，最终边界始终来自Step7单元融合。
输出米制WORK_EPSG坐标系；AREA_KM2为测地面积。RIVER_SYS对应Step5，
DIRECT为0；BASIN_ID为唯一编号，GROUP_ID记录收纳组，MAJOR_ID=-1表示
河系跨多个Major Zone或未获Major Zone。SOURCE=D/E记录算法阶段。
保持每个基础分区完整归属，检查面积、漏空、越界、重叠及几何再发布。
只保留成果Shapefile配套文件和本脚本；父进程在工作进程结束后删除所有
本次中间数据并随工作进程退出归还Spatial Analyst许可。
"""
from collections import defaultdict
import heapq
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import arcpy
import numpy as np
from arcpy.sa import Fill, Con, IsNull, FlowDirection, Basin

import sys as _workflow_sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_workflow_sys.path.insert(0,str(PACKAGE_ROOT))
from project_config import Workflow
CFG = Workflow()

HERE = CFG.step_dir(8)
ROOT = CFG.case_root
SMALL = CFG.result(7,'沿海流域划分.shp')
RIVERS = CFG.case_root/'Step5'/'标准河网.shp'
DEM = CFG.result(6,'沿海DEM.tif')
OUTLINE = CFG.case_root/'Step4'/'待细分沿海流域.shp'
OUTPUT = CFG.bay_name+'沿海流域合并.shp'


def log(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def count(fc):
    return int(arcpy.management.GetCount(str(fc))[0])


def area(fc, geodesic=False):
    return math.fsum(geom.getArea('GEODESIC', 'SQUAREMETERS') if geodesic else geom.area
                     for geom, in arcpy.da.SearchCursor(str(fc), ['SHAPE@']) if geom)


def field(fc, name, kind, default=None):
    if name.upper() not in {f.name.upper() for f in arcpy.ListFields(fc)}:
        arcpy.management.AddField(fc, name, kind, field_length=32 if kind == 'TEXT' else None)
    if default is not None:
        with arcpy.da.UpdateCursor(fc, [name]) as rows:
            for row in rows:
                row[0] = default
                rows.updateRow(row)


def oid_key(fc, name):
    field(fc, name, 'LONG')
    with arcpy.da.UpdateCursor(fc, ['OID@', name]) as rows:
        for row in rows:
            row[1] = row[0]
            rows.updateRow(row)


def project(source, target, sr):
    desc = arcpy.Describe(str(source))
    transforms = arcpy.ListTransformations(desc.spatialReference, sr, desc.extent)
    arcpy.management.Project(str(source), target, sr, transforms[0] if transforms else '')
    return target


def project_dem_river(g, sr):
    """与Step7一致：先创建源坐标系的纯几何GDB要素，再投影到DEM。"""
    desc = arcpy.Describe(str(RIVERS))
    arcpy.management.CreateFeatureclass(str(Path(g('river_native')).parent), 'river_native',
                                        'POLYLINE', spatial_reference=desc.spatialReference)
    with arcpy.da.SearchCursor(str(RIVERS), ['SHAPE@']) as rows, \
            arcpy.da.InsertCursor(g('river_native'), ['SHAPE@']) as output:
        for geom, in rows:
            output.insertRow((geom,))
    project(g('river_native'), g('rivers_native_dem'), sr)


def check_geometry(fc, g, label, repair=False):
    table = g(label + '_check')
    arcpy.management.CheckGeometry(fc, table)
    if count(table) and repair:
        log({'geometry_repair': label, 'issues': count(table)})
        before, before_n = area(fc), count(fc)
        arcpy.management.RepairGeometry(fc, 'KEEP_NULL', 'ESRI')
        if count(fc) != before_n or abs(area(fc) - before) > max(1.0, before * 1e-7):
            raise ValueError('几何修复改变要素数或面积超限：' + label)
        arcpy.management.CheckGeometry(fc, table)
    if count(table):
        raise ValueError('几何校验失败：' + label)


def dominant_zone(fc, zones, key, g, label):
    crossed = g(label + '_zones')
    arcpy.analysis.Intersect([fc, zones], crossed, 'ALL', None, 'INPUT')
    lengths = defaultdict(lambda: defaultdict(float))
    for uid, zid, geom in arcpy.da.SearchCursor(crossed, [key, 'MAJOR_ID', 'SHAPE@']):
        if uid is not None and zid is not None and geom and geom.area > 0:
            lengths[int(uid)][int(zid)] += geom.area
    return {uid: min(values, key=lambda zid: (-values[zid], zid)) for uid, values in lengths.items()}


def adjacency(fc, mapping, minimum, g, label):
    if not mapping:
        return {}
    lines = g(label + '_edges')
    arcpy.management.PolygonToLine(fc, lines, 'IDENTIFY_NEIGHBORS')
    shared = defaultdict(float)
    for left, right, geom in arcpy.da.SearchCursor(lines, ['LEFT_FID', 'RIGHT_FID', 'SHAPE@']):
        if left in mapping and right in mapping and left != right and geom:
            a, b = sorted((mapping[left], mapping[right]))
            shared[a, b] += geom.length
    graph = defaultdict(dict)
    for (a, b), length in shared.items():
        if length >= minimum and length > 0:
            graph[a][b] = length
            graph[b][a] = length
    log({'adjacency': label, 'edges': sum(len(n) for n in graph.values()) // 2})
    return graph


def check_step7_grid(dem, fine_basin, g):
    """以Step7原GRIDCODE回栅格，逐像元核对重建烧蚀流程与原成果一致。"""
    arcpy.conversion.PolygonToRaster(str(SMALL), 'GRIDCODE', g('step7_labels'),
                                     'CELL_CENTER', 'NONE', str(DEM))
    old, rebuilt = arcpy.Raster(g('step7_labels')), arcpy.Raster(fine_basin)
    checked, different, boundary_ties = 0, 0, 0
    boundary_geoms = [geom.projectAs(dem.spatialReference).boundary()
                      for geom, in arcpy.da.SearchCursor(str(OUTLINE), ['SHAPE@'])]
    boundary_tolerance = max(1e-9, max(dem.meanCellWidth, dem.meanCellHeight) * 1e-6)
    expected_geoms = {}
    for row in range(0, dem.height, 512):
        for col in range(0, dem.width, 512):
            width, height = min(512, dem.width - col), min(512, dem.height - row)
            lower = arcpy.Point(dem.extent.XMin + col * dem.meanCellWidth,
                                dem.extent.YMin + row * dem.meanCellHeight)
            values = arcpy.RasterToNumPyArray(dem, lower, width, height)
            valid = values != dem.noDataValue
            a = arcpy.RasterToNumPyArray(old, lower, width, height, nodata_to_value=0)
            b = arcpy.RasterToNumPyArray(rebuilt, lower, width, height, nodata_to_value=0)
            mismatch = valid & (a != b)
            if np.any(mismatch):
                locations = np.argwhere(mismatch)
                log({'grid_mismatch_sample': [
                    {'x': lower.X + (int(c) + 0.5) * dem.meanCellWidth,
                     'y': lower.Y + (height - int(r) - 0.5) * dem.meanCellHeight,
                     'step7': int(a[r, c]), 'rebuilt': int(b[r, c])}
                    for r, c in locations[:10]]})
                for r, c in locations:
                    # 原DEM掩膜采用像元中心；中心恰落边界时，转面裁剪再回
                    # 栅格可能判为NoData。仅接受经源边界和原分区双重核实的
                    # NoData边界点，不容许任何实际正编号分区变化。
                    code = int(b[r, c])
                    point = arcpy.PointGeometry(arcpy.Point(
                        lower.X + (int(c) + 0.5) * dem.meanCellWidth,
                        lower.Y + (height - int(r) - 0.5) * dem.meanCellHeight), dem.spatialReference)
                    if int(a[r, c]) == 0 and code > 0:
                        if code not in expected_geoms:
                            expected_geoms[code] = [geom for geom, in arcpy.da.SearchCursor(
                                str(SMALL), ['SHAPE@'], 'GRIDCODE = {}'.format(code))]
                        if any(geom.boundary().distanceTo(point) <= boundary_tolerance
                               for geom in expected_geoms[code]) and any(
                                geom.distanceTo(point) <= boundary_tolerance for geom in boundary_geoms):
                            boundary_ties += 1
                            continue
                    different += 1
            checked += int(valid.sum())
    log({'step7_grid_checked_cells': checked, 'different_basin_cells': different,
         'verified_mask_boundary_ties': boundary_ties})
    if different or not checked:
        raise ValueError('重建DEM分区与Step7不一致；请核对Step5/Step6及烧蚀参数，并重跑Step7')


def main(work):
    spec = importlib.util.spec_from_file_location('step8_parameters', PACKAGE_ROOT/'workflow_parameters.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    keys = ('WORK_EPSG', 'STEP7_BURN_DEPTH_M', 'STEP8_COARSEN_FACTOR',
            'STEP8_SMALL_AREA_KM2', 'STEP8_MIN_SHARED_BOUNDARY_M')
    p = reader.load_parameters(required=keys)
    factor, cutoff, minimum = p[keys[2]], p[keys[3]] * 1e6, p[keys[4]]
    if type(factor) is not int or factor < 1 or cutoff <= 0 or minimum <= 0:
        raise ValueError('粗化倍数须为正整数，面积阈值与共享边界阈值须为正数')
    sr = arcpy.SpatialReference(p['WORK_EPSG'])
    if sr.type != 'Projected' or sr.metersPerUnit != 1:
        raise ValueError('工作投影须为米制投影')
    for source in (SMALL, RIVERS, DEM, OUTLINE):
        if not arcpy.Exists(str(source)) or arcpy.Describe(str(source)).spatialReference.name == 'Unknown':
            raise ValueError('输入缺失或坐标系未知：' + str(source))
    if 'RIVER_SYS' not in {f.name.upper() for f in arcpy.ListFields(str(RIVERS))}:
        raise ValueError('Step5缺少RIVER_SYS，请先运行已编号的Step5')
    if any(int(rid or 0) <= 0 for rid, in arcpy.da.SearchCursor(str(RIVERS), ['RIVER_SYS'])):
        raise ValueError('标准河网存在未编号河段')
    if not count(SMALL) or not count(RIVERS):
        raise ValueError('基础分区和标准河网须非空')
    status = arcpy.CheckExtension('Spatial')
    if status not in ('Available', 'CheckedOut'):
        raise RuntimeError('Spatial Analyst许可不可用：' + status)
    if status == 'Available':
        arcpy.CheckOutExtension('Spatial')
    with arcpy.EnvManager(overwriteOutput=True, extent=None, mask=None, snapRaster=None,
                          cellSize=None, outputCoordinateSystem=None, addOutputsToMap=False,
                          pyramid='NONE', rasterStatistics='NONE'):
        arcpy.management.CreateFileGDB(str(work), 'scratch.gdb')
        g = lambda name: str(work / 'scratch.gdb' / name)
        log({'parameters': {key: p[key] for key in keys}, 'stage': 'B river attribution'})
        basins = project(SMALL, g('base'), sr)
        rivers = project(RIVERS, g('rivers'), sr)
        check_geometry(basins, g, 'base', repair=True)
        field(basins, 'BASIN_KEY', 'LONG')
        with arcpy.da.UpdateCursor(basins, ['BASIN_ID', 'BASIN_KEY']) as rows:
            for row in rows:
                row[1] = row[0]
                rows.updateRow(row)
        arcpy.analysis.Intersect([basins, rivers], g('river_crossed'), 'ALL', None, 'LINE')
        river_lengths = defaultdict(lambda: defaultdict(float))
        for bid, rid, geom in arcpy.da.SearchCursor(g('river_crossed'), ['BASIN_KEY', 'RIVER_SYS', 'SHAPE@']):
            if bid is not None and rid is not None and geom:
                length = geom.getLength('GEODESIC', 'METERS')
                if length > 0:
                    river_lengths[int(bid)][int(rid)] += length
        for name, kind in [('RIVER_SYS', 'LONG'), ('DOM_RATIO', 'DOUBLE'), ('BTYPE', 'TEXT')]:
            field(basins, name, kind)
        low, river_base, direct_base = 0, 0, 0
        with arcpy.da.UpdateCursor(basins, ['BASIN_KEY', 'RIVER_SYS', 'DOM_RATIO', 'BTYPE']) as rows:
            for row in rows:
                values = river_lengths.get(int(row[0]), {})
                if values:
                    rid = min(values, key=lambda key: (-values[key], key))
                    ratio = values[rid] / math.fsum(values.values())
                    row[1:] = [rid, ratio, 'RIVER']
                    low += int(ratio < 0.7)
                    river_base += 1
                else:
                    row[1:] = [0, 0.0, 'DIRECT']
                    direct_base += 1
                rows.updateRow(row)
        arcpy.analysis.Select(basins, g('b_river'), 'RIVER_SYS > 0')
        arcpy.management.Dissolve(g('b_river'), g('river_seed'), ['RIVER_SYS'], multi_part='MULTI_PART')
        arcpy.analysis.Select(basins, g('b_direct'), 'RIVER_SYS = 0')
        log({'river_base_units': river_base, 'direct_base_units': direct_base,
             'river_system_seeds': count(g('river_seed')), 'dominance_below_0_7': low})

        log({'stage': 'C rebuild burn and coarse Major Zones'})
        dem = arcpy.Raster(str(DEM))
        with arcpy.EnvManager(snapRaster=str(DEM), cellSize=str(DEM), extent=str(DEM),
                              outputCoordinateSystem=dem.spatialReference):
            Fill(str(DEM)).save(g('filled'))
            project_dem_river(g, dem.spatialReference)
            field(g('rivers_native_dem'), 'BURN_VAL', 'SHORT', 1)
            arcpy.conversion.PolylineToRaster(g('rivers_native_dem'), 'BURN_VAL', g('river_grid'),
                                              'MAXIMUM_LENGTH', 'NONE', str(DEM))
            Con(IsNull(g('river_grid')), arcpy.Raster(g('filled')),
                arcpy.Raster(g('filled')) - p['STEP7_BURN_DEPTH_M']).save(g('burned'))
            FlowDirection(g('burned'), 'NORMAL', None, 'D8').save(g('fine_flow'))
            Basin(g('fine_flow')).save(g('fine_basin'))
            check_step7_grid(dem, g('fine_basin'), g)
        cell = '{} {}'.format(dem.meanCellWidth * factor, dem.meanCellHeight * factor)
        arcpy.management.Resample(g('burned'), g('coarse'), cell, 'BILINEAR')
        coarse = arcpy.Raster(g('coarse'))
        with arcpy.EnvManager(snapRaster=g('coarse'), cellSize=g('coarse'), extent=g('coarse'),
                              outputCoordinateSystem=dem.spatialReference):
            Fill(g('coarse')).save(g('coarse_filled'))
            FlowDirection(g('coarse_filled'), 'NORMAL', None, 'D8').save(g('coarse_flow'))
            Basin(g('coarse_flow')).save(g('coarse_basin'))
            arcpy.conversion.RasterToPolygon(g('coarse_basin'), g('coarse_polys'),
                                             'NO_SIMPLIFY', 'VALUE', 'SINGLE_OUTER_PART')
        project(g('coarse_polys'), g('major_projected'), sr)
        project(OUTLINE, g('outline'), sr)
        arcpy.analysis.Clip(g('major_projected'), g('outline'), g('major'))
        zones = g('major')
        field(zones, 'MAJOR_ID', 'LONG')
        with arcpy.da.UpdateCursor(zones, ['gridcode', 'MAJOR_ID']) as rows:
            for row in rows:
                row[1] = int(row[0])
                rows.updateRow(row)
        direct = g('b_direct')
        ranking = dominant_zone(direct, zones, 'BASIN_KEY', g, 'c_direct')
        field(direct, 'MAJOR_ID', 'LONG', -1)
        with arcpy.da.UpdateCursor(direct, ['BASIN_KEY', 'MAJOR_ID']) as rows:
            for row in rows:
                row[1] = ranking.get(int(row[0]), -1)
                rows.updateRow(row)
        arcpy.management.Dissolve(direct, g('c_groups'), ['MAJOR_ID'], multi_part='MULTI_PART')
        arcpy.management.MultipartToSinglepart(g('c_groups'), g('c_direct'))
        check_geometry(g('c_direct'), g, 'c_direct', repair=True)
        log({'major_zones': count(zones), 'coarse_grid': [coarse.width, coarse.height],
             'c_direct_units': count(g('c_direct')), 'direct_without_major': direct_base - len(ranking)})

        log({'stage': 'D river absorption'})
        river = g('river_seed')
        direct = g('c_direct')
        for fc, kind in ((river, 'RIVER'), (direct, 'DIRECT')):
            field(fc, 'BTYPE', 'TEXT', kind)
            field(fc, 'RIVER_SYS', 'LONG', 0 if kind == 'DIRECT' else None)
            field(fc, 'MAJOR_ID', 'LONG', -1 if kind == 'RIVER' else None)
        oid_key(river, 'RIV_KEY')
        field(zones, 'MZONE', 'LONG')
        arcpy.management.CalculateField(zones, 'MZONE', '!MAJOR_ID!', 'PYTHON3')
        arcpy.analysis.Intersect([river, zones], g('seed_zones'), 'ALL', None, 'INPUT')
        seed_areas = {rid: geom.area for rid, geom in arcpy.da.SearchCursor(river, ['RIV_KEY', 'SHAPE@'])}
        seed_majors = defaultdict(set)
        for rid, zid, geom in arcpy.da.SearchCursor(g('seed_zones'), ['RIV_KEY', 'MZONE', 'SHAPE@']):
            if rid is not None and zid is not None and geom and geom.area > max(1, seed_areas[rid] * 0.001):
                seed_majors[int(rid)].add(int(zid))
        arcpy.management.Merge([river, direct], g('d_units'))
        units_fc = g('d_units')
        oid_key(units_fc, 'UNIT_ID')
        field(units_fc, 'STATUS', 'TEXT')
        units, mapping = {}, {}
        for oid, uid, kind, rid, zid, geom, rkey in arcpy.da.SearchCursor(
                units_fc, ['OID@', 'UNIT_ID', 'BTYPE', 'RIVER_SYS', 'MAJOR_ID', 'SHAPE@', 'RIV_KEY']):
            units[uid] = {'type': kind, 'sys': int(rid or 0), 'major': int(zid if zid is not None else -1),
                          'area': geom.area, 'rkey': rkey}
            mapping[oid] = uid
        graph = adjacency(units_fc, mapping, minimum, g, 'd')
        best, heap, covers = {}, [], {}
        for uid, data in units.items():
            if data['type'] == 'RIVER' and data['sys'] > 0:
                covers[uid] = seed_majors.get(data['rkey'], set())
                heapq.heappush(heap, (0, 0.0, data['sys'], uid))
        while heap:
            hops, negshared, system, source = heapq.heappop(heap)
            if hops > 0 and best.get(source) != (hops, negshared, system):
                continue
            for nxt, shared in graph.get(source, {}).items():
                nd, sd = units[nxt], units[source]
                if nd['type'] != 'DIRECT' or nd['area'] > cutoff or nd['major'] < 0:
                    continue
                if sd['type'] == 'RIVER':
                    if nd['major'] not in covers[source]:
                        continue
                elif nd['major'] != sd['major']:
                    continue
                proposal = (hops + 1, negshared - shared, system)
                if nxt not in best or proposal < best[nxt]:
                    best[nxt] = proposal
                    heapq.heappush(heap, (*proposal, nxt))
        with arcpy.da.UpdateCursor(units_fc, ['UNIT_ID', 'BTYPE', 'RIVER_SYS', 'STATUS']) as rows:
            for row in rows:
                uid = row[0]
                if units[uid]['type'] == 'RIVER':
                    row[3] = 'RIVER_SEED'
                elif uid in best:
                    row[1:4] = ['RIVER', best[uid][2], 'ABSORBED']
                else:
                    row[3] = 'ISOLATED_SMALL' if units[uid]['area'] <= cutoff else 'KEEP_DIRECT'
                rows.updateRow(row)
        arcpy.analysis.Select(units_fc, g('d_river_units'), "BTYPE = 'RIVER'")
        arcpy.management.Dissolve(g('d_river_units'), g('d_river'), ['RIVER_SYS'], multi_part='MULTI_PART')
        arcpy.analysis.Select(units_fc, g('d_direct'), "BTYPE = 'DIRECT'")
        log({'d_absorbed_c_units': len(best), 'd_remaining_direct': count(g('d_direct'))})

        log({'stage': 'E direct absorption'})
        fc = g('d_direct')
        oid_key(fc, 'E_KEY')
        # 避免Intersect同名MAJOR_ID后缀冲突，用MZONE字段读取重新赋值结果。
        arcpy.management.DeleteField(fc, 'MAJOR_ID')
        ranking = dominant_zone(fc, zones, 'E_KEY', g, 'e_direct')
        field(fc, 'MAJOR_ID', 'LONG', -1)
        field(fc, 'FINAL_GRP', 'LONG', 0)
        units, mapping = {}, {}
        with arcpy.da.UpdateCursor(fc, ['OID@', 'E_KEY', 'MAJOR_ID', 'SHAPE@']) as rows:
            for row in rows:
                row[2] = ranking.get(row[1], -1)
                units[row[1]] = {'major': row[2], 'area': row[3].area}
                mapping[row[0]] = row[1]
                rows.updateRow(row)
        graph = adjacency(fc, mapping, minimum, g, 'e')
        seeds = sorted((uid for uid, data in units.items() if data['area'] > cutoff),
                       key=lambda uid: (-units[uid]['area'], uid))
        seed_id = {uid: index for index, uid in enumerate(seeds, 1)}
        best, heap = {}, []
        for uid in seeds:
            heapq.heappush(heap, (0, 0.0, -units[uid]['area'], seed_id[uid], uid))
        while heap:
            hops, negshare, negsize, rootid, source = heapq.heappop(heap)
            if source not in seed_id and best.get(source) != (hops, negshare, negsize, rootid):
                continue
            for nxt, shared in graph.get(source, {}).items():
                if units[nxt]['area'] > cutoff or units[nxt]['major'] < 0:
                    continue
                if units[nxt]['major'] != units[source]['major']:
                    continue
                proposal = (hops + 1, negshare - shared, negsize, rootid)
                if nxt not in best or proposal < best[nxt]:
                    best[nxt] = proposal
                    heapq.heappush(heap, (*proposal, nxt))
        remaining = set(units) - set(seed_id) - set(best)
        component_ids, component_count = {}, 0
        for start in sorted(remaining):
            if start in component_ids:
                continue
            component_count += 1
            group_id = len(seeds) + component_count
            pending = [start]
            while pending:
                uid = pending.pop()
                if uid in component_ids:
                    continue
                component_ids[uid] = group_id
                pending.extend(nxt for nxt in graph.get(uid, {}) if nxt in remaining
                               and nxt not in component_ids and units[nxt]['major'] == units[uid]['major'])
        with arcpy.da.UpdateCursor(fc, ['E_KEY', 'FINAL_GRP', 'STATUS']) as rows:
            for row in rows:
                uid = row[0]
                if uid in seed_id:
                    row[1:] = [seed_id[uid], 'DIRECT_SEED']
                elif uid in best:
                    row[1:] = [best[uid][3], 'ABSORBED']
                else:
                    row[1:] = [component_ids[uid], 'ISOLATED_SMALL']
                rows.updateRow(row)
        arcpy.management.Dissolve(fc, g('e_groups'), ['MAJOR_ID', 'FINAL_GRP'], multi_part='MULTI_PART')
        arcpy.management.MultipartToSinglepart(g('e_groups'), g('e_direct'))
        log({'e_large_seeds': len(seeds), 'e_absorbed_c_units': len(best),
             'isolated_small_components': component_count, 'e_direct_polygons': count(g('e_direct'))})

        log({'stage': 'Final validation'})
        arcpy.management.CreateFeatureclass(str(work / 'scratch.gdb'), 'result', 'POLYGON', spatial_reference=sr)
        fields = [('BASIN_ID', 'LONG'), ('BTYPE', 'TEXT'), ('RIVER_SYS', 'LONG'),
                  ('MAJOR_ID', 'LONG'), ('GROUP_ID', 'LONG'), ('AREA_KM2', 'DOUBLE'), ('SOURCE', 'TEXT')]
        for name, kind in fields:
            field(g('result'), name, kind)
        serial = 0
        with arcpy.da.InsertCursor(g('result'), ['SHAPE@'] + [name for name, _ in fields]) as output:
            for geom, rid in arcpy.da.SearchCursor(g('d_river'), ['SHAPE@', 'RIVER_SYS']):
                serial += 1
                output.insertRow((geom, serial, 'RIVER', int(rid), -1, int(rid),
                                  geom.getArea('GEODESIC', 'SQUAREKILOMETERS'), 'D'))
            for geom, major, group in arcpy.da.SearchCursor(g('e_direct'), ['SHAPE@', 'MAJOR_ID', 'FINAL_GRP']):
                serial += 1
                output.insertRow((geom, serial, 'DIRECT', 0, int(major), int(group),
                                  geom.getArea('GEODESIC', 'SQUAREKILOMETERS'), 'E'))
        staged = work / OUTPUT
        arcpy.management.CopyFeatures(g('result'), str(staged))
        check_geometry(str(staged), g, 'result', repair=True)
        with arcpy.da.UpdateCursor(str(staged), ['AREA_KM2', 'SHAPE@']) as rows:
            for row in rows:
                if row[1] is None or row[1].area <= 0:
                    raise ValueError('最终输出含空或零面积几何')
                row[0] = row[1].getArea('GEODESIC', 'SQUAREKILOMETERS')
                rows.updateRow(row)
        arcpy.management.Dissolve(basins, g('expected_union'))
        arcpy.management.Dissolve(str(staged), g('actual_union'))
        arcpy.analysis.Erase(g('expected_union'), g('actual_union'), g('missing'))
        arcpy.analysis.Erase(g('actual_union'), g('expected_union'), g('outside'))
        expected_area, sum_area = area(basins), area(str(staged))
        missing, outside = area(g('missing')), area(g('outside'))
        overlap = max(0.0, sum_area - area(g('actual_union')))
        tolerance = max(1.0, expected_area * 1e-7)
        if max(missing, outside, overlap, abs(sum_area - expected_area)) > tolerance:
            raise ValueError('合并覆盖或面积校验失败：' + str((missing, outside, overlap, sum_area - expected_area)))
        if abs(area(str(staged), True) - area(SMALL, True)) > tolerance:
            raise ValueError('测地总面积与Step7不一致')
        # 每个基础单元必须完整分配到一个成果分区，不允许重复归属或被切分。
        arcpy.analysis.Intersect([basins, str(staged)], g('ownership_check'), 'ALL', None, 'INPUT')
        assigned_area = defaultdict(lambda: defaultdict(float))
        # BASIN_ID是双方同名字段，使用输出FID字段作为明确的成果关联。
        fid_name = 'FID_' + staged.stem
        names = {f.name.upper(): f.name for f in arcpy.ListFields(g('ownership_check'))}
        if fid_name.upper() not in names:
            raise ValueError('成果归属检查缺少输出FID字段')
        for bid, oid, geom in arcpy.da.SearchCursor(g('ownership_check'), ['BASIN_KEY', names[fid_name.upper()], 'SHAPE@']):
            if geom and geom.area > 0:
                assigned_area[int(bid)][int(oid)] += geom.area
        for bid, geom in arcpy.da.SearchCursor(basins, ['BASIN_KEY', 'SHAPE@']):
            matches = assigned_area.get(int(bid), {})
            local_tolerance = max(0.01, geom.area * 1e-6)
            if not matches or abs(max(matches.values()) - geom.area) > local_tolerance \
                    or math.fsum(matches.values()) - max(matches.values()) > local_tolerance:
                raise ValueError('基础分区没有完整唯一归属：' + str(bid))
        ids = [bid for bid, in arcpy.da.SearchCursor(str(staged), ['BASIN_ID'])]
        if sorted(ids) != list(range(1, len(ids) + 1)):
            raise ValueError('最终BASIN_ID不唯一或不连续')
        arcpy.management.AddSpatialIndex(str(staged))
        final = HERE / OUTPUT
        if arcpy.Exists(str(final)):
            if not arcpy.TestSchemaLock(str(final)):
                raise RuntimeError('旧Step8成果被锁定，请释放锁后重新运行')
            arcpy.management.Delete(str(final))
        for suffix in ('.shp', '.shx', '.dbf', '.prj', '.cpg', '.sbn', '.sbx'):
            file = staged.with_suffix(suffix)
            if file.exists():
                shutil.copy2(file, final.with_suffix(suffix))
        if count(final) != serial:
            raise ValueError('最终成果数量核对失败')
        log({'output': str(final), 'input_base_units': count(SMALL), 'final_units': count(final),
             'river_units': count(g('d_river')), 'direct_units': count(g('e_direct')),
             'area_km2': area(str(final), True) / 1e6, 'missing_m2': missing, 'outside_m2': outside,
             'overlap_m2': overlap, 'planar_area_change_m2': sum_area - expected_area,
             'base_ownership': 'passed', 'geometry': 'passed', 'coverage': 'passed'})
        arcpy.management.ClearWorkspaceCache()


def run_isolated():
    executable = Path(sys.executable)
    if executable.name.lower() not in ('python.exe', 'python'):
        executable = Path(arcpy.GetInstallInfo()['InstallDir']) / 'bin' / 'Python' / 'envs' / 'arcgispro-py3' / 'python.exe'
    HERE.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='_step8_', dir=str(HERE)))
    try:
        result = subprocess.run([str(executable), '-B', str(Path(__file__).resolve()), '--worker', str(work)], check=False)
    finally:
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step8_'):
            raise RuntimeError('临时目录路径校验失败')
        shutil.rmtree(work)
        log({'temporary_data': 'removed'})
    if result.returncode:
        raise RuntimeError('Step8子进程失败：' + str(result.returncode))
    log({'worker_exit': result.returncode, 'spatial_license_after_worker': arcpy.CheckExtension('Spatial')})


if __name__ == '__main__':
    if '--worker' in sys.argv:
        main(Path(sys.argv[sys.argv.index('--worker') + 1]))
    else:
        run_isolated()
