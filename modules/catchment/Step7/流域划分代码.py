# -*- coding: utf-8 -*-
"""ArcGIS Pro Step7：标准河网约束DEM的基础汇水分区。

遵循原模块04_dem_delineation.py：Fill -> 河网Burn-in -> D8 NORMAL ->
Basin -> 按原DEM有效像元SetNull -> RasterToPolygon NO_SIMPLIFY ->
Clip到Step4原流域边界 -> 单部件基础汇水区。不按河系进行后续合并。
输入Step5标准河网、Step6沿海DEM，Step4待细分沿海流域仅作边界约束。
保留源DEM的坐标系、像元大小和格网；标准河网投影到DEM坐标系栅格化。
参数表只新增STEP7_BURN_DEPTH_M，默认50米，0可作为不烧蚀的对照。
烧蚀降低河流像元高程；填洼在烧蚀之前执行，顺序与原方法一致。
输出字段：BASIN_ID为单部件分区唯一编号；GRIDCODE为原Basin栅格分区值
（同一栅格分区可被边界切成多个单部件）；AREA_KM2为实际测地面积。
校验DEM有效像元完整覆盖、河网栅格命中、成果面积/重叠/越界及几何有效。
只有本次临时目录存放中间数据，父进程finally在工作进程退出后删除。
Step7仅保留成果Shapefile
配套文件与本代码。需Spatial Analyst许可，在独立Python进程中执行并随
进程结束归还许可，避免本机CheckInExtension接口异常退出问题。
"""
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import arcpy
from arcpy.sa import Fill, Con, IsNull, FlowDirection, Basin, SetNull

import sys as _workflow_sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_workflow_sys.path.insert(0,str(PACKAGE_ROOT))
from project_config import Workflow
CFG = Workflow()

HERE = CFG.step_dir(7)
DEM = CFG.result(6,'沿海DEM.tif')
RIVERS = CFG.case_root/'Step5'/'标准河网.shp'
MASK = CFG.case_root/'Step4'/'待细分沿海流域.shp'
OUTPUT_NAME = CFG.bay_name+'沿海流域划分.shp'


def log(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def count(path):
    return int(arcpy.management.GetCount(str(path))[0])


def project_geometry(source, target, g, label, sr):
    desc = arcpy.Describe(str(source))
    native = g(label + '_native')
    arcpy.management.CreateFeatureclass(str(Path(native).parent), Path(native).name,
                                        desc.shapeType.upper(), spatial_reference=desc.spatialReference)
    with arcpy.da.SearchCursor(str(source), ['SHAPE@']) as rows, \
            arcpy.da.InsertCursor(native, ['SHAPE@']) as output:
        for geom, in rows:
            if geom is None or geom.pointCount == 0:
                raise ValueError('输入含空几何：' + str(source))
            output.insertRow((geom,))
    transforms = arcpy.ListTransformations(desc.spatialReference, sr, desc.extent)
    arcpy.management.Project(native, target, sr, transforms[0] if transforms else '')


def valid_array(values, nodata):
    valid = np.ones(values.shape, dtype=bool) if nodata is None else values != nodata
    if np.issubdtype(values.dtype, np.floating):
        valid &= np.isfinite(values)
    return valid


def validate_rasters(dem, basin_path, river_path, flow_path):
    basin, river, flow = [arcpy.Raster(path) for path in (basin_path, river_path, flow_path)]
    for raster in (basin, river, flow):
        if raster.width != dem.width or raster.height != dem.height:
            raise ValueError('中间栅格尺寸与原DEM不一致')
        if raster.spatialReference.factoryCode != dem.spatialReference.factoryCode:
            raise ValueError('中间栅格坐标系改变')
        for a, b in zip((raster.extent.XMin, raster.extent.YMin, raster.meanCellWidth, raster.meanCellHeight),
                        (dem.extent.XMin, dem.extent.YMin, dem.meanCellWidth, dem.meanCellHeight)):
            if abs(a - b) > 1e-12:
                raise ValueError('中间栅格格网未与原DEM对齐')
    valid_total, assigned_total, burned_total, undefined_flow = 0, 0, 0, 0
    labels = set()
    for row in range(0, dem.height, 512):
        for col in range(0, dem.width, 512):
            width, height = min(512, dem.width - col), min(512, dem.height - row)
            lower = arcpy.Point(dem.extent.XMin + col * dem.meanCellWidth, dem.extent.YMin + row * dem.meanCellHeight)
            source = arcpy.RasterToNumPyArray(dem, lower, width, height)
            # 文件GDB栅格的NoData元数据值可能与NumPy默认替代值不同。
            # 分区/河网/流向有效值均为正数，显式将NoData读为0，避免误判。
            values = arcpy.RasterToNumPyArray(basin, lower, width, height, nodata_to_value=0)
            river_values = arcpy.RasterToNumPyArray(river, lower, width, height, nodata_to_value=0)
            flow_values = arcpy.RasterToNumPyArray(flow, lower, width, height, nodata_to_value=0)
            valid = valid_array(source, dem.noDataValue)
            assigned = values != 0
            if np.any(valid != assigned):
                log({'unassigned_valid_cells': int(np.count_nonzero(valid & ~assigned)),
                     'assigned_nodata_cells': int(np.count_nonzero(~valid & assigned))})
                raise ValueError('Basin结果未完整覆盖原DEM有效区，或覆盖了原NoData区')
            if np.any(values[assigned] <= 0):
                raise ValueError('Basin分区编号非正整数')
            valid_total += int(valid.sum())
            assigned_total += int(assigned.sum())
            burned_total += int(np.count_nonzero(valid & (river_values == 1)))
            undefined_flow += int(np.count_nonzero(valid & ~np.isin(flow_values, [1, 2, 4, 8, 16, 32, 64, 128])))
            labels.update(int(value) for value in np.unique(values[assigned]))
    if not valid_total or not burned_total:
        raise ValueError('DEM没有有效像元或标准河网未命中DEM有效区')
    stats = {'dem_valid_cells': valid_total, 'basin_assigned_cells': assigned_total,
             'river_burn_cells': burned_total, 'raster_basin_count': len(labels),
             'undefined_d8_cells': undefined_flow, 'pixel_coverage': 'passed'}
    log(stats)
    del basin, river, flow
    return labels, stats


def total_area(path):
    return sum(geom.getArea('GEODESIC', 'SQUAREMETERS') for geom, in arcpy.da.SearchCursor(path, ['SHAPE@']))


def validate_vectors(output, expected, g):
    arcpy.management.CheckGeometry(str(output), g('geometry_check'))
    if count(g('geometry_check')):
        log({'geometry_errors': list(arcpy.da.SearchCursor(g('geometry_check'), ['FEATURE_ID', 'PROBLEM']))})
        raise ValueError('输出几何检查失败')
    arcpy.management.Dissolve(str(output), g('output_union'))
    arcpy.analysis.Erase(expected, g('output_union'), g('missing_area'))
    arcpy.analysis.Erase(g('output_union'), expected, g('outside_area'))
    expected_area = total_area(expected)
    area_sum, union_area = total_area(str(output)), total_area(g('output_union'))
    missing, outside = total_area(g('missing_area')), total_area(g('outside_area'))
    overlap = max(0.0, area_sum - union_area)
    # 容许转面/裁剪时的坐标量化误差；远小于本区域一个DEM像元面积。
    tolerance = max(1.0, expected_area * 1e-7)
    if expected_area <= 0 or max(missing, outside, overlap, abs(area_sum - expected_area)) > tolerance:
        raise ValueError('分区覆盖/越界/重叠检查失败：{}'.format((missing, outside, overlap, area_sum, expected_area)))
    ids = [int(bid) for bid, in arcpy.da.SearchCursor(str(output), ['BASIN_ID'])]
    if sorted(ids) != list(range(1, len(ids) + 1)):
        raise ValueError('BASIN_ID不唯一或不连续')
    result = {'polygon_units': len(ids), 'area_km2': area_sum / 1e6, 'missing_area_m2': missing,
              'outside_area_m2': outside, 'overlap_area_m2': overlap, 'vector_coverage': 'passed',
              'geometry_check': 'passed'}
    log(result)
    return result


def main(work):
    HERE.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('step7_parameters', PACKAGE_ROOT/'workflow_parameters.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    params = reader.load_parameters(required=('STEP7_BURN_DEPTH_M',))
    depth = params['STEP7_BURN_DEPTH_M']
    if type(depth) not in (int, float) or not math.isfinite(depth) or depth < 0:
        raise ValueError('河网烧蚀深度须为有限非负数')
    for path in (DEM, RIVERS, MASK):
        if not arcpy.Exists(str(path)) or arcpy.Describe(str(path)).spatialReference.name == 'Unknown':
            raise ValueError('输入不存在或坐标系未知：' + str(path))
    if arcpy.Describe(str(RIVERS)).shapeType != 'Polyline' or not count(RIVERS):
        raise ValueError('标准河网须为非空线数据')
    if arcpy.Describe(str(MASK)).shapeType != 'Polygon' or not count(MASK):
        raise ValueError('边界须为非空面数据')
    status = arcpy.CheckExtension('Spatial')
    if status not in ('Available', 'CheckedOut'):
        raise RuntimeError('Spatial Analyst许可不可用：' + status)
    if status == 'Available':
        arcpy.CheckOutExtension('Spatial')
    try:
        dem = arcpy.Raster(str(DEM))
        if dem.bandCount != 1:
            raise ValueError('DEM须为单波段')
        with arcpy.EnvManager(overwriteOutput=True, snapRaster=str(DEM), cellSize=str(DEM), extent=str(DEM),
                              outputCoordinateSystem=dem.spatialReference, mask=None, pyramid='NONE',
                              rasterStatistics='NONE', compression='LZW', addOutputsToMap=False):
            arcpy.management.CreateFileGDB(str(work), 'scratch.gdb')
            g = lambda name: str(work / 'scratch.gdb' / name)
            log({'stage': 'Fill', 'burn_depth_m': depth, 'rivers': count(RIVERS),
                 'grid': [dem.width, dem.height], 'epsg': dem.spatialReference.factoryCode})
            Fill(str(DEM)).save(g('filled'))
            project_geometry(RIVERS, g('river_projected'), g, 'river', dem.spatialReference)
            arcpy.management.AddField(g('river_projected'), 'BURN_VAL', 'SHORT')
            arcpy.management.CalculateField(g('river_projected'), 'BURN_VAL', '1', 'PYTHON3')
            arcpy.conversion.PolylineToRaster(g('river_projected'), 'BURN_VAL', g('river_grid'),
                                              'MAXIMUM_LENGTH', 'NONE', str(DEM))
            log({'stage': 'Burn-in and D8'})
            Con(IsNull(g('river_grid')), arcpy.Raster(g('filled')),
                arcpy.Raster(g('filled')) - depth).save(g('burned'))
            FlowDirection(g('burned'), 'NORMAL', None, 'D8').save(g('flow'))
            log({'stage': 'Basin'})
            Basin(g('flow')).save(g('basin_raw'))
            SetNull(IsNull(str(DEM)), g('basin_raw')).save(g('basin_valid'))
            labels, raster_stats = validate_rasters(dem, g('basin_valid'), g('river_grid'), g('flow'))
            log({'stage': 'RasterToPolygon and Clip'})
            arcpy.conversion.RasterToPolygon(g('basin_valid'), g('basin_polygons'), 'NO_SIMPLIFY', 'VALUE', 'SINGLE_OUTER_PART')
            project_geometry(MASK, g('mask_projected'), g, 'mask', dem.spatialReference)
            arcpy.management.Dissolve(g('mask_projected'), g('mask_union'))
            arcpy.analysis.Clip(g('basin_polygons'), g('mask_union'), g('clipped'))
            arcpy.management.MultipartToSinglepart(g('clipped'), g('single_parts'))
            if not count(g('single_parts')):
                raise ValueError('流域划分为空')
            # 明确字段含义，去掉地理处理产生的临时Id、ORIG_FID等字段。
            arcpy.management.CreateFeatureclass(str(work / 'scratch.gdb'), 'result', 'POLYGON', spatial_reference=dem.spatialReference)
            arcpy.management.AddField(g('result'), 'BASIN_ID', 'LONG')
            arcpy.management.AddField(g('result'), 'GRIDCODE', 'LONG')
            arcpy.management.AddField(g('result'), 'AREA_KM2', 'DOUBLE')
            with arcpy.da.SearchCursor(g('single_parts'), ['gridcode', 'SHAPE@']) as rows, \
                    arcpy.da.InsertCursor(g('result'), ['BASIN_ID', 'GRIDCODE', 'AREA_KM2', 'SHAPE@']) as output:
                for unit_id, (gridcode, geom) in enumerate(rows, 1):
                    if int(gridcode) not in labels or geom is None or geom.pointCount == 0:
                        raise ValueError('矢量分区编号与Basin栅格不对应或几何为空')
                    area = geom.getArea('GEODESIC', 'SQUAREKILOMETERS')
                    if area <= 0:
                        raise ValueError('分区面积非正数')
                    output.insertRow((unit_id, int(gridcode), area, geom))
            # 独立生成原DEM有效区足迹，经同一边界裁剪作为预期覆盖范围。
            SetNull(IsNull(str(DEM)), 1).save(g('dem_footprint'))
            arcpy.conversion.RasterToPolygon(g('dem_footprint'), g('footprint_polygons'), 'NO_SIMPLIFY', 'VALUE', 'SINGLE_OUTER_PART')
            arcpy.analysis.Clip(g('footprint_polygons'), g('mask_union'), g('expected_coverage'))
            staged = work / OUTPUT_NAME
            arcpy.management.CopyFeatures(g('result'), str(staged))
            arcpy.management.CheckGeometry(str(staged), g('pre_geometry_check'))
            if count(g('pre_geometry_check')):
                log({'repair_geometry': list(arcpy.da.SearchCursor(g('pre_geometry_check'), ['FEATURE_ID', 'PROBLEM']))})
                # 栅格转面和边界裁剪可能产生自相交；保留空几何供后续检查，
                # 不静默删除要素，修复后仍须通过完整覆盖和面积校验。
                arcpy.management.RepairGeometry(str(staged), 'KEEP_NULL', 'ESRI')
                arcpy.management.MultipartToSinglepart(str(staged), g('repaired_parts'))
                arcpy.management.Delete(str(staged))
                arcpy.management.CopyFeatures(g('repaired_parts'), str(staged))
                arcpy.management.DeleteField(str(staged), ['BASIN_ID', 'GRIDCODE', 'AREA_KM2'], 'KEEP_FIELDS')
            with arcpy.da.UpdateCursor(str(staged), ['BASIN_ID', 'AREA_KM2', 'SHAPE@']) as rows:
                for unit_id, row in enumerate(rows, 1):
                    if row[2] is None or row[2].getArea('GEODESIC', 'SQUAREMETERS') <= 0:
                        raise ValueError('最终分区为空或面积非正数')
                    row[0] = unit_id
                    row[1] = row[2].getArea('GEODESIC', 'SQUAREKILOMETERS')
                    rows.updateRow(row)
            arcpy.management.AddSpatialIndex(str(staged))
            vector_stats = validate_vectors(staged, g('expected_coverage'), g)
            final = HERE / OUTPUT_NAME
            if arcpy.Exists(str(final)):
                if not arcpy.TestSchemaLock(str(final)):
                    raise RuntimeError('旧成果被锁定，请释放锁后重新运行')
                arcpy.management.Delete(str(final))
            for suffix in ('.shp', '.shx', '.dbf', '.prj', '.cpg', '.sbn', '.sbx'):
                file = staged.with_suffix(suffix)
                if file.exists():
                    shutil.copy2(file, final.with_suffix(suffix))
            if count(final) != vector_stats['polygon_units']:
                raise ValueError('最终成果数量检查失败')
            log({'output': str(final), 'burn_depth_m': depth, **raster_stats, **vector_stats})
            del dem
    finally:
        arcpy.management.ClearWorkspaceCache()
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step7_'):
            raise RuntimeError('临时目录路径校验失败')
        # Raster对象/异常栈可能暂时持有GDB锁，父进程在本进程退出后清理。
        log({'temporary_data': 'parent cleanup after worker exit'})


def run_isolated():
    executable = Path(sys.executable)
    if executable.name.lower() not in ('python.exe', 'python'):
        executable = Path(arcpy.GetInstallInfo()['InstallDir']) / 'bin' / 'Python' / 'envs' / 'arcgispro-py3' / 'python.exe'
    if not executable.is_file():
        raise RuntimeError('未找到ArcGIS Pro Python解释器')
    HERE.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='_step7_', dir=str(HERE)))
    try:
        result = subprocess.run([str(executable), '-B', str(Path(__file__).resolve()), '--worker', str(work)], check=False)
    finally:
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step7_'):
            raise RuntimeError('临时目录路径校验失败')
        shutil.rmtree(work)
        log({'temporary_data': 'removed'})
    if result.returncode:
        raise RuntimeError('流域划分子进程失败，退出码：{}'.format(result.returncode))
    log({'worker_exit': result.returncode, 'spatial_license_after_worker': arcpy.CheckExtension('Spatial')})


if __name__ == '__main__':
    if '--worker' in sys.argv:
        main(Path(sys.argv[sys.argv.index('--worker') + 1]))
    else:
        run_isolated()
