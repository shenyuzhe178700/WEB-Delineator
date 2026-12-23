# -*- coding: utf-8 -*-
"""ArcGIS Pro Step6：按Step4待细分沿海流域掩膜提取全国DEM。

输入路径由本脚本所在目录推导；全国DEM路径见DEM_SOURCE。
掩膜投影至DEM坐标系并融合，ExtractByMask采用INSIDE（像元中心在掩膜内）。
保持源DEM坐标系、像元大小、格网对齐、像元类型和高程值，不另设工作投影、
分辨率或重采样参数。掩膜外像元为NoData；保留源数据内部已有的NoData。
输出为无损LZW GeoTIFF，坐标信息包含在TIFF内部；不另留统计/金字塔文件。
依赖Spatial Analyst许可。校验格网、有效像元与对应源值、掩膜内外分布后
才替换同名成果。临时数据均在本次工作目录内，finally删除。
提取在独立ArcGIS Pro Python进程中执行，许可随该进程结束归还；本机
Pro环境CheckInExtension会异常终止进程，因此不在主进程显式调用该接口。
最终Step6仅保留三沙湾沿海DEM.tif和本脚本。直接在ArcGIS Pro Python执行。
"""
import filecmp
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import arcpy
from arcpy.sa import ExtractByMask

import sys as _workflow_sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_workflow_sys.path.insert(0,str(PACKAGE_ROOT))
from project_config import Workflow
CFG = Workflow()

HERE = CFG.step_dir(6)
BASINS = CFG.case_root/'Step4'/'待细分沿海流域.shp'
DEM_SOURCE = CFG.sources['dem']
OUTPUT_NAME = CFG.bay_name+'沿海DEM.tif'


def log(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def validate_output(path, source, mask_fc, work):
    """分块核对每个输出像元，避免一次读取大型DEM到内存。"""
    raster = arcpy.Raster(str(path))
    if raster.spatialReference.exportToString() != source.spatialReference.exportToString():
        raise ValueError('输出坐标系与源DEM不一致')
    if raster.bandCount != source.bandCount or raster.pixelType != source.pixelType:
        raise ValueError('输出波段数或像元类型改变')
    if abs(raster.meanCellWidth - source.meanCellWidth) > 1e-12 or abs(raster.meanCellHeight - source.meanCellHeight) > 1e-12:
        raise ValueError('输出像元大小改变')
    dx, dy = raster.meanCellWidth, raster.meanCellHeight
    offsets = ((raster.extent.XMin - source.extent.XMin) / dx,
               (raster.extent.YMin - source.extent.YMin) / dy)
    if any(abs(value - round(value)) > 1e-6 for value in offsets):
        raise ValueError('输出格网未与源DEM对齐')
    if raster.width < 1 or raster.height < 1:
        raise ValueError('输出DEM为空')
    # 使用同样的像元中心规则独立栅格化掩膜，核对掩膜外均为NoData。
    mask_raster = str(work / 'scratch.gdb' / 'validation_mask')
    arcpy.management.AddField(mask_fc, 'MASK_VALUE', 'SHORT')
    arcpy.management.CalculateField(mask_fc, 'MASK_VALUE', '1', 'PYTHON3')
    with arcpy.EnvManager(extent=raster.extent, snapRaster=str(DEM_SOURCE), cellSize=str(DEM_SOURCE),
                          outputCoordinateSystem=source.spatialReference):
        arcpy.conversion.PolygonToRaster(mask_fc, 'MASK_VALUE', mask_raster, 'CELL_CENTER', cellsize=str(DEM_SOURCE))
    masked = arcpy.Raster(mask_raster)
    valid_total, min_value, max_value = 0, None, None
    nodata = raster.noDataValue
    for row in range(0, raster.height, 512):
        height = min(512, raster.height - row)
        y = raster.extent.YMin + row * dy
        for col in range(0, raster.width, 512):
            width = min(512, raster.width - col)
            lower_left = arcpy.Point(raster.extent.XMin + col * dx, y)
            values = arcpy.RasterToNumPyArray(raster, lower_left, width, height)
            originals = arcpy.RasterToNumPyArray(source, lower_left, width, height)
            mask_values = arcpy.RasterToNumPyArray(masked, lower_left, width, height, nodata_to_value=0)
            valid = np.ones(values.shape, dtype=bool) if nodata is None else values != nodata
            if np.issubdtype(values.dtype, np.floating):
                valid &= np.isfinite(values)
            if np.any(valid & (mask_values != 1)):
                raise ValueError('掩膜外仍有有效像元')
            if not np.array_equal(values[valid], originals[valid]):
                raise ValueError('提取后的有效像元高程与源DEM不一致')
            # 掩膜内的源有效像元必须保留，不能在提取过程中额外丢失。
            source_valid = np.ones(originals.shape, dtype=bool) if source.noDataValue is None else originals != source.noDataValue
            if np.issubdtype(originals.dtype, np.floating):
                source_valid &= np.isfinite(originals)
            if np.any((mask_values == 1) & source_valid & ~valid):
                raise ValueError('掩膜内源有效像元发生丢失')
            n = int(np.count_nonzero(valid))
            valid_total += n
            if n:
                low, high = float(values[valid].min()), float(values[valid].max())
                min_value = low if min_value is None else min(min_value, low)
                max_value = high if max_value is None else max(max_value, high)
    if not valid_total:
        raise ValueError('输出没有有效高程像元')
    result = {'coordinate_system': raster.spatialReference.name, 'epsg': raster.spatialReference.factoryCode,
              'cell_width': dx, 'cell_height': dy, 'width': raster.width, 'height': raster.height,
              'pixel_type': raster.pixelType, 'nodata': nodata, 'valid_cells': valid_total,
              'min_elevation': min_value, 'max_elevation': max_value,
              'grid_alignment': 'passed', 'mask_and_source_values': 'all pixels verified'}
    del raster, masked
    return result


def same_dem(left, right):
    """重复运行遇到只读图层锁时，相同成果可直接保留；不同成果仍须释放锁。"""
    if filecmp.cmp(str(left), str(right), shallow=False):
        return True
    a, b = arcpy.Raster(str(left)), arcpy.Raster(str(right))
    try:
        if (a.width, a.height, a.bandCount, a.pixelType, a.noDataValue, a.spatialReference.factoryCode) != \
                (b.width, b.height, b.bandCount, b.pixelType, b.noDataValue, b.spatialReference.factoryCode):
            return False
        if any(abs(x - y) > 1e-12 for x, y in zip(
                (a.extent.XMin, a.extent.YMin, a.extent.XMax, a.extent.YMax),
                (b.extent.XMin, b.extent.YMin, b.extent.XMax, b.extent.YMax))):
            return False
        for row in range(0, a.height, 512):
            for col in range(0, a.width, 512):
                point = arcpy.Point(a.extent.XMin + col * a.meanCellWidth, a.extent.YMin + row * a.meanCellHeight)
                width, height = min(512, a.width - col), min(512, a.height - row)
                if not np.array_equal(arcpy.RasterToNumPyArray(a, point, width, height),
                                      arcpy.RasterToNumPyArray(b, point, width, height), equal_nan=True):
                    return False
        return True
    finally:
        del a, b


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    for source in (BASINS, DEM_SOURCE):
        if not arcpy.Exists(str(source)):
            raise FileNotFoundError('输入不存在：' + str(source))
        if arcpy.Describe(str(source)).spatialReference.name == 'Unknown':
            raise ValueError('输入坐标系未知：' + str(source))
    if arcpy.Describe(str(BASINS)).shapeType != 'Polygon' or int(arcpy.management.GetCount(str(BASINS))[0]) == 0:
        raise ValueError('Step4掩膜须为非空面数据')
    status = arcpy.CheckExtension('Spatial')
    if status not in ('Available', 'CheckedOut'):
        raise RuntimeError('Spatial Analyst许可不可用：' + status)
    checked_out_here = status == 'Available'
    if checked_out_here:
        arcpy.CheckOutExtension('Spatial')
    work = None
    try:
        work = Path(tempfile.mkdtemp(prefix='_step6_', dir=str(HERE)))
        raster = arcpy.Raster(str(DEM_SOURCE))
        if raster.bandCount != 1:
            raise ValueError('DEM应为单波段栅格')
        log({'source_dem': str(DEM_SOURCE), 'mask': str(BASINS),
             'source_pixel_type': raster.pixelType, 'source_cell_size': [raster.meanCellWidth, raster.meanCellHeight]})
        with arcpy.EnvManager(overwriteOutput=True, outputCoordinateSystem=raster.spatialReference,
                              snapRaster=str(DEM_SOURCE), cellSize=str(DEM_SOURCE), mask=None, extent=None,
                              compression='LZW', pyramid='NONE', rasterStatistics='NONE', addOutputsToMap=False):
            arcpy.management.CreateFileGDB(str(work), 'scratch.gdb')
            g = lambda name: str(work / 'scratch.gdb' / name)
            source_sr = arcpy.Describe(str(BASINS)).spatialReference
            arcpy.management.CreateFeatureclass(str(work / 'scratch.gdb'), 'mask_native', 'POLYGON', spatial_reference=source_sr)
            with arcpy.da.SearchCursor(str(BASINS), ['SHAPE@']) as rows, \
                    arcpy.da.InsertCursor(g('mask_native'), ['SHAPE@']) as output:
                for geom, in rows:
                    if geom is None or geom.pointCount == 0:
                        raise ValueError('掩膜存在空几何')
                    output.insertRow((geom,))
            transforms = arcpy.ListTransformations(source_sr, raster.spatialReference, arcpy.Describe(str(BASINS)).extent)
            arcpy.management.Project(g('mask_native'), g('mask_projected'), raster.spatialReference,
                                     transforms[0] if transforms else '')
            arcpy.management.Dissolve(g('mask_projected'), g('mask_union'))
            staged = work / OUTPUT_NAME
            log({'stage': 'ExtractByMask', 'analysis_area': 'INSIDE'})
            extraction = ExtractByMask(str(DEM_SOURCE), g('mask_union'), 'INSIDE')
            extraction.save(str(staged))
            del extraction
            stats = validate_output(staged, raster, g('mask_union'), work)
            final = HERE / OUTPUT_NAME
            reused = False
            if arcpy.Exists(str(final)):
                reused = same_dem(staged, final)
                if not reused:
                    if not arcpy.TestSchemaLock(str(final)):
                        raise RuntimeError('旧DEM成果被其他程序锁定且内容不同，请释放后重新运行')
                    arcpy.management.Delete(str(final))
            # GeoTIFF内部已含坐标和NoData，旁侧缓存只留在临时目录中。
            if not reused:
                shutil.copy2(staged, final)
                if final.stat().st_size != staged.stat().st_size:
                    raise ValueError('最终DEM复制长度不一致')
            final_raster = arcpy.Raster(str(final))
            if final_raster.noDataValue != stats['nodata'] or final_raster.spatialReference.factoryCode != stats['epsg']:
                raise ValueError('独立TIFF未保留NoData或坐标信息')
            del final_raster
            log(stats)
            del raster
    finally:
        arcpy.management.ClearWorkspaceCache()
        if work is not None:
            if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step6_'):
                raise RuntimeError('临时目录路径校验失败')
            shutil.rmtree(work)
        log({'temporary_data': 'removed', 'spatial_license': 'returned when isolated worker process exits'})


def run_isolated():
    # Notebook/Python窗口也使用独立解释器，避免许可及栅格缓存留在交互进程。
    executable = Path(sys.executable)
    if executable.name.lower() not in ('python.exe', 'python'):
        executable = Path(arcpy.GetInstallInfo()['InstallDir']) / 'bin' / 'Python' / 'envs' / 'arcgispro-py3' / 'python.exe'
    if not executable.is_file():
        raise RuntimeError('未找到ArcGIS Pro Python解释器：' + str(executable))
    result = subprocess.run([str(executable), '-B', str(Path(__file__).resolve()), '--worker'], check=False)
    if result.returncode:
        raise RuntimeError('DEM提取子进程失败，退出码：{}'.format(result.returncode))
    log({'worker_exit': result.returncode, 'spatial_license_after_worker': arcpy.CheckExtension('Spatial')})


if __name__ == '__main__':
    if '--worker' in sys.argv:
        main()
    else:
        run_isolated()
