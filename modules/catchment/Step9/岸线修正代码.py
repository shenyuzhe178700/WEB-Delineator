# -*- coding: utf-8 -*-
"""ArcGIS Pro Step9：恢复DEM退缩边缘，使Step8外边界贴合Step3标准岸线。

Step4边界继承Step3岸线修正，用作已确认陆地范围；现成水体面再次扣除。
不按每个小流域是否有河流重判海陆，保留Step8的DIRECT单元和河系编号。
Step8内部边界保持原样，陆地范围内栅格退缩的边缘补齐到已修正边界。
补齐带按最近原流域边界采样点的Thiessen分区归属，按独立陆地组件处理，
不跨水体给岛屿分配编号。采样间距由DEM实际米制像元尺寸自动确定。
无原Step8种子的陆地组件不新建流域，报告其面积，不擅自推断归属。
恢复带须位于距源边界不超过STEP9_COAST_RESTORE_M范围内，否则停止。
岸线仅做核验，不做Bezier/PAEK拟合；海陆边界坐标来自已有标准岸线。
源字段保留，AREA_KM2、Shape_Area、Shape_Leng重算，其他属性字节不变。
输出每个保留的源BASIN_ID一条multipart记录，保留原坐标系。
检查外边界完整贴合目标、源陆地无损失、无水体侵入、无重叠和几何有效。
中间数据只在本次临时目录，工作进程退出后由父进程finally全部删除。
仅保留三沙湾沿海流域合并_修正.shp必要配套文件和本代码。
ArcGIS Pro Advanced环境运行；不用Spatial Analyst。参数表共用
WORK_EPSG和STEP3_COAST_SEARCH_M，新增补齐距离STEP9_COAST_RESTORE_M，
不改内部DEM分水线。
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
from collections import defaultdict

import arcpy

import sys as _workflow_sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_workflow_sys.path.insert(0,str(PACKAGE_ROOT))
from project_config import Workflow
CFG = Workflow()

HERE = CFG.step_dir(9)
ROOT = CFG.case_root
SOURCE = CFG.result(8,'沿海流域合并.shp')
LAND = CFG.case_root/'Step4'/'待细分沿海流域.shp'
WATER = CFG.water
DEM = CFG.result(6,'沿海DEM.tif')
COAST = CFG.sources['coastline']
OUTPUT = CFG.bay_name+'沿海流域合并_修正.shp'


def log(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def count(fc):
    return int(arcpy.management.GetCount(str(fc))[0])


def area(fc):
    return math.fsum(geom.area for geom, in arcpy.da.SearchCursor(str(fc), ['SHAPE@']) if geom)


def length(fc):
    return math.fsum(geom.length for geom, in arcpy.da.SearchCursor(str(fc), ['SHAPE@']) if geom)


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


def check_geometry(fc, g, label):
    arcpy.management.CheckGeometry(fc, g(label + '_check'))
    if count(g(label + '_check')):
        log({'geometry_issues': label, 'count': count(g(label + '_check'))})
        before = area(fc)
        arcpy.management.RepairGeometry(fc, 'KEEP_NULL', 'ESRI')
        if abs(area(fc)-before) > max(1.0, before*1e-7):
            raise ValueError('几何修复面积变化过大')
        arcpy.management.CheckGeometry(fc, g(label + '_check'))
        if count(g(label + '_check')):
            raise ValueError('几何检查失败：' + label)


def corrected_attributes(source, target, order):
    """保留原DBF结构和原记录，只更新三项实际几何测量值。"""
    with source.with_suffix('.dbf').open('rb') as original:
        prefix = original.read(32)
        n, header_len, record_len = struct.unpack_from('<IHH', prefix, 4)
        header = bytearray(prefix + original.read(header_len-32))
        descriptors, offset = {}, 1
        for start in range(32, header_len-1, 32):
            descriptor = header[start:start+32]
            name = bytes(descriptor[:11]).split(b'\0')[0].decode('ascii').upper()
            width, decimals = descriptor[16], descriptor[17]
            descriptors[name] = (offset, width, decimals)
            offset += width
        if offset != record_len:
            raise ValueError('源DBF记录宽度与字段不一致')
        struct.pack_into('<I', header, 4, len(order))
        with target.with_suffix('.dbf').open('wb') as output:
            output.write(header)
            for src, geom in order:
                if not 0 <= src < n:
                    raise ValueError('源属性记录索引超界')
                original.seek(header_len + src*record_len)
                record = bytearray(original.read(record_len))
                if len(record) != record_len or record[:1] != b' ':
                    raise ValueError('源DBF记录异常')
                values = {'AREA_KM2': geom.getArea('GEODESIC','SQUAREKILOMETERS'),
                          'SHAPE_AREA': geom.area, 'SHAPE_LENG': geom.length}
                for name, value in values.items():
                    if name in descriptors:
                        start, width, decimals = descriptors[name]
                        text = ('{:.%df}' % decimals).format(value)
                        if len(text) > width:
                            # ArcGIS的F19,11等DBF字段对大数采用科学计数法。
                            # 固定小数格式容不下平方米面积时，保持字段定义，
                            # 使用可容纳的最高科学计数精度，避免截断或写星号。
                            precision = width - 7 - int(value < 0)
                            if precision < 1:
                                raise ValueError('测量值超出源字段宽度：' + name)
                            text = ('{:.%dE}' % precision).format(value)
                            if len(text) > width:
                                raise ValueError('科学计数测量值超出源字段宽度：' + name)
                        record[start:start+width] = text.rjust(width).encode('ascii')
                output.write(record)
            output.write(b'\x1a')
    for suffix in ('.prj', '.cpg'):
        if source.with_suffix(suffix).exists():
            shutil.copy2(source.with_suffix(suffix), target.with_suffix(suffix))
        elif target.with_suffix(suffix).exists():
            target.with_suffix(suffix).unlink()
    with source.with_suffix('.dbf').open('rb') as original, target.with_suffix('.dbf').open('rb') as output:
        if output.read(header_len) != header:
            raise ValueError('字段定义改变')
        for src, geom in order:
            original.seek(header_len+src*record_len)
            a, b = original.read(record_len), output.read(record_len)
            writable = set()
            for name in ('AREA_KM2','SHAPE_AREA','SHAPE_LENG'):
                if name in descriptors:
                    start, width, _ = descriptors[name]
                    writable.update(range(start,start+width))
            if any(x != y for i,(x,y) in enumerate(zip(a,b)) if i not in writable):
                raise ValueError('编号或其他源属性变化')


def main(work):
    spec = importlib.util.spec_from_file_location('step9_parameters', PACKAGE_ROOT/'workflow_parameters.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    params = reader.load_parameters(required=('WORK_EPSG','STEP3_COAST_SEARCH_M','STEP9_COAST_RESTORE_M'))
    sr = arcpy.SpatialReference(params['WORK_EPSG'])
    if sr.type != 'Projected' or sr.metersPerUnit != 1 or min(params['STEP3_COAST_SEARCH_M'],params['STEP9_COAST_RESTORE_M']) <= 0:
        raise ValueError('工作投影必须为米制，岸线搜索距离必须为正数')
    for path in (SOURCE, LAND, WATER, DEM, COAST):
        if not arcpy.Exists(str(path)) or arcpy.Describe(str(path)).spatialReference.name == 'Unknown':
            raise ValueError('输入缺失或坐标系未知：' + str(path))
    with arcpy.EnvManager(overwriteOutput=True, extent=None, mask=None, outputCoordinateSystem=None,
                          addOutputsToMap=False, snapRaster=None, cellSize=None):
        arcpy.management.CreateFileGDB(str(work),'scratch.gdb')
        g = lambda name: str(work/'scratch.gdb'/name)
        for source, label in ((SOURCE,'basins'),(LAND,'land'),(WATER,'water')):
            geometry_only(source,g(label+'_native'))
            project(g(label+'_native'),g(label),sr)
        arcpy.management.Dissolve(g('land'),g('land_union'))
        arcpy.management.Dissolve(g('water'),g('water_union'))
        arcpy.analysis.Erase(g('land_union'),g('water_union'),g('land_mask'))
        arcpy.management.MultipartToSinglepart(g('land_mask'),g('components'))
        arcpy.analysis.Clip(g('basins'),g('land_mask'),g('clipped'))
        check_geometry(g('clipped'),g,'clipped')
        arcpy.management.Dissolve(g('clipped'),g('source_union'))
        source_union_geom = next(arcpy.da.SearchCursor(g('source_union'),['SHAPE@']))[0]
        arcpy.analysis.Erase(g('land_mask'),g('source_union'),g('gaps'))
        # 以源DEM真实坐标间距折算本区米制像元大小，作为边缘恢复的技术护栏。
        dem = arcpy.Raster(str(DEM))
        x = (dem.extent.XMin+dem.extent.XMax)/2
        y = (dem.extent.YMin+dem.extent.YMax)/2
        points = [arcpy.PointGeometry(arcpy.Point(x+dx,y+dy),dem.spatialReference).projectAs(sr)
                  for dx,dy in ((0,0),(dem.meanCellWidth,0),(0,dem.meanCellHeight))]
        width, height = points[0].distanceTo(points[1]), points[0].distanceTo(points[2])
        reach, spacing = params['STEP9_COAST_RESTORE_M'], min(width,height)/2
        arcpy.analysis.Buffer(g('source_union'),g('reach'), '{} Meters'.format(reach),dissolve_option='ALL')
        arcpy.analysis.Erase(g('gaps'),g('reach'),g('far_gaps'))
        reach_geom = next(arcpy.da.SearchCursor(g('reach'),['SHAPE@']))[0]
        log({'stage':'restore shoreline fringe','source_features':count(SOURCE),
             'initial_gap_area_km2':area(g('gaps'))/1e6,'reach_m':reach,'sample_spacing_m':spacing})
        arcpy.management.CreateFeatureclass(str(work/'scratch.gdb'),'additions','POLYGON',spatial_reference=sr)
        arcpy.management.AddField(g('additions'),'SRC_OID','LONG')
        arcpy.management.CreateFeatureclass(str(work/'scratch.gdb'),'target','POLYGON',spatial_reference=sr)
        all_basins = list(arcpy.da.SearchCursor(g('clipped'),['SRC_OID','SHAPE@']))
        unseeded_area, restored_area, components_done = 0.0,0.0,0
        with arcpy.da.SearchCursor(g('components'),['OID@','SHAPE@']) as components:
            for index, component in components:
                members = [(src,geom.intersect(component,4)) for src,geom in all_basins if not geom.disjoint(component)]
                members = [(src,geom) for src,geom in members if geom.area > 0]
                if not members:
                    unseeded_area += component.area
                    continue
                with arcpy.da.InsertCursor(g('target'),['SHAPE@']) as output:
                    output.insertRow((component,))
                gap = component.difference(source_union_geom)
                if gap.area <= 0:
                    continue
                distant = gap.difference(reach_geom)
                if distant.area > 1:
                    log({'component':index,'far_gap_m2':distant.area,
                         'far_gap_extent':[distant.extent.XMin,distant.extent.YMin,distant.extent.XMax,distant.extent.YMax]})
                    raise ValueError('有原流域的陆地区块存在超过STEP9_COAST_RESTORE_M的缺口，请核对其海陆性质和参数')
                components_done += 1
                arcpy.management.CreateFeatureclass(str(work/'scratch.gdb'),'component_gap','POLYGON',spatial_reference=sr)
                with arcpy.da.InsertCursor(g('component_gap'),['SHAPE@']) as output:
                    output.insertRow((gap,))
                arcpy.analysis.Buffer(g('component_gap'),g('gap_neighborhood'),'{} Meters'.format(reach),dissolve_option='ALL')
                neighborhood = next(arcpy.da.SearchCursor(g('gap_neighborhood'),['SHAPE@']))[0]
                # 在补齐带附近采样原边界。重复坐标选最小源FID，确定平局归属。
                samples = {}
                for src,geom in members:
                    edge = geom.boundary().intersect(neighborhood,2)
                    if edge.length <= 0:
                        continue
                    dense = edge.densify('DISTANCE',spacing,spacing/10)
                    for part in dense:
                        for point in part:
                            if point is not None:
                                key = (round(point.X,4),round(point.Y,4))
                                if key not in samples or src < samples[key]:
                                    samples[key] = src
                if len(samples) < 3:
                    if len({src for src,_ in members}) == 1:
                        with arcpy.da.InsertCursor(g('additions'),['SRC_OID','SHAPE@']) as output:
                            output.insertRow((members[0][0],gap))
                        restored_area += gap.area
                        continue
                    raise ValueError('岸线补齐带没有足够的归属采样点')
                arcpy.management.CreateFeatureclass(str(work/'scratch.gdb'),'samples','POINT',spatial_reference=sr)
                arcpy.management.AddField(g('samples'),'SRC_OID','LONG')
                with arcpy.da.InsertCursor(g('samples'),['SRC_OID','SHAPE@XY']) as output:
                    for xy,src in sorted(samples.items()):
                        output.insertRow((src,xy))
                with arcpy.EnvManager(extent=component.extent):
                    arcpy.analysis.CreateThiessenPolygons(g('samples'),g('thiessen'),'ALL')
                arcpy.analysis.Clip(g('thiessen'),g('component_gap'),g('allocated'))
                with arcpy.da.SearchCursor(g('allocated'),['SRC_OID','SHAPE@']) as rows, \
                        arcpy.da.InsertCursor(g('additions'),['SRC_OID','SHAPE@']) as output:
                    for src,geom in rows:
                        output.insertRow((src,geom))
                        restored_area += geom.area
                log({'component':index,'source_units':len(members),'boundary_samples':len(samples),'gap_m2':gap.area})
        arcpy.management.Merge([g('clipped'),g('additions')],g('pieces'))
        arcpy.management.Dissolve(g('pieces'),g('corrected'),['SRC_OID'],multi_part='MULTI_PART')
        check_geometry(g('corrected'),g,'corrected')
        arcpy.management.Dissolve(g('corrected'),g('actual_union'))
        arcpy.management.Dissolve(g('target'),g('target_union'))
        arcpy.analysis.Erase(g('target_union'),g('actual_union'),g('missing'))
        arcpy.analysis.Erase(g('actual_union'),g('target_union'),g('outside'))
        arcpy.analysis.Erase(g('clipped'),g('actual_union'),g('lost_source'))
        arcpy.analysis.Intersect([g('corrected'),g('water_union')],g('water_overlap'),'ONLY_FID')
        overlap = max(0.0,area(g('corrected'))-area(g('actual_union')))
        tolerance = max(1.0,area(g('target_union'))*1e-7)
        values = [area(g(name)) for name in ('missing','outside','lost_source','water_overlap')]
        if max(values+[overlap]) > tolerance:
            raise ValueError('岸线修正覆盖/水体/重叠检查失败：'+str(values+[overlap]))
        # 最终外边界必须与Step3继承的目标陆地边界重合。
        arcpy.management.PolygonToLine(g('actual_union'),g('final_boundary'),'IGNORE_NEIGHBORS')
        arcpy.management.PolygonToLine(g('target_union'),g('target_boundary'),'IGNORE_NEIGHBORS')
        arcpy.analysis.Buffer(g('target_boundary'),g('target_boundary_tolerance'),'0.02 Meters',dissolve_option='ALL')
        arcpy.analysis.Erase(g('final_boundary'),g('target_boundary_tolerance'),g('unsupported'))
        if length(g('unsupported')) > 0.01:
            raise ValueError('最终外边界未完整贴合已修正岸线边界')
        # 冻结选择集读取局部标准岸线，量化目标外边界的岸线支持长度。
        arcpy.analysis.Buffer(g('target_union'),g('coast_search'),
                              '{} Meters'.format(params['STEP3_COAST_SEARCH_M']),dissolve_option='ALL')
        project(g('coast_search'),g('coast_search_native'),arcpy.Describe(str(COAST)).spatialReference)
        layer = arcpy.management.MakeFeatureLayer(str(COAST),'step9_coast').getOutput(0)
        selected = arcpy.management.SelectLayerByLocation(layer,'INTERSECT',g('coast_search_native'),selection_type='NEW_SELECTION').getOutput(0)
        fids = sorted(int(oid) for oid in arcpy.da.Describe(selected)['FIDSet'])
        if not fids:
            raise ValueError('没有找到局部标准岸线')
        geometry_only(COAST,g('coast_native'),fids)
        project(g('coast_native'),g('coast'),sr)
        arcpy.management.Delete(layer)
        arcpy.analysis.Buffer(g('coast'),g('coast_tolerance'),'0.02 Meters',dissolve_option='ALL')
        arcpy.analysis.Clip(g('target_boundary'),g('coast_tolerance'),g('coastal_boundary'))
        coastal_length = length(g('coastal_boundary'))
        if coastal_length <= 0:
            raise ValueError('目标边界没有标准海岸线支持段')
        # 检查线与线的吻合，而不是用面包含判据检查恰落在面边界上的线。
        # 面包含测试在坐标量化后会将极小偏移的边界线误判为未覆盖。
        arcpy.analysis.Buffer(g('final_boundary'),g('final_boundary_tolerance'),'0.02 Meters',dissolve_option='ALL')
        arcpy.analysis.Erase(g('coastal_boundary'),g('final_boundary_tolerance'),g('coastal_missing_line'))
        if length(g('coastal_missing_line')) > 0.1:
            raise ValueError('标准岸线段未被最终流域覆盖')
        # 几何输出和DBF分别写入，防止原属性字段通过普通导出被改变。
        native = g('native_result')
        project(g('corrected'),native,arcpy.Describe(str(SOURCE)).spatialReference)
        staged = work/OUTPUT
        arcpy.management.CopyFeatures(native,str(staged))
        check_geometry(str(staged),g,'staged')
        order = sorted((int(oid),int(src),geom) for oid,src,geom in arcpy.da.SearchCursor(
            str(staged),['OID@','SRC_OID','SHAPE@']))
        if [oid for oid,_,_ in order] != list(range(len(order))) or len({src for _,src,_ in order}) != len(order):
            raise ValueError('输出源属性对应异常')
        corrected_attributes(SOURCE,staged,[(src,geom) for _,src,geom in order])
        arcpy.management.ClearWorkspaceCache()
        final = HERE/OUTPUT
        if arcpy.Exists(str(final)):
            if not arcpy.TestSchemaLock(str(final)):
                raise RuntimeError('旧Step9成果被锁定，请释放锁后重新运行')
            arcpy.management.Delete(str(final))
        for suffix in ('.shp','.shx','.dbf','.prj','.cpg','.sbn','.sbx'):
            sidecar = staged.with_suffix(suffix)
            if sidecar.exists():
                shutil.copy2(sidecar,final.with_suffix(suffix))
        if count(final) != len(order):
            raise ValueError('最终复制数量不一致')
        log({'output':str(final),'source_features':count(SOURCE),'corrected_features':len(order),
             'restored_area_km2':restored_area/1e6,'unseeded_land_area_m2':unseeded_area,
             'corrected_area_km2':math.fsum(geom.getArea('GEODESIC','SQUAREKILOMETERS') for _,_,geom in order),
             'coast_supported_boundary_km':coastal_length/1000,'missing_m2':values[0],
             'outside_m2':values[1],'lost_source_m2':values[2],'water_overlap_m2':values[3],
             'overlap_m2':overlap,'geometry':'passed','shoreline_alignment':'passed'})
        arcpy.management.ClearWorkspaceCache()


def run_isolated():
    executable = Path(sys.executable)
    if executable.name.lower() not in ('python.exe','python'):
        executable = Path(arcpy.GetInstallInfo()['InstallDir'])/'bin'/'Python'/'envs'/'arcgispro-py3'/'python.exe'
    HERE.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='_step9_',dir=str(HERE)))
    try:
        result = subprocess.run([str(executable),'-B',str(Path(__file__).resolve()),'--worker',str(work)],check=False)
    finally:
        if work.resolve().parent != HERE.resolve() or not work.name.startswith('_step9_'):
            raise RuntimeError('临时目录路径校验失败')
        shutil.rmtree(work)
        log({'temporary_data':'removed'})
    if result.returncode:
        raise RuntimeError('Step9工作进程失败：'+str(result.returncode))


if __name__ == '__main__':
    if '--worker' in sys.argv:
        main(Path(sys.argv[sys.argv.index('--worker')+1]))
    else:
        run_isolated()
