# -*- coding: utf-8 -*-
"""Read current settings on every call; parameter keys match tested sources."""
import math
from project_config import load_config
def load_parameters(path=None,required=()):
    # Legacy path argument is accepted for compatibility; settings own values.
    data=load_config();values=dict(data['parameters'])
    missing=set(required)-set(values)
    if missing:raise ValueError('缺少参数：'+','.join(sorted(missing)))
    for key,value in values.items():
        if type(value) not in (int,float) or not math.isfinite(value) or value<0:raise ValueError('参数无效：'+key)
    for key in ('WORK_EPSG','STEP8_COARSEN_FACTOR'):
        if key in values and type(values[key]) is not int:raise ValueError(key+'必须为整数')
    if values.get('STEP8_COARSEN_FACTOR',1)<1:raise ValueError('DEM粗化倍数须>=1')
    for key in ('STEP5_RIVER_COVER_RATIO',):
        if key in values and not 0<=values[key]<=1:raise ValueError(key+'须为0到1')
    if values.get('WORK_EPSG')==0:
        import arcpy
        desc=arcpy.Describe(str(data['water_polygon']));e=desc.extent
        if desc.spatialReference.name=='Unknown':raise ValueError('水体面坐标系未知')
        center=arcpy.PointGeometry(arcpy.Point((e.XMin+e.XMax)/2,(e.YMin+e.YMax)/2),desc.spatialReference).projectAs(arcpy.SpatialReference(4326)).firstPoint
        values['WORK_EPSG']=(32600 if center.Y>=0 else 32700)+min(60,max(1,int((center.X+180)//6)+1))
    return values
