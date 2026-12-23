# -*- coding: utf-8 -*-
"""ArcGIS Pro Step11：保持子流域划分，替换沿海单元、补封闭孔洞并分组独立干流。
以Step10完整面与Step3正面积交叠筛选被替换原单元（阈值1平方米排除投影噪声）；
未命中的Step3单元及全部Step10单元各自保留，不融合子流域、不改变源归属。
完全封闭且不属于现成海湾水体的孔洞全部补齐，按最长共享边界归邻接单元，
等长取较小UNIT_ID。每个源单元保持一条multipart记录；补洞只扩大相邻单元。
子流域合并字段结构保留BASE/COAST原DBF字段定义与原属性字节，缺失来源字段留空，
Shape_Area、Shape_Leng、AREA_KM2重算。新增UNIT_ID、SRC_KIND、SRC_ID、PARENT_ID、
OUTLET_ID、GROUP_TYP、FILL_KM2记录来源/父流域/独立出口/补洞面积。
干流流域按HydroBasins MAIN_BAS分组；COAST=0且ENDO=0的普通河流验证
NEXT_DOWN链最终出口等于MAIN_BAS和NEXT_SINK。按用户要求COAST=1沿海集合
保持源MAIN_BAS一体，细分单元按正面积交叠的父流域继承分组，不再推断内部河流。
干流GROUP_TYP标识HYDRO与COAST，后者不宣称是已确认的单条独立河流。
输出三沙湾子流域_最终.shp、三沙湾流域_干流流域_最终.shp、
三沙湾流域边界_最终.shp、三沙湾河网_最终.shp、三沙湾流域图.jpg及本代码。
整体边界是子流域融合副本，河网按整体重筛完整源河段并逐字节保留原属性。
核验无源面积损失、无显著重叠、无可补孔洞、无水体侵入、独立干流互不重叠。
参数只读取WORK_EPSG；ArcGIS Pro环境运行，地图使用matplotlib，无Spatial Analyst。
隔离进程退出后父进程清理本次所有临时数据。旧三沙湾流域_最终名称成功后移除。
官方字段解释：https://data.hydrosheds.org/file/technical-documentation/HydroBASINS_TechDoc_v1c.pdf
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

import arcpy

import sys as _workflow_sys
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_workflow_sys.path.insert(0,str(PACKAGE_ROOT))
from project_config import Workflow
CFG = Workflow()

HERE = CFG.step_dir(11)
ROOT = CFG.case_root
BASE = CFG.result(3,'流域_初筛_修正.shp')
REPLACE = CFG.case_root/'Step4'/'待细分沿海流域.shp'
COAST_ALL = CFG.result(9,'沿海流域合并_修正.shp')
COAST_KEEP = CFG.result(10,'流域_筛选.shp')
WATER = CFG.water
HYDROBASINS = CFG.sources['hydrobasins']
HYDRORIVERS = CFG.sources['hydrorivers']
OLD_BASIN_NAME = CFG.bay_name+'流域_最终.shp'
BOUNDARY_NAME = CFG.bay_name+'流域边界_最终.shp'
SUB_NAME = CFG.bay_name+'子流域_最终.shp'
MAIN_NAME = CFG.bay_name+'流域_干流流域_最终.shp'
RIVER_NAME = CFG.bay_name+'河网_最终.shp'
MAP_NAME = CFG.bay_name+'流域图.jpg'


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


def dissolved(fc, target):
    arcpy.management.Dissolve(str(fc),target,multi_part='MULTI_PART')
    values=[geom for geom, in arcpy.da.SearchCursor(target,['SHAPE@'])]
    if len(values)!=1:
        raise ValueError('融合预期得到一个multipart面')
    return values[0]


def write_geom(geom,target):
    arcpy.management.CopyFeatures([geom],target)


def exterior_fill(geom):
    # ESRI JSON：外环顺时针，内环逆时针。
    shells=[]
    for ring in json.loads(geom.JSON)['rings']:
        signed=math.fsum(a[0]*b[1]-b[0]*a[1] for a,b in zip(ring,ring[1:]))
        if signed<0:
            shells.append(arcpy.Polygon(arcpy.Array([arcpy.Point(*p[:2]) for p in ring]),geom.spatialReference))
    if not shells:
        raise ValueError('未找到有效外环')
    filled=shells[0]
    for shell in shells[1:]:
        filled=filled.union(shell)
    return filled


def select_ids(source, mask, native_mask, layername):
    project(mask,native_mask,arcpy.Describe(str(source)).spatialReference)
    layer=arcpy.management.MakeFeatureLayer(str(source),layername)[0]
    arcpy.management.SelectLayerByLocation(layer,'INTERSECT',native_mask,selection_type='NEW_SELECTION')
    frozen=arcpy.da.Describe(layer).get('FIDSet')
    result=sorted(int(x) for x in (frozen or []))
    arcpy.management.Delete(layer)
    return result


def render_map(basin,rivers,water,bg_basins,bg_rivers,output,stats,main_basins=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import PathPatch,Patch
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import FuncFormatter,MaxNLocator
    font=Path(r'C:\Windows\Fonts\msyh.ttc')
    if not font.exists():
        raise FileNotFoundError('制图需要中文字体，请修改font路径')
    prop=FontProperties(fname=str(font))
    plt.rcParams['font.family']=prop.get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig=plt.figure(figsize=(13,10),facecolor='#F5F7F6')
    ax=fig.add_axes([.055,.095,.735,.805],facecolor='#EBF1F3')
    ext=arcpy.Describe(basin).extent
    pad=max(ext.width,ext.height)*.075
    ax.set_xlim(ext.XMin-pad,ext.XMax+pad)
    ax.set_ylim(ext.YMin-pad,ext.YMax+pad)
    ax.set_aspect('equal',adjustable='box')
    def polygons(fc,face,edge,width,z,alpha=1):
        for geom, in arcpy.da.SearchCursor(fc,['SHAPE@']):
            if fc==bg_basins:
                geom=geom.generalize(45)
            vertices,codes=[],[]
            for ring in json.loads(geom.JSON)['rings']:
                vertices.extend([p[:2] for p in ring])
                codes.extend([MplPath.MOVETO]+[MplPath.LINETO]*(len(ring)-2)+[MplPath.CLOSEPOLY])
            if vertices:
                ax.add_patch(PathPatch(MplPath(vertices,codes),facecolor=face,edgecolor=edge,lw=width,zorder=z,alpha=alpha))
    def lines(fc,color,width,z,alpha=1):
        segments=[]
        for geom, in arcpy.da.SearchCursor(fc,['SHAPE@']):
            if geom:
                display=geom.generalize(25)
                segments.extend(json.loads(display.JSON)['paths'])
        ax.add_collection(LineCollection(segments,colors=color,linewidths=width,zorder=z,alpha=alpha))
    polygons(bg_basins,'#E7E8E3','#C7CDC7',.32,1)
    lines(bg_rivers,'#A6C5D1',.35,2,.65)
    polygons(basin,'#E5C977','#78653C',1.3,3,.90)
    if main_basins is not None:
        polygons(main_basins,'none','#8A774A',.8,3.5,.9)
    lines(rivers,'#17758C',.70,4)
    polygons(water,'#75BCCE','#347D93',.55,5)
    ax.grid(color='#9AA9AD',lw=.4,alpha=.32,zorder=0)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:.0f}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y/1000:.0f}'))
    ax.set_xlabel('东向坐标 / km',fontproperties=prop,color='#5D6D71',fontsize=9)
    ax.set_ylabel('北向坐标 / km',fontproperties=prop,color='#5D6D71',fontsize=9)
    ax.tick_params(labelsize=8,colors='#5D6D71')
    for spine in ax.spines.values():
        spine.set_edgecolor('#BDCACB')
    fig.text(.06,.95,CFG.bay_name+'流域与河网',fontproperties=prop,fontsize=23,color='#233D46',weight='bold')
    fig.text(.061,.918,'干流分组与整体边界 · HydroRivers 河网',fontproperties=prop,fontsize=10,color='#64777E')
    ax.annotate('',xy=(.925,.925),xytext=(.925,.85),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',lw=1.8,color='#233D46'))
    ax.text(.925,.945,'N',transform=ax.transAxes,ha='center',fontsize=14,color='#233D46')
    # 指北箭头向上；UTM中央经线以东存在小量网格北差。
    ax.text(.925,.82,'网格北',transform=ax.transAxes,ha='center',fontproperties=prop,fontsize=7,color='#64777E')
    xlo,xhi=ax.get_xlim();ylo,yhi=ax.get_ylim()
    target=(xhi-xlo)*.22
    power=10**math.floor(math.log10(target))
    bar=max(value*power for value in (1,2,5) if value*power<=target)
    bx=xlo+.07*(xhi-xlo);by=ylo+.06*(yhi-ylo)
    for i in range(2):
        ax.plot([bx+i*bar/2,bx+(i+1)*bar/2],[by,by],color=('#233D46' if i==0 else '#FFFFFF'),lw=5,zorder=8,solid_capstyle='butt')
    ax.plot([bx,bx+bar],[by,by],color='#233D46',lw=.7,zorder=9)
    for i,label in enumerate(['0',f'{bar/2000:g}',f'{bar/1000:g} km']):
        ax.text(bx+i*bar/2,by-.017*(yhi-ylo),label,ha='center',va='top',fontsize=8,color='#233D46',zorder=9)
    legend=[Patch(facecolor='#E5C977',edgecolor='#78653C',label=CFG.bay_name+'整体流域边界'),Line2D([0],[0],color='#8A774A',lw=1.2,label='干流流域分界'),Line2D([0],[0],color='#17758C',lw=1.4,label='最终 HydroRivers 河网'),Patch(facecolor='#75BCCE',edgecolor='#347D93',label='现成海湾水体'),Patch(facecolor='#E7E8E3',edgecolor='#C7CDC7',label='HydroBasins L12 背景'),Line2D([0],[0],color='#A6C5D1',lw=1,label='HydroRivers 背景')]
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.80,.855),frameon=False,prop=prop,labelspacing=1.4,handlelength=2)
    fig.text(.812,.90,'图例',fontproperties=prop,fontsize=12,color='#233D46')
    fig.text(.812,.54,'流域概况',fontproperties=prop,fontsize=12,color='#233D46')
    fig.text(.812,.50,f'面积  {stats["area_km2"]:,.2f} km²\n\n河段  {stats["river_count"]:,} 条\n\n干流/沿海集合  {stats["main_count"]} 个',fontproperties=prop,fontsize=10,color='#536971',linespacing=1.5,va='top')
    fig.text(.812,.23,'坐标系\n'+arcpy.Describe(basin).spatialReference.name+'\n\n比例尺适用于本图\n长度单位：千米',fontproperties=prop,fontsize=8,color='#64777E',linespacing=1.6)
    fig.text(.06,.038,'数据：HydroBasins Level 12 · HydroRivers · 现成海湾水体   |   Step11 流域整合成果',fontproperties=prop,fontsize=8,color='#64777E')
    fig.savefig(output,dpi=300,format='jpg',facecolor=fig.get_facecolor(),pil_kwargs={'quality':95})
    plt.close(fig)
    from PIL import Image
    with Image.open(output) as image:
        image.verify()


def area_sum(fc):
    return math.fsum(geom.area for geom, in arcpy.da.SearchCursor(str(fc),['SHAPE@']))


def inner_holes(geom,water):
    # 只填封闭孔洞；显式保护修正海湾水体，允许修复被初筛误留的内部缺口。
    holes=exterior_fill(geom).difference(geom).difference(water)
    result=[]
    for ring in json.loads(holes.JSON).get('rings',[]):
        signed=math.fsum(a[0]*b[1]-b[0]*a[1] for a,b in zip(ring,ring[1:]))
        if signed<0:
            shell=arcpy.Polygon(arcpy.Array([arcpy.Point(*p[:2]) for p in ring]),geom.spatialReference)
            actual=shell.intersect(holes,4)
            if actual.area>1e-5:
                result.append(actual)
    return sorted(result,key=lambda p:(-p.area,p.extent.XMin,p.extent.YMin))


def descriptor_map(source):
    with Path(source).with_suffix('.dbf').open('rb') as handle:
        prefix=read_exact(handle,32)
        n,h,r=struct.unpack_from('<IHH',prefix,4)
        header=prefix+read_exact(handle,h-32)
    descs=[];offset=1
    for i in range(32,h-1,32):
        d=header[i:i+32]
        if d[0]==13:break
        name=d[:11].split(b'\0')[0].decode('ascii').upper()
        descs.append((name,d,offset));offset+=d[16]
    if offset!=r:raise ValueError('源DBF字段宽度校验失败')
    return n,h,r,descs


def make_descriptor(name,kind,width,decimals=0):
    d=bytearray(32);d[:len(name)]=name.encode('ascii');d[11]=ord(kind);d[16]=width;d[17]=decimals
    return bytes(d)


def field_bytes(value,descriptor):
    width,decimals=descriptor[16],descriptor[17];kind=chr(descriptor[11])
    if value is None:return b' '*width
    if kind=='C':
        data=str(value).encode('utf-8')
        if len(data)>width:raise ValueError('文字字段过长')
        return data.ljust(width,b' ')
    if not math.isfinite(float(value)):raise ValueError('字段值非有限数')
    text=('{:.%df}'%decimals).format(value)
    if len(text)>width and kind=='F':
        text=('{:.%dE}'%max(0,width-7)).format(value)
    if len(text)>width:raise ValueError('数值超出DBF字段宽度')
    return text.rjust(width).encode('ascii')


def write_sub_attributes(target,units,order):
    # 原BASE和COAST字段描述符原样保留，记录按字段逐字节复制。
    specs={key:descriptor_map(fc) for key,fc in [('BASE',BASE),('COAST',COAST_KEEP)]}
    descs=[];seen=set()
    for key in ('BASE','COAST'):
        for name,d,_ in specs[key][3]:
            if name not in seen:descs.append((name,d));seen.add(name)
            elif next(x[1][11:18] for x in descs if x[0]==name)!=d[11:18]:
                raise ValueError('同名源字段定义不一致：'+name)
    newfields=[('UNIT_ID','N',10,0),('SRC_KIND','C',8,0),('SRC_ID','N',10,0),
               ('PARENT_ID','N',19,0),('OUTLET_ID','N',19,0),('GROUP_TYP','C',10,0),('FILL_KM2','F',20,10)]
    for name,kind,width,decimal in newfields:
        if name in seen:raise ValueError('新增字段名冲突')
        descs.append((name,make_descriptor(name,kind,width,decimal)))
    h=32+32*len(descs)+1;r=1+sum(d[16] for _,d in descs)
    with target.with_suffix('.dbf').open('rb') as f:header=bytearray(read_exact(f,32))
    struct.pack_into('<IHH',header,4,len(order),h,r)
    header[29]=0 # UTF-8 CPG指定
    handles={key:fc.with_suffix('.dbf').open('rb') for key,fc in [('BASE',BASE),('COAST',COAST_KEEP)]}
    expected=[]
    try:
        with target.with_suffix('.dbf').open('wb') as out:
            out.write(header)
            for _,d in descs:out.write(d)
            out.write(b'\r')
            for uid,geom in order:
                u=units[uid];key=u['kind'];n,sh,sr,sdesc=specs[key]
                if not 0<=u['src']<n:raise ValueError('源FID越界')
                handle=handles[key];handle.seek(sh+u['src']*sr);raw=read_exact(handle,sr)
                if raw[:1]!=b' ':raise ValueError('源记录无效')
                lookup={name:raw[offset:offset+d[16]] for name,d,offset in sdesc}
                values={'UNIT_ID':uid,'SRC_KIND':key,'SRC_ID':u['src'],'PARENT_ID':u['parent'],
                        'OUTLET_ID':u['outlet'],'GROUP_TYP':u['group'],'FILL_KM2':u['fill']/1e6,
                        'SHAPE_AREA':geom.area,'SHAPE_LENG':geom.length,'AREA_KM2':geom.getArea('GEODESIC','SQUAREKILOMETERS')}
                record=bytearray(b' ')
                for name,d in descs:
                    if name in values:record.extend(field_bytes(values[name],d))
                    elif name in lookup:record.extend(lookup[name])
                    else:record.extend(b' '*d[16])
                if len(record)!=r:raise ValueError('子流域属性记录长度错误')
                out.write(record);expected.append(bytes(record))
            out.write(b'\x1a')
    finally:
        for handle in handles.values():handle.close()
    target.with_suffix('.cpg').write_text('UTF-8',encoding='ascii')
    with target.with_suffix('.dbf').open('rb') as f:
        f.seek(h)
        if any(read_exact(f,r)!=rec for rec in expected):raise ValueError('子流域属性字节读回失败')
    if count(target)!=len(units):raise ValueError('子流域导出数量不一致')


def main(work):
    spec=importlib.util.spec_from_file_location('workflow_parameters',PACKAGE_ROOT/'workflow_parameters.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    sr=arcpy.SpatialReference(mod.load_parameters(required=['WORK_EPSG'])['WORK_EPSG'])
    if sr.type!='Projected' or sr.metersPerUnit!=1:raise ValueError('需要米制工作投影')
    arcpy.management.CreateFileGDB(str(work),'working.gdb')
    g=lambda n:str(work/'working.gdb'/n)
    with arcpy.EnvManager(overwriteOutput=True,extent=None,outputCoordinateSystem=None):
        for source,label in [(BASE,'base'),(COAST_KEEP,'new'),(WATER,'water')]:
            geometry_only(source,g(label+'_source'));project(g(label+'_source'),g(label),sr)
        basegeoms=dict(arcpy.da.SearchCursor(g('base'),['SRC_OID','SHAPE@']))
        newgeoms=dict(arcpy.da.SearchCursor(g('new'),['SRC_OID','SHAPE@']))
        new_union=dissolved(g('new'),g('new_union'))
        water=dissolved(g('water'),g('water_union'))
        baseattrs={int(row[0]):dict(zip(['HYBAS_ID','MAIN_BAS','NEXT_SINK','NEXT_DOWN','COAST','ENDO'],row[1:])) for row in arcpy.da.SearchCursor(str(BASE),['OID@','HYBAS_ID','MAIN_BAS','NEXT_SINK','NEXT_DOWN','COAST','ENDO'])}
        newattrs={int(row[0]):dict(zip(['BASIN_ID','BTYPE','RIVER_SYS'],row[1:])) for row in arcpy.da.SearchCursor(str(COAST_KEEP),['OID@','BASIN_ID','BTYPE','RIVER_SYS'])}
        # 面积交叠才替换；边界接触和投影产生的亚平方米误差不算选中。
        replace_oids={oid for oid,geom in basegeoms.items() if geom.intersect(new_union,4).area>1.0}
        if not replace_oids:raise ValueError('Step10未选中任何待替换Step3流域')
        # Step3可能删掉完全在海上的出口面，拓扑核验必须追溯完整源表。
        hydro_fields=['HYBAS_ID','MAIN_BAS','NEXT_SINK','NEXT_DOWN','COAST','ENDO']
        known={int(row[0]):dict(zip(hydro_fields,row)) for row in arcpy.da.SearchCursor(str(HYDROBASINS),hydro_fields)}
        def independent_outlet(a):
            if int(a['COAST'])!=0 or int(a['ENDO'])!=0:return 0
            visited=set();cur=int(a['HYBAS_ID'])
            while True:
                if cur in visited or cur not in known:raise ValueError('独立流域拓扑断裂或循环')
                visited.add(cur);item=known[cur]
                if int(item['COAST']) or int(item['ENDO']):raise ValueError('普通河流拓扑进入沿海集合或内流区')
                nxt=int(item['NEXT_DOWN'])
                if nxt==0:break
                cur=nxt
            if cur!=int(a['MAIN_BAS']) or cur!=int(a['NEXT_SINK']):
                raise ValueError('独立出口与MAIN_BAS/NEXT_SINK不一致')
            return cur
        units={};uid=0
        for oid,geom in sorted(basegeoms.items()):
            if oid in replace_oids:continue
            uid+=1;a=baseattrs[oid];outlet=independent_outlet(a)
            units[uid]={'geom':geom,'kind':'BASE','src':oid,'parent':int(a['HYBAS_ID']),
                        'outlet':outlet if outlet else int(a['MAIN_BAS']),'group':'HYDRO' if outlet else 'COAST','fill':0.0}
        for oid,geom in sorted(newgeoms.items()):
            overlaps=[(geom.intersect(basegeoms[parent],4).area,parent) for parent in replace_oids]
            overlap,parent=max(overlaps)
            if overlap<=0:raise ValueError('细分流域无法关联被替换原流域')
            uid+=1
            units[uid]={'geom':geom,'kind':'COAST','src':oid,'parent':int(baseattrs[parent]['HYBAS_ID']),
                        'outlet':int(baseattrs[parent]['MAIN_BAS']),'group':'COAST','fill':0.0}
        arcpy.management.CreateFeatureclass(str(work/'working.gdb'),'units','POLYGON',spatial_reference=sr)
        arcpy.management.AddField(g('units'),'UNIT_ID','LONG')
        with arcpy.da.InsertCursor(g('units'),['UNIT_ID','SHAPE@']) as rows:
            for uid,u in units.items():rows.insertRow((uid,u['geom']))
        original=dissolved(g('units'),g('original_union'))
        tol=max(0.1,original.area*1e-9)
        overlap_before=area_sum(g('units'))-original.area
        if overlap_before>tol:raise ValueError('替换后的子流域存在面积重叠')
        holes=inner_holes(original,water)
        decisions=[]
        for hole in holes:
            boundary=hole.boundary();shares=[]
            for uid,u in units.items():
                geom=u['geom']
                if geom.disjoint(hole):continue
                shared=boundary.intersect(geom.boundary(),2).length
                if shared>0:shares.append((shared,-uid,uid))
            if not shares:raise ValueError('孔洞没有邻接子流域')
            shared,_,chosen=max(shares);u=units[chosen]
            u['geom']=u['geom'].union(hole);u['fill']+=hole.area
            decisions.append({'unit':chosen,'kind':u['kind'],'parent_id':u['parent'],'area_m2':hole.area,'shared_boundary_m':shared})
        with arcpy.da.UpdateCursor(g('units'),['UNIT_ID','SHAPE@']) as rows:
            for row in rows:row[1]=units[int(row[0])]['geom'];rows.updateRow(row)
        final_geom=dissolved(g('units'),g('final'))
        remaining=math.fsum(p.area for p in inner_holes(final_geom,water))
        if remaining>0.1:raise ValueError('仍有可补的内部孔洞')
        overlap_after=area_sum(g('units'))-final_geom.area
        if overlap_after>tol or original.difference(final_geom).area>tol:
            raise ValueError('修补后子流域有重叠或原面积丢失')
        if final_geom.intersect(water,4).area>tol:raise ValueError('最终流域进入湾内水体')
        for fc,label in [(g('units'),'units'),(g('final'),'final')]:
            arcpy.management.CheckGeometry(fc,g(label+'_check'))
            if count(g(label+'_check')):raise ValueError('几何检查失败：'+label)
        arcpy.management.AddField(g('final'),'BAY_NAME','TEXT',field_length=30)
        arcpy.management.AddField(g('final'),'AREA_KM2','DOUBLE')
        total_area=final_geom.getArea('GEODESIC','SQUAREKILOMETERS')
        with arcpy.da.UpdateCursor(g('final'),['BAY_NAME','AREA_KM2']) as rows:
            for row in rows:row[:]=[CFG.bay_name,total_area];rows.updateRow(row)
        arcpy.management.CopyFeatures(g('final'),str(work/BOUNDARY_NAME))
        # 子流域每个源单元保持一条multipart记录，补洞只增入相邻单元。
        sub=work/SUB_NAME
        arcpy.management.CopyFeatures(g('units'),str(sub))
        order=[(int(uid),geom) for uid,geom in arcpy.da.SearchCursor(str(sub),['UNIT_ID','SHAPE@'])]
        write_sub_attributes(sub,units,order)
        arcpy.management.AddField(g('units'),'OUTLET_ID','DOUBLE')
        with arcpy.da.UpdateCursor(g('units'),['UNIT_ID','OUTLET_ID']) as rows:
            for row in rows:row[1]=units[int(row[0])]['outlet'];rows.updateRow(row)
        arcpy.analysis.Select(g('units'),g('independent'),'OUTLET_ID > 0')
        arcpy.management.Dissolve(g('independent'),g('main_basins'),['OUTLET_ID'],multi_part='MULTI_PART')
        arcpy.management.AddField(g('main_basins'),'AREA_KM2','DOUBLE')
        arcpy.management.AddField(g('main_basins'),'N_SUB','LONG')
        arcpy.management.AddField(g('main_basins'),'MAIN_BAS','DOUBLE')
        arcpy.management.AddField(g('main_basins'),'GROUP_TYP','TEXT',field_length=10)
        groups={outlet:[uid for uid,u in units.items() if u['outlet']==outlet] for outlet in sorted({u['outlet'] for u in units.values() if u['outlet']})}
        with arcpy.da.UpdateCursor(g('main_basins'),['OUTLET_ID','AREA_KM2','N_SUB','SHAPE@','MAIN_BAS','GROUP_TYP']) as rows:
            for row in rows:
                outlet=int(row[0]);row[1]=row[3].getArea('GEODESIC','SQUAREKILOMETERS');row[2]=len(groups[outlet])
                types={units[uid]['group'] for uid in groups[outlet]}
                if len(types)!=1:raise ValueError('同一MAIN_BAS类型不一致')
                row[4]=outlet;row[5]=types.pop();rows.updateRow(row)
        main=work/MAIN_NAME
        arcpy.management.CopyFeatures(g('main_basins'),str(main))
        arcpy.management.CheckGeometry(str(main),g('main_check'))
        if count(g('main_check')):raise ValueError('干流流域几何检查失败')
        main_union=dissolved(g('main_basins'),g('main_union'))
        if area_sum(g('main_basins'))-main_union.area>tol or main_union.difference(final_geom).area>tol or final_geom.difference(main_union).area>tol:
            raise ValueError('独立干流流域重叠或超出子流域')
        log({'stage':'fixed_subbasins','replaced_hybas_ids':[int(baseattrs[x]['HYBAS_ID']) for x in sorted(replace_oids)],
             'old_kept':len(basegeoms)-len(replace_oids),'coastal_kept':len(newgeoms),'subbasins':len(units),
             'holes_filled':decisions,'remaining_holes_m2':remaining,'area_km2':total_area,
             'source_MAIN_BAS_groups':{str(key):len(value) for key,value in groups.items()},'main_basins':len(groups),'overlap_m2':overlap_after})
        selected=select_ids(HYDRORIVERS,g('final'),g('river_native_mask'),'step11_river_select')
        if not selected:raise ValueError('未命中河网')
        records=[]
        oidfield=arcpy.AddFieldDelimiters(str(HYDRORIVERS),arcpy.Describe(str(HYDRORIVERS)).OIDFieldName)
        for start in range(0,len(selected),500):
            where='{} IN ({})'.format(oidfield,','.join(map(str,selected[start:start+500])))
            with arcpy.da.SearchCursor(str(HYDRORIVERS),['OID@','SHAPE@'],where_clause=where) as rows:
                for oid,geom in rows:
                    e=geom.extent;records.append((int(oid),(e.XMin,e.YMin,e.XMax,e.YMax)))
        records.sort()
        if [r[0] for r in records]!=selected:raise ValueError('河段选择读回不一致')
        river=work/RIVER_NAME
        lossless_subset(HYDRORIVERS,river,records)
        arcpy.management.CheckGeometry(str(river),g('river_check'))
        if count(g('river_check')):raise ValueError('最终河网几何无效')
        ext=final_geom.extent;pad=max(ext.width,ext.height)*.075
        corners=[(ext.XMin-pad,ext.YMin-pad),(ext.XMin-pad,ext.YMax+pad),(ext.XMax+pad,ext.YMax+pad),(ext.XMax+pad,ext.YMin-pad),(ext.XMin-pad,ext.YMin-pad)]
        write_geom(arcpy.Polygon(arcpy.Array([arcpy.Point(x,y) for x,y in corners]),sr),g('map_extent'))
        for source,label in [(HYDROBASINS,'bg_basins'),(HYDRORIVERS,'bg_rivers')]:
            ids=select_ids(source,g('map_extent'),g(label+'_mask'),label+'_layer')
            geometry_only(source,g(label+'_source'),ids);project(g(label+'_source'),g(label+'_projected'),sr)
            arcpy.analysis.Clip(g(label+'_projected'),g('map_extent'),g(label))
        geometry_only(river,g('final_river_source'));project(g('final_river_source'),g('final_rivers'),sr)
        stats={'area_km2':total_area,'river_count':len(records),'coastal_count':len(newgeoms),'sub_count':len(units),'main_count':len(groups)}
        render_map(g('final'),g('final_rivers'),g('water'),g('bg_basins'),g('bg_rivers'),str(work/MAP_NAME),stats,main_basins=g('main_basins'))
        # SHP导出量化可能产生厘米以下细缝；必须按正式导出几何再次核验。
        exported=next(arcpy.da.SearchCursor(str(work/BOUNDARY_NAME),['SHAPE@']))[0]
        exported_holes=math.fsum(h.area for h in inner_holes(exported,water.projectAs(exported.spatialReference)))
        if exported_holes>1.0:
            raise ValueError('导出后内部孔洞超过1平方米精度质检容差')
        arcpy.management.ClearWorkspaceCache()
        names=(BOUNDARY_NAME,SUB_NAME,MAIN_NAME,RIVER_NAME)
        for name in names:
            final=HERE/name
            if arcpy.Exists(str(final)) and not arcpy.TestSchemaLock(str(final)):
                raise RuntimeError('旧成果被锁定：'+name)
        for name in names:
            final=HERE/name;staged=work/name
            if arcpy.Exists(str(final)):arcpy.management.Delete(str(final))
            for suffix in ('.shp','.shx','.dbf','.prj','.cpg','.sbn','.sbx'):
                if staged.with_suffix(suffix).exists():shutil.copy2(staged.with_suffix(suffix),final.with_suffix(suffix))
        shutil.copy2(work/MAP_NAME,HERE/MAP_NAME)
        # 上次整体成果已由新边界文件承接，清理旧误导名称。
        if arcpy.Exists(str(HERE/OLD_BASIN_NAME)):
            if not arcpy.TestSchemaLock(str(HERE/OLD_BASIN_NAME)):
                log({'old_name_removal':'locked','path':str(HERE/OLD_BASIN_NAME)})
            else:arcpy.management.Delete(str(HERE/OLD_BASIN_NAME))
        log({'completed':True,'subbasins':count(HERE/SUB_NAME),'main_basins':count(HERE/MAIN_NAME),
             'area_km2':total_area,'river_count':count(HERE/RIVER_NAME),'filled_holes_m2':math.fsum(x['area_m2'] for x in decisions),
             'remaining_holes_m2':remaining,'export_precision_gaps_m2':exported_holes,
             'geometry':'passed','main_groups':'HYDRO_NEXT_DOWN_verified_COAST_source_groups'})
        arcpy.management.ClearWorkspaceCache()


def run_isolated():
    executable=Path(sys.executable)
    if executable.name.lower() not in ('python.exe','python'):
        executable=Path(arcpy.GetInstallInfo()['InstallDir'])/'bin/Python/envs/arcgispro-py3/python.exe'
    HERE.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='_step11_',dir=str(HERE)))
    try:
        result=subprocess.run([str(executable),'-B',str(Path(__file__).resolve()),'--worker',str(work)],check=False)
    finally:
        if work.resolve().parent!=HERE.resolve() or not work.name.startswith('_step11_'):
            raise RuntimeError('临时目录路径校验失败')
        shutil.rmtree(work)
        log({'temporary_data':'removed'})
    if result.returncode:
        raise RuntimeError('Step11工作进程失败：'+str(result.returncode))


if __name__=='__main__':
    if '--worker' in sys.argv:
        main(Path(sys.argv[sys.argv.index('--worker')+1]))
    else:
        run_isolated()
