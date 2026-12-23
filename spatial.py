"""Object relationships and independently audited spatial-continuity products."""
from pathlib import Path
from argparse import Namespace
import argparse
import hashlib
import importlib.util
import math
from common import ROOT, read_json, write_json, write_csv, hashes, digest, exit_code

CRS='EPSG:6933'
VENDOR=ROOT/'vendor/three_layer_continuity.py'

def load_native():
    spec=importlib.util.spec_from_file_location('continuity_vendored',VENDOR)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def load_layer(path):
    import geopandas as gpd
    frame=gpd.read_file(path)
    if frame.crs is None:raise ValueError('缺少坐标系，禁止猜测EPSG:4326：'+str(path))
    if frame.empty or frame.geometry.is_empty.any() or frame.geometry.isna().any():raise ValueError('输入为空或有空几何')
    return frame.to_crs(CRS)

def object_id(kind,label,geom):
    return kind+'_'+hashlib.sha256((str(label)+geom.wkb_hex).encode()).hexdigest()[:16]

def inspect_relations(bay,catchments,estuaries,tolerance_m):
    """Geometric evidence is not independent hydrological validation."""
    rows=[];bay_geom=bay.geometry.union_all();bid=bay.iloc[0]['object_id']
    for _,c in catchments.iterrows():
        distance=bay_geom.distance(c.geometry)
        rows.append({'relation':'catchment_bay','from_id':c.object_id,'to_id':bid,
          'evidence':'bay_seeded_catchment_and_spatial_distance','distance_m':distance,
          'overlap_m2':bay_geom.intersection(c.geometry).area,
          'status':'spatially_supported' if distance<=tolerance_m else 'review_required'})
    for e in estuaries:
        geom=e['geometry'];lower=e['lower'];upper=e['upper'];line=e['mainstem'];eid=e['object_id']
        distance=lower.distance(bay_geom)
        rows.append({'relation':'estuary_bay','from_id':eid,'to_id':bid,
          'evidence':'selected_river_id_and_lower_bound_geometry','distance_m':distance,
          'overlap_m2':geom.intersection(bay_geom).area,'river_id':e['river_id'],
          'lower_intersects_estuary':lower.intersects(geom),
          'status':'spatially_supported' if distance<=tolerance_m and lower.distance(geom)<=tolerance_m else 'review_required'})
        linked=0
        for _,c in catchments.iterrows():
            intersection=line.intersection(c.geometry).length
            source_id=c.get('PARENT_ID',c.get('HYBAS_ID'))
            try:source_id=int(source_id)
            except (ValueError,TypeError,OverflowError):source_id=None
            topology_match=source_id is not None and source_id in e.get('hybas_ids',set())
            if intersection<=0 and not topology_match:continue
            linked+=1
            rows.append({'relation':'catchment_estuary','from_id':c.object_id,'to_id':eid,
              'river_id':e['river_id'],'evidence':'source_hybas_and_river_path' if topology_match else 'same_selected_river_and_path_intersection',
              'source_hybas_id':source_id,'source_topology_match':topology_match,
              'mainstem_length_in_unit_m':intersection,'mainstem_fraction':intersection/max(line.length,1e-12),
              'upper_to_mainstem_m':upper.distance(line),
              'upper_to_estuary_m':upper.distance(geom),'mainstem_intersects_estuary':line.intersects(geom),
              'status':('source_and_geometry_supported' if topology_match else 'candidate_link') if intersection>0 and upper.distance(line)<=tolerance_m and upper.distance(geom)<=tolerance_m and line.intersects(geom) else 'review_required'})
        if not linked:rows.append({'relation':'catchment_estuary','from_id':None,'to_id':eid,
           'river_id':e['river_id'],'evidence':'no_mainstem_catchment_intersection','status':'review_required'})
    return rows

def run(manifest_path,output,execute=False):
    manifest_path=Path(manifest_path).resolve();m=read_json(manifest_path);output=Path(output).resolve()
    cfg=m.get('settings',{});tol=float(cfg.get('tolerance_m',100));gap=float(cfg.get('max_gap_km2',5))
    if not math.isfinite(tol) or tol<0 or not math.isfinite(gap) or gap<0:raise ValueError('容差和面积上限必须为有限非负数')
    name=m['bay_name']
    if not name or name in ('.','..') or any(c in name for c in '<>:"/\\|?*'):raise ValueError('不安全的海湾名称')
    def path(value):
        p=Path(value);return p.resolve() if p.is_absolute() else (manifest_path.parent/p).resolve()
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'plan.json',{'version':'1.1.0','executed':False,'stages':['relationships','continuity'],
       'source_manifest':str(manifest_path),'settings':{'tolerance_m':tol,'max_gap_km2':gap},
       'geometry_policy':'originals_retained_partition_separate','native_sha256':digest(VENDOR)})
    if not execute:return 0
    try:
        import geopandas as gpd
        from shapely import union_all
        bay=load_layer(path(m['bay_water']));catch=load_layer(path(m['catchments']))
        if not bay.geom_type.isin(['Polygon','MultiPolygon']).all() or not catch.geom_type.isin(['Polygon','MultiPolygon']).all():raise ValueError('海湾和流域必须为面')
        bay['object_id']=[object_id('bay',name,g) for g in bay.geometry]
        # One conceptual bay can contain multiple geometry rows; keep a single stable bay ID.
        bid=object_id('bay',name,union_all(bay.geometry));bay['object_id']=bid
        catch['object_id']=[object_id('catchment',row.get('UNIT_ID',index),row.geometry) for index,row in catch.iterrows()]
        estuaries=[];source_paths=[path(m['bay_water']),path(m['catchments'])]
        seen=set();invalid=int((~bay.geometry.is_valid).sum()+(~catch.geometry.is_valid).sum())
        for e in m.get('estuaries',[]):
            rid=str(e['river_id'])
            if rid in seen:raise ValueError('重复河口river_id')
            seen.add(rid)
            layers={key:load_layer(path(e[key])) for key in ('extent','lower','upper','mainstem')}
            if not layers['extent'].geom_type.isin(['Polygon','MultiPolygon']).all():raise ValueError('河口范围必须为面')
            if not all(layers[k].geom_type.isin(['LineString','MultiLineString']).all() for k in ('lower','upper','mainstem')):raise ValueError('上下界与干流必须为线')
            invalid+=int((~layers['extent'].geometry.is_valid).sum())
            geom=union_all(layers['extent'].geometry)
            hybas_ids=set()
            if e.get('source_reaches'):
                source=load_layer(path(e['source_reaches']));source_paths.append(path(e['source_reaches']))
                if 'HYBAS_L12' not in source:raise ValueError('源河段缺少HYBAS_L12')
                hybas_ids={int(v) for v in source['HYBAS_L12'].dropna()}
            estuaries.append({'river_id':rid,'geometry':geom,'hybas_ids':hybas_ids,'object_id':object_id('estuary',rid,geom),
                **{k:union_all(layers[k].geometry) for k in ('lower','upper','mainstem')}})
            source_paths.extend(path(e[k]) for k in ('extent','lower','upper','mainstem'))
        if invalid:raise ValueError('原始面存在无效几何；先复核源成果，不让连续性脚本静默修复')
        rows=inspect_relations(bay,catch,estuaries,tol)
        write_json(output/'relationships.json',{'scope':'original_extraction_geometries','bay_id':bid,
            'relations':rows,'interpretation':'geometric evidence and candidate links; not independent hydrological validation'})
        fields=sorted({k for row in rows for k in row})
        write_csv(output/'relationships.csv',rows,fields)
        objects=output/'original_objects.gpkg'
        bay.to_file(objects,layer='bay_original',driver='GPKG',index=False)
        catch.to_file(objects,layer='catchments_original',driver='GPKG',index=False)
        if estuaries:
            gpd.GeoDataFrame([{k:e[k] for k in ('river_id','object_id','geometry')} for e in estuaries],crs=CRS).to_file(objects,layer='estuaries_original',driver='GPKG',index=False)
        source_paths.extend(path(m[k]) for k in ('network','mouth_line') if m.get(k))
        native=load_native();audit={'input_hashes':hashes(source_paths),'native_sha256':digest(VENDOR),
            'relation_counts':{kind:sum(r['relation']==kind for r in rows) for kind in ('catchment_bay','catchment_estuary','estuary_bay')}}
        if not estuaries:
            audit.update(status='completed_with_review',continuity_status='skipped_no_estuary',
                         reason='仅有海湾与流域；不伪造第三类面')
        else:
            staging=output/'continuity_inputs'
            for folder in ('bay','basin','estuary'): (staging/folder).mkdir(parents=True)
            bp=staging/'bay'/f'CBBD-000_{name}.gpkg';cp=staging/'basin'/f'{name}.gpkg';ep=staging/'estuary'/f'{name}.gpkg'
            bay.to_file(bp,layer='海湾范围',driver='GPKG',index=False)
            catch.to_file(cp,layer='流域范围',driver='GPKG',index=False)
            if m.get('network'):load_layer(path(m['network'])).to_file(cp,layer='河网',driver='GPKG',index=False)
            if m.get('mouth_line'):load_layer(path(m['mouth_line'])).to_file(bp,layer='湾口线',driver='GPKG',index=False)
            all_estuary=union_all([e['geometry'] for e in estuaries])
            gpd.GeoDataFrame([{'geometry':all_estuary}],crs=CRS).to_file(ep,layer='estuary_range',driver='GPKG',index=False)
            work=union_all([union_all(bay.geometry),union_all(catch.geometry)])
            outside=all_estuary.difference(work)
            if not outside.is_empty:gpd.GeoDataFrame([{'geometry':outside}],crs=CRS).to_file(objects,layer='estuary_outside_work_area',driver='GPKG',index=False)
            result=native.process_one(name,Namespace(bay_dir=staging/'bay',basin_dir=staging/'basin',
                estuary_dir=staging/'estuary',out_dir=output/'continuous',max_gap_km2=gap,force=False))
            if result['状态']!='完成':raise ValueError('空间连续性处理未完成：'+result['状态'])
            destination=Path(result['输出'])
            parts={k:gpd.read_file(destination,layer=k).to_crs(CRS).geometry.union_all() for k in ('海湾范围','河口','流域范围')}
            if any(g.is_empty or not g.is_valid for g in parts.values()):raise ValueError('连续成果存在空或无效要素；不能作为完整三要素成果')
            overlaps={a+' / '+b:parts[a].intersection(parts[b]).area for a,b in [('海湾范围','河口'),('海湾范围','流域范围'),('河口','流域范围')]}
            if any(area>1 for area in overlaps.values()):raise ValueError('连续成果残留超过1平方米的交叠')
            raw={'海湾范围':union_all(bay.geometry),'河口':all_estuary,'流域范围':union_all(catch.geometry)}
            audit.update(status='completed_with_review',continuity_status='completed',native_result=result,
                output_hashes=hashes([destination]),residual_overlaps_m2=overlaps,
                estuary_outside_work_area_m2=outside.area,
                changes={k:{'before_m2':raw[k].area,'after_m2':parts[k].area,
                   'removed_m2':raw[k].difference(parts[k]).area,'added_m2':parts[k].difference(raw[k]).area} for k in parts},
                reason='关系针对原对象；连续成果为单独派生分区，需核对裁剪与补隙，不升级为独立精度通过')
        write_json(output/'status.json',audit)
        return 2
    except Exception as exc:
        write_json(output/'status.json',{'status':'failed','error':str(exc)});raise

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--execute',action='store_true');a=ap.parse_args(argv)
    return run(a.manifest,a.output,a.execute)

if __name__=='__main__':raise SystemExit(main())
