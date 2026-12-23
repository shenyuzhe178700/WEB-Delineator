"""HydroRIVERS mainstem catalogue, explicit customer selection and handoff."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import html
import json
import math
from pathlib import Path
from common import ROOT, exact_id, hashes, now, read_json, write_csv, write_json

REQUIRED = {'HYRIV_ID','NEXT_DOWN','MAIN_RIV','ORD_STRA','ENDORHEIC'}

def number(row, key, default=0):
    try:
        value=float(row.get(key,default))
        return value if math.isfinite(value) else default
    except (ValueError,TypeError):
        return default

def main_chain(records, root_id):
    """Choose one upstream branch; never drop low-order upstream reaches first."""
    by_id = {}
    upstream = defaultdict(list)
    for row in records:
        rid, down = exact_id(row['HYRIV_ID']), exact_id(row['NEXT_DOWN'])
        if rid in by_id:
            raise ValueError(f'HYRIV_ID 重复：{rid}')
        by_id[rid]=row
        upstream[down].append(rid)
    if root_id not in by_id:
        raise ValueError('缺少 MAIN_RIV 指定的出口河段；不能从裁剪河网猜出口')
    if exact_id(by_id[root_id]['NEXT_DOWN']) != 0 or exact_id(by_id[root_id]['ENDORHEIC']) != 0:
        raise ValueError('出口不是已识别的外流网络终点')
    if any(rid != root_id and exact_id(row['NEXT_DOWN']) == 0 for rid,row in by_id.items()):
        raise ValueError('同组含多个出口，不能直接按单一干流交接')
    # Validate all group links so isolated loops cannot silently disappear.
    done=set()
    for start in by_id:
        current=start
        seen=set()
        while current and current not in done:
            if current in seen:
                raise ValueError('NEXT_DOWN 存在循环')
            if current not in by_id:
                raise ValueError('组内下游链不完整')
            seen.add(current)
            current=exact_id(by_id[current]['NEXT_DOWN'])
        done.update(seen)
    chain=[]
    current=root_id
    while True:
        chain.append(current)
        children=upstream.get(current,[])
        if not children:
            break
        # Same interpretation as existing project: prefer classical mainstem,
        # then Strahler order, upstream drainage area, discharge and reach length.
        def rank(rid):
            row=by_id[rid]
            return (number(row,'ORD_CLAS',999999),-number(row,'ORD_STRA'),
                    -number(row,'UPLAND_SKM'),-number(row,'DIS_AV_CMS'),
                    -number(row,'LENGTH_KM'),rid)
        current=min(children,key=rank)
    return chain

def svg_preview(path, water, line):
    """Local metric preview, without external map tiles or web requests."""
    geoms=[water,line]
    minx=min(g.bounds[0] for g in geoms);miny=min(g.bounds[1] for g in geoms)
    maxx=max(g.bounds[2] for g in geoms);maxy=max(g.bounds[3] for g in geoms)
    scale=min(740/max(maxx-minx,1),440/max(maxy-miny,1))
    def coords(points):
        return ' '.join(f'{20+(x-minx)*scale:.2f},{460-(y-miny)*scale:.2f}' for x,y,*_ in points)
    polygons=list(water.geoms) if water.geom_type=='MultiPolygon' else [water]
    shapes=[]
    for polygon in polygons:
        if polygon.geom_type!='Polygon':continue
        parts=['M '+coords(polygon.exterior.coords)+' Z']
        parts.extend('M '+coords(ring.coords)+' Z' for ring in polygon.interiors)
        shapes.append(f'<path d="{" ".join(parts)}" fill="#d7eaf1" fill-rule="evenodd" stroke="#7198a7"/>')
    shapes.append(f'<polyline points="{coords(line.coords)}" fill="none" stroke="#d95a33" stroke-width="2.5"/>')
    shapes.append(f'<circle cx="{20+(line.coords[0][0]-minx)*scale:.2f}" cy="{460-(line.coords[0][1]-miny)*scale:.2f}" r="5" fill="#c33131"/>')
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 500">'+''.join(shapes)+
                    '<text x="20" y="490" font-size="14">橙色：候选干流；红点：待确认下游端；蓝色：输入海湾水体</text></svg>',encoding='utf-8')

def catalogue(network, water_path, output, bay, min_order=3, proximity_m=2000):
    import geopandas as gpd
    from shapely.geometry import LineString, Point
    from shapely.ops import linemerge, unary_union
    network,water_path,output=map(lambda p:Path(p).resolve(),(network,water_path,output))
    if min_order<3:
        raise ValueError('本版候选门槛不得低于三级')
    dataset_hashes=hashes([network,water_path])
    frame=gpd.read_file(network)
    if frame.empty or frame.crs is None:
        raise ValueError('河网为空或缺少坐标系')
    frame.columns=[c.upper() if c!='geometry' else c for c in frame.columns]
    missing=REQUIRED-set(frame.columns)
    if missing:raise ValueError('河网缺少字段：'+','.join(sorted(missing)))
    if not frame.geom_type.eq('LineString').all():
        raise ValueError('首版需要单部件河段；禁止自动删分支或填补断口')
    if frame.geometry.is_empty.any() or not frame.geometry.is_valid.all():
        raise ValueError('河网存在空或无效几何')
    for key in REQUIRED:
        frame[key]=frame[key].map(exact_id)
    if frame.HYRIV_ID.duplicated().any():raise ValueError('全网 HYRIV_ID 重复')
    metric=frame.estimate_utm_crs()
    if metric is None:raise ValueError('无法确定研究区工作投影')
    projected=frame.to_crs(metric)
    water=gpd.read_file(water_path)
    if water.empty or water.crs is None or not water.geom_type.isin(['Polygon','MultiPolygon']).all():
        raise ValueError('需要具有坐标系的非空海湾水体面')
    if not water.geometry.is_valid.all():raise ValueError('水体几何无效，禁止静默修补')
    water_union=unary_union(water.to_crs(metric).geometry.tolist())
    output.mkdir(parents=True,exist_ok=False)
    candidates=[];excluded=[]
    for main_id,group in projected.groupby('MAIN_RIV',sort=True):
        main_id=exact_id(main_id)
        if group.ORD_STRA.max()<min_order:
            excluded.append({'river_id':str(main_id),'reason':'整组最高 Strahler 等级低于门槛'})
            continue
        row={'river_id':str(main_id),'display_name':f'河流 {main_id}', 'selected':False,
             'mouth_confirmed':False,'ready':False,'quality_status':'review_required',
             'issues':[],'mainstem_shp':None,'preview':None}
        try:
            chain=main_chain(group.drop(columns='geometry').to_dict('records'),main_id)
            selected=group.set_index('HYRIV_ID',drop=False).loc[chain].copy()
            grade=int(selected.ORD_STRA.max())
            if grade<min_order:
                excluded.append({'river_id':str(main_id),'reason':'所选主链最高 Strahler 等级低于门槛'})
                continue
            lines=selected.geometry.tolist()
            merged=lines[0] if len(lines)==1 else linemerge(lines)
            if merged.geom_type!='LineString' or not merged.is_simple or not merged.is_valid:
                raise ValueError('主链无法无缝合并为无自交单线；需修核源数据')
            root=lines[0]
            endpoints=[Point(root.coords[0]),Point(root.coords[-1])]
            if len(lines)>1:
                distances=[p.distance(lines[1]) for p in endpoints]
                if abs(distances[0]-distances[1])<0.05:
                    raise ValueError('出口河段下游端方向不明确')
                mouth=endpoints[0 if distances[0]>distances[1] else 1]
            else:
                distances=[p.distance(water_union) for p in endpoints]
                if abs(distances[0]-distances[1])<0.05:
                    raise ValueError('单河段两端口门证据相近，需要外部方向依据')
                mouth=endpoints[0 if distances[0]<distances[1] else 1]
            if min(Point(merged.coords[0]).distance(mouth),Point(merged.coords[-1]).distance(mouth))>0.05:
                raise ValueError('拓扑出口与合并线端点不一致')
            if Point(merged.coords[0]).distance(mouth)>Point(merged.coords[-1]).distance(mouth):
                merged=LineString(list(merged.coords)[::-1])
            distance=mouth.distance(water_union)
            if distance>proximity_m:
                raise ValueError(f'出口距输入海湾水体 {distance:.1f} m，超过候选容差；不自动确认入湾')
            folder=output/'rivers'/str(main_id)
            folder.mkdir(parents=True)
            shp=folder/'mainstem.shp'
            selected['CHAIN_NO']=range(1,len(selected)+1)
            selected.to_file(folder/'source_reaches.shp',encoding='utf-8',index=False)
            gpd.GeoDataFrame([{'RIVER_ID':str(main_id),'RIV_ORDER':grade,'geometry':merged}],crs=metric).to_file(shp,encoding='utf-8',index=False)
            mouth_ll=gpd.GeoSeries([mouth],crs=metric).to_crs(4326).iloc[0]
            write_csv(folder/'mouth_reference.csv',[{'lon':mouth_ll.x,'lat':mouth_ll.y}])
            svg_preview(folder/'preview.svg',water_union,merged)
            row.update(ready=True,river_order=grade,length_km=round(merged.length/1000,3),
                       reach_count=len(chain),reach_ids=chain,mouth_distance_m=round(distance,3),
                       mouth_lon=mouth_ll.x,mouth_lat=mouth_ll.y,
                       mainstem_shp=str(shp),preview=str(folder/'preview.svg'),
                       mouth_reference=str(folder/'mouth_reference.csv'),
                       input_hashes=hashes([shp,folder/'mouth_reference.csv']),
                       issues=['用户尚未确认主链和口门；源河网精度不等于高精度岸线'])
        except Exception as exc:
            row['issues']=[str(exc)]
        candidates.append(row)
    manifest={'version':'0.1.0','created_utc':now(),'bay_name':bay,'source_network':str(network),
              'water_polygon':str(water_path),'source_hashes':dataset_hashes,
              'order_rule':f'主链最高 ORD_STRA >= {min_order}',
              'mainstem_rule':'ORD_CLAS优先，再按Strahler、上游面积、流量、河长择支；保留完整主链',
              'metric_crs':str(metric),'proximity_m':proximity_m,
              'candidates':candidates,'excluded':excluded,'selection_required':True}
    write_json(output/'catalogue.json',manifest)
    fields=['selected','mouth_confirmed','river_id','display_name','river_order','length_km',
            'reach_count','ready','mouth_lon','mouth_lat','mainstem_shp','preview','issues']
    write_csv(output/'候选干流清单.csv', [{k:'; '.join(r[k]) if k=='issues' else r.get(k,'') for k in fields} for r in candidates],fields)
    write_csv(output/'排除记录.csv',excluded,['river_id','reason'])
    render_selection(output,manifest)
    print(f'候选 {len(candidates)} 条，可供核对 {sum(r["ready"] for r in candidates)} 条；默认均未选择。')
    return manifest

def render_selection(output, manifest):
    rows=[]
    for r in manifest['candidates']:
        rid=r['river_id']; disabled='' if r['ready'] else 'disabled'
        preview=f'<a target="_blank" href="rivers/{rid}/preview.svg">查看</a>' if r['ready'] else '无'
        cells=[rid, r['display_name'],str(r.get('river_order','')),str(r.get('length_km','')),
               '; '.join(r['issues'])]
        rows.append(f'<tr data-id="{rid}"><td><input class="pick" type="checkbox" {disabled}></td>'+
                    '<td><input class="mouth" type="checkbox" '+disabled+'></td>'+
                    ''.join('<td>'+html.escape(c)+'</td>' for c in cells)+f'<td>{preview}</td></tr>')
    document='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>选择河口分析干流</title>
<style>body{font:15px system-ui;margin:32px;color:#183849}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cad8df;padding:9px}th{background:#e7f0f4}button{padding:12px;margin:20px 0}input{width:20px;height:20px}</style>
<h1>选择需要提取河口范围的干流</h1><p>只列出达到三级及以上门槛的候选。先查看主线预览，再分别勾选“选择”和“口门已核对”。此页不会下载影像或运行算法。口门或主链不合理时不要确认，应先修正源数据。</p>
<table><thead><tr><th>选择</th><th>主链与口门已核对</th><th>编号</th><th>名称</th><th>Strahler等级</th><th>长度 km</th><th>待核对事项</th><th>预览</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table>
<button onclick="downloadSelection()">导出所选河流 selection.csv</button><p id="message"></p>
<script>function downloadSelection(){let lines=['selected,mouth_confirmed,river_id'];for(let tr of document.querySelectorAll('tbody tr')){if(tr.querySelector('.pick').checked){if(!tr.querySelector('.mouth').checked){document.getElementById('message').textContent='请先核对每条所选干流及口门。';return;}lines.push('1,1,'+tr.dataset.id);}}if(lines.length===1){document.getElementById('message').textContent='尚未选择河流。';return;}let a=document.createElement('a');let u=URL.createObjectURL(new Blob(['\\ufeff'+lines.join('\\r\\n')],{type:'text/csv;charset=utf-8'}));a.href=u;a.download='selection.csv';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);document.getElementById('message').textContent='已导出。请通过 select 命令导入，随后生成河口运行计划。';}</script></html>'''
    # JS strings need real escaped Unicode/newline sequences in the HTML source.
    (output/'选择河流.html').write_text(document,encoding='utf-8')

def is_true(value):
    return str(value).strip().lower() in ('1','true','yes','是')

def select(catalogue_path, selection_csv, output):
    cat=read_json(catalogue_path)
    if hashes([Path(cat['source_network']),Path(cat['water_polygon'])]) != cat['source_hashes']:
        raise ValueError('河网或海湾输入已变化，请重新生成候选清单')
    available={r['river_id']:r for r in cat['candidates']}
    with Path(selection_csv).open(encoding='utf-8-sig',newline='') as stream:
        requests=list(csv.DictReader(stream))
    chosen=[];seen=set()
    for request in requests:
        if not is_true(request.get('selected')):continue
        rid=str(exact_id(request['river_id']))
        if rid in seen:raise ValueError('重复选择：'+rid)
        seen.add(rid)
        if rid not in available:raise ValueError('不在预筛选清单中：'+rid)
        row=available[rid]
        if not row['ready'] or not is_true(request.get('mouth_confirmed')):
            raise ValueError('主链不可用或未确认口门：'+rid)
        if hashes([Path(row['mainstem_shp']),Path(row['mouth_reference'])]) != row['input_hashes']:
            raise ValueError('候选主线或口门参考已变化，请重新生成清单：'+rid)
        chosen.append({**row,'display_name':request.get('display_name') or row['display_name'],
                       'selected':True,'mouth_confirmed':True,
                       'quality_status':'user_confirmed_input',
                       'issues':['用户已确认输入；河口提取及独立精度尚未评价']})
    if not chosen:raise ValueError('尚未选择任何河流，禁止默认运行全部')
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    write_json(output,{'version':'0.1.0','bay_name':cat['bay_name'],'created_utc':now(),
                       'catalogue':str(Path(catalogue_path).resolve()),'rivers':chosen})
    print(f'已确认 {len(chosen)} 条干流；尚未运行河口算法。')

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='action',required=True)
    cat=sub.add_parser('catalogue')
    cat.add_argument('--network',type=Path,required=True)
    cat.add_argument('--water',type=Path,required=True)
    cat.add_argument('--output',type=Path,required=True)
    cat.add_argument('--bay',required=True)
    cat.add_argument('--project',type=Path,default=ROOT/'configs/project.example.json')
    cat.add_argument('--min-order',type=int)
    cat.add_argument('--proximity-m',type=float)
    sel=sub.add_parser('select')
    sel.add_argument('--catalogue',type=Path,required=True)
    sel.add_argument('--csv',type=Path,required=True)
    sel.add_argument('--output',type=Path,required=True)
    args=ap.parse_args(argv)
    if args.action=='catalogue':
        rule=read_json(args.project).get('river_selection',{})
        if rule.get('order_field','ORD_STRA')!='ORD_STRA':
            raise ValueError('本版仅支持 Strahler 等级 ORD_STRA，不能混用其他等级字段')
        order=args.min_order if args.min_order is not None else rule.get('min_order',3)
        proximity=args.proximity_m if args.proximity_m is not None else rule.get('mouth_proximity_m',2000)
        if not math.isfinite(proximity) or proximity<=0:
            raise ValueError('口门候选距离容差必须为有限正数')
        catalogue(args.network,args.water,args.output,args.bay,order,proximity)
    else:select(args.catalogue,args.csv,args.output)
    return 0

if __name__=='__main__':raise SystemExit(main())
