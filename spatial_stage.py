"""Prepare explicit original-object inputs and dispatch the spatial stage."""
from pathlib import Path
import sys
from common import read_json, write_json
from catchment import expected_outputs,launch

def finish(project_path,project,output,state):
    cfg=project.get('spatial',{})
    if not cfg.get('enabled',False):return None
    previous=state['stages'].get('spatial')
    if previous and previous.get('status')!='failed':
        from common import digest
        for path,value in previous.get('output_hashes',{}).items():
            if not Path(path).is_file() or digest(Path(path))!=value:raise ValueError('空间衔接成果已改变')
        return previous
    outputs=expected_outputs(output/'catchment/data'/project['bay_name'],project['bay_name'])[11]
    m={'bay_name':project['bay_name'],'bay_water':state['stages']['bay']['water'],
       'catchments':str(outputs[0]),'network':state['stages']['catchment']['network'],
       'settings':{'tolerance_m':cfg.get('tolerance_m',100),'max_gap_km2':cfg.get('max_gap_km2',5)},'estuaries':[]}
    selected={r['river_id']:r for r in read_json(output/'selected_rivers.json').get('rivers',[])} if (output/'selected_rivers.json').is_file() else {}
    e=state['stages'].get('estuary',{})
    if e.get('result'):
        records=read_json(e['result'])
        if records['status']!='completed':
            return {'status':'blocked','reason':'所选河口尚未全部完成；不以缺失范围生成三要素连续成果'}
        for item in records['rivers']:
            base=Path(item['native_record']).parent
            for r in read_json(base/'summary.json'):
                if r['status']!='completed':raise ValueError('河口未完成')
                rid=str(r['river_id']);folder=base/'results'/rid
                m['estuaries'].append({'river_id':rid,'extent':str(folder/'estuary_extent.shp'),
                    'lower':str(folder/'lower_boundary.shp'),'upper':str(folder/'upper_boundary_transect.shp'),
                    'mainstem':selected.get(rid,{}).get('mainstem_shp',str(folder/'tidal_mainstem.shp'))})
                source=Path(m['estuaries'][-1]['mainstem']).with_name('source_reaches.shp')
                if source.is_file():m['estuaries'][-1]['source_reaches']=str(source)
    attempts=list(output.glob('spatial_attempt_*'));target=output/f'spatial_attempt_{len(attempts)+1:03d}'
    manifest=output/f'spatial_input_{len(attempts)+1:03d}.json';write_json(manifest,m)
    python=project['environments'].get('spatial_python') or project['environments'].get('catalogue_python') or sys.executable
    code=launch([python,'-B',str(Path(__file__).with_name('spatial.py')),'--manifest',str(manifest),
                 '--output',str(target),'--execute'],output/f'{target.name}.log')
    result=read_json(target/'status.json')
    expected=2 if result['status']=='completed_with_review' else 0 if result['status']=='completed' else 1
    if code!=expected or result['status']=='failed':raise ValueError('空间阶段失败或状态冲突')
    from common import hashes
    files=[p for p in target.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.gpkg')]
    return {'status':result['status'],'result':str(target/'status.json'),'output_hashes':hashes(files)}
