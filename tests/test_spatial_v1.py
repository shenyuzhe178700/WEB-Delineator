"""Synthetic spatial geometry only. No original business data are read."""
from pathlib import Path
import tempfile,sys,unittest
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import spatial,spatial_stage
from common import write_json,read_json

class SpatialTests(unittest.TestCase):
    def setUp(self):
        import geopandas as gpd
        from shapely.geometry import box,LineString
        self.gpd=gpd;self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        def layer(name,geom):
            p=self.root/(name+'.gpkg');gpd.GeoDataFrame([{'geometry':geom}],crs=6933).to_file(p,driver='GPKG');return str(p)
        self.e={'river_id':'1','extent':layer('estuary',box(8,4,12,6)),
          'lower':layer('lower',LineString([(12,4),(12,6)])),
          'upper':layer('upper',LineString([(8,4),(8,6)])),
          'mainstem':layer('mainstem',LineString([(2,5),(12,5)]))}
        self.manifest={'bay_name':'test','bay_water':layer('bay',box(10,0,20,10)),
          'catchments':layer('catchment',box(0,0,10,10)),'estuaries':[self.e],
          'settings':{'tolerance_m':1,'max_gap_km2':.00001}}
        self.path=self.root/'manifest.json';write_json(self.path,self.manifest)

    def test_original_relations_and_separate_continuous_partition(self):
        self.assertEqual(spatial.run(self.path,self.root/'out',True),2)
        status=read_json(self.root/'out/status.json')
        self.assertEqual(status['continuity_status'],'completed')
        self.assertTrue(all(x<=1 for x in status['residual_overlaps_m2'].values()))
        rows=read_json(self.root/'out/relationships.json')['relations']
        self.assertEqual({r['relation'] for r in rows},{'catchment_bay','catchment_estuary','estuary_bay'})
        raw=self.gpd.read_file(self.root/'out/original_objects.gpkg',layer='bay_original')
        self.assertAlmostEqual(raw.geometry.area.sum(),100)
        self.assertGreater(status['changes']['海湾范围']['removed_m2'],0)

    def test_no_estuary_still_has_bay_catchment_relations(self):
        self.manifest['estuaries']=[];write_json(self.path,self.manifest)
        spatial.run(self.path,self.root/'out',True)
        self.assertEqual(read_json(self.root/'out/status.json')['continuity_status'],'skipped_no_estuary')

    def test_estuary_outside_work_area_is_audited(self):
        from shapely.geometry import box
        p=self.root/'outside.gpkg';self.gpd.GeoDataFrame([{'geometry':box(8,4,22,6)}],crs=6933).to_file(p)
        self.manifest['estuaries'][0]['extent']=str(p);write_json(self.path,self.manifest)
        spatial.run(self.path,self.root/'out',True)
        self.assertGreater(read_json(self.root/'out/status.json')['estuary_outside_work_area_m2'],0)

    def test_originals_are_not_overwritten(self):
        from common import digest
        before=digest(self.manifest['bay_water']);spatial.run(self.path,self.root/'out',True)
        self.assertEqual(digest(self.manifest['bay_water']),before)

    def test_source_hybas_evidence_is_recorded(self):
        c=self.gpd.read_file(self.manifest['catchments']);c['PARENT_ID']=123
        p=self.root/'catchment_with_source.gpkg';c.to_file(p);self.manifest['catchments']=str(p)
        source=self.gpd.read_file(self.e['mainstem']);source['HYBAS_L12']=123
        p=self.root/'source_reaches.gpkg';source.to_file(p);self.manifest['estuaries'][0]['source_reaches']=str(p)
        write_json(self.path,self.manifest);spatial.run(self.path,self.root/'out',True)
        rows=read_json(self.root/'out/relationships.json')['relations']
        link=next(r for r in rows if r['relation']=='catchment_estuary')
        self.assertTrue(link['source_topology_match'])
        self.assertEqual(link['status'],'source_and_geometry_supported')

    def test_gap_rules_match_provided_script(self):
        n=spatial.load_native()
        self.assertEqual(n.classify_gap({'海湾范围'}),(None,'海湾自身孔洞_保留'))
        self.assertIsNone(n.classify_gap({'河口'})[0])
        self.assertEqual(n.classify_gap({'河口','流域范围'})[0],'流域范围')
        self.assertEqual(n.classify_gap({'海湾范围','河口'})[0],'海湾范围')

    def test_plan_does_not_read_layers(self):
        with mock.patch.object(spatial,'load_layer',side_effect=AssertionError('must not read')):
            self.assertEqual(spatial.run(self.path,self.root/'plan'),0)

    def test_invalid_tolerance_rejected(self):
        self.manifest['settings']['tolerance_m']=-1;write_json(self.path,self.manifest)
        with self.assertRaises(ValueError):spatial.run(self.path,self.root/'out')

    def test_blocked_estuary_never_fabricates_continuity(self):
        root=self.root/'flow';root.mkdir();write_json(root/'estuary_status.json',{'status':'blocked'})
        state={'stages':{'bay':{'water':self.manifest['bay_water']},'catchment':{'network':'unused'},
                         'estuary':{'result':str(root/'estuary_status.json')}}}
        result=spatial_stage.finish(None,{'bay_name':'test','spatial':{'enabled':True}},root,state)
        self.assertEqual(result['status'],'blocked')

if __name__=='__main__':unittest.main()
