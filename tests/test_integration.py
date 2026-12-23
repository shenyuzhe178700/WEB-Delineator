import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from argparse import Namespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import exact_id, quality, read_json, write_csv, write_json
from rivers import main_chain, catalogue, select
from estuary import build_plan

def reach(rid,down,grade=1,classic=1,area=10):
    return {'HYRIV_ID':rid,'NEXT_DOWN':down,'MAIN_RIV':1,'ORD_STRA':grade,
            'ORD_CLAS':classic,'UPLAND_SKM':area,'ENDORHEIC':0}

class TopologyTests(unittest.TestCase):
    def test_keep_low_order_headwater(self):
        self.assertEqual(main_chain([reach(1,0,3),reach(2,1,2),reach(3,2,1)],1),[1,2,3])

    def test_mainstem_before_branch(self):
        self.assertEqual(main_chain([reach(1,0,4),reach(2,1,3,1),reach(3,1,3,2,100)],1),[1,2])

    def test_missing_outlet_not_guessed(self):
        with self.assertRaisesRegex(ValueError,'缺少'):main_chain([reach(2,0,3)],1)

    def test_disconnected_cycle_not_ignored(self):
        with self.assertRaisesRegex(ValueError,'循环'):
            main_chain([reach(1,0,3),reach(2,3),reach(3,2)],1)

    def test_missing_downstream_rejected(self):
        with self.assertRaisesRegex(ValueError,'不完整'):main_chain([reach(1,0,3),reach(2,9)],1)

    def test_multiple_outlets_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError,'多个出口'):main_chain([reach(1,0,3),reach(2,0,3)],1)

    def test_duplicate_reach_rejected(self):
        with self.assertRaisesRegex(ValueError,'重复'):main_chain([reach(1,0,3),reach(1,0,3)],1)

    def test_inland_outlet_rejected(self):
        row=reach(1,0,3);row['ENDORHEIC']=1
        with self.assertRaisesRegex(ValueError,'外流'):main_chain([row],1)

    def test_exact_id(self):
        self.assertEqual(exact_id('40869926.0'),40869926)
        for value in (None,True,1.5,float('nan')):
            with self.assertRaises(ValueError):exact_id(value)

class QualityTests(unittest.TestCase):
    def test_review_not_failure(self):
        self.assertEqual(quality('bay','REVIEW')['execution_status'],'completed_with_review')

    def test_completed_not_external_accuracy(self):
        q=quality('estuary','completed',geometry_checked=True)
        self.assertEqual(q['quality_status'],'internal_checks_passed')
        self.assertEqual(q['external_accuracy'],'not_evaluated')

    def test_evidence_blocks(self):
        self.assertEqual(quality('estuary','insufficient_evidence')['execution_status'],'blocked')

    def test_plan_not_success(self):
        self.assertEqual(quality('bay','planned')['execution_status'],'planned')

class HandoffTests(unittest.TestCase):
    def setUp(self):
        import geopandas as gpd
        from shapely.geometry import LineString,Polygon
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.network=self.root/'network.shp';self.water=self.root/'water.shp'
        rows=[{**reach(1,0,3),'geometry':LineString([(0,0),(0,100)])},
              {**reach(2,1,2),'geometry':LineString([(0,100),(0,200)])},
              {**reach(3,2,1),'geometry':LineString([(0,200),(0,300)])},
              {**reach(9,0,2),'MAIN_RIV':9,'geometry':LineString([(100,0),(100,100)])}]
        gpd.GeoDataFrame(rows,crs=32650).to_file(self.network,index=False)
        gpd.GeoDataFrame([{'geometry':Polygon([(-100,-100),(200,-100),(200,0),(-100,0)])}],crs=32650).to_file(self.water,index=False)
        self.output=self.root/'catalogue'
        self.cat=catalogue(self.network,self.water,self.output,'test')

    def test_catalogue_filter_and_full_chain(self):
        self.assertEqual(len(self.cat['candidates']),1)
        row=self.cat['candidates'][0]
        self.assertTrue(row['ready'])
        self.assertEqual(row['reach_count'],3)
        self.assertFalse(row['selected'])
        self.assertTrue(self.cat['excluded'])

    def selection_csv(self,confirmed=True,selected=True):
        path=self.root/'selection.csv'
        write_csv(path,[{'river_id':'1','selected':int(selected),'mouth_confirmed':int(confirmed)}])
        return path

    def test_explicit_selection_to_plan(self):
        selection=self.root/'selected.json'
        select(self.output/'catalogue.json',self.selection_csv(),selection)
        project=self.root/'project.json'
        write_json(project,{'modules':{'estuary':str(Path(__file__).resolve().parents[3]/'河口范围提取_A3B2T3')},
                            'environments':{'estuary_python':None,'upper_python':None}})
        # Avoid dependency on real algorithm installation in the test fixture.
        module=self.root/'module';module.mkdir();(module/'run_pipeline.py').write_text('# fixture')
        p=read_json(project);p['modules']['estuary']=str(module);write_json(project,p)
        plan=build_plan(project,selection,self.root/'run',self.root/'upper.json')
        self.assertFalse(plan['executed'])
        self.assertIn('--no-dams',plan['jobs'][0]['command'])
        self.assertIn('--mouth-reference',plan['jobs'][0]['command'])

    def test_selection_requires_mouth_confirmation(self):
        with self.assertRaisesRegex(ValueError,'确认'):
            select(self.output/'catalogue.json',self.selection_csv(False),self.root/'selected.json')

    def test_empty_selection_not_all(self):
        with self.assertRaisesRegex(ValueError,'尚未选择'):
            select(self.output/'catalogue.json',self.selection_csv(selected=False),self.root/'selected.json')

    def test_candidate_change_invalidates_selection(self):
        path=Path(self.cat['candidates'][0]['mouth_reference'])
        path.write_text('lon,lat\n0,0\n')
        with self.assertRaisesRegex(ValueError,'已变化'):
            select(self.output/'catalogue.json',self.selection_csv(),self.root/'selected.json')

class CatchmentRunnerTests(unittest.TestCase):
    def setUp(self):
        import catchment
        self.runner=catchment
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.output=self.root/'run'
        self.source=self.root/'source.txt';self.source.write_text('source')
        self.module=self.root/'module';self.module.mkdir()
        (self.module/'run_step.py').write_text('# fake entry, never executed')
        self.cfg={'water_polygon':str(self.source),'sources':{},'bay_name':'test'}
        self.plan={'module':str(self.module),'python':sys.executable,
                   'steps':[{'step':s,'dependencies':[] if s==2 else [2],
                             'script':str(self.module/'run_step.py'),
                             'outputs':[str(self.output/f'{s}.txt')]} for s in (2,3)]}
        self.args=Namespace(project=self.root/'project.json',output=self.output,execute=True,resume=False)
        self.executed=[]

    def fake_launch(self,command,log):
        if '--outputs' in command or '--record' in command:return 0
        step=int(command[3]);self.executed.append(step)
        (self.output/f'{step}.txt').write_text(f'validated fixture {step}')
        return 0

    def call(self,launch=None):
        with mock.patch.object(self.runner,'build_plan',return_value=(self.cfg,self.plan)), \
             mock.patch.object(self.runner,'launch',side_effect=launch or self.fake_launch):
            return self.runner.run(self.args)

    def test_serial_and_hash_validated_resume(self):
        self.assertEqual(self.call(),0)
        self.assertEqual(self.executed,[2,3])
        self.args.resume=True;self.executed=[]
        self.assertEqual(self.call(),0)
        self.assertEqual(self.executed,[])

    def test_changed_output_rejected(self):
        self.call();(self.output/'2.txt').write_text('changed')
        self.args.resume=True
        with self.assertRaisesRegex(ValueError,'成果已改变'):self.call()

    def test_changed_input_rejected(self):
        self.call();self.source.write_text('different source')
        self.args.resume=True
        with self.assertRaisesRegex(ValueError,'已变化'):self.call()

    def test_failed_step_never_runs_downstream(self):
        def fail(command,log):
            if '--record' in command:return 0
            self.executed.append(int(command[3]));return 1
        with self.assertRaisesRegex(RuntimeError,'Step2'):self.call(fail)
        self.assertEqual(self.executed,[2])
        self.assertEqual(read_json(self.output/'status.json')['status'],'failed')
        self.assertFalse((self.output/'.running.lock').exists())

    def test_output_check_blocks_downstream(self):
        def block(command,log):
            if '--outputs' in command:return 1
            return self.fake_launch(command,log)
        self.assertEqual(self.call(block),2)
        self.assertEqual(self.executed,[2])
        self.assertEqual(read_json(self.output/'status.json')['status'],'blocked')

if __name__=='__main__':unittest.main()
