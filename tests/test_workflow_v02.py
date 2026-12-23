"""Flow-only tests: temporary files and fake steps; no remote/GIS/model execution."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bay, estuary, workflow, catchment, check
from common import write_json, read_json, write_csv, hashes, aggregate
from configuration import project_config

def dataset(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.shp','.shx','.dbf','.prj'):
        path.with_suffix(suffix).write_text('synthetic contract placeholder, not spatial data')
    return path

class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.module=self.root/'module'
        (self.module/'scripts').mkdir(parents=True)
        (self.module/'scripts/run_workflow.py').write_text('# unused')
        (self.module/'run_pipeline.py').write_text('# unused')
        self.project=self.root/'project.json';self.upper=self.root/'upper.json'
        model=self.root/'model.yaml';model.write_text('# never loaded')
        write_json(self.upper,{'gee':{'project_id':'offline'},'fes2022b':{'fes_yaml':str(model)}})
        self.cfg=self.root/'catchment.json'
        write_json(self.cfg,{'bay_name':'demo','water_polygon':None,'sources':{},'parameters':{}})
        self.data={'bay_name':'demo','modules':{k:str(self.module) for k in ('bay','catchment','estuary')},
          'environments':{k:sys.executable for k in ('bay_python','estuary_python','upper_python','arcgis_python')},
          'catchment_config':str(self.cfg),'bay':{'input':'fixture.tif'},
          'estuary':{'mode':'online','upper_config':str(self.upper),'dams_enabled':False},
          'workflow':{'review_policy':'pause'}}
        write_json(self.project,self.data)
        self.selection=self.root/'selected.json'
        main=dataset(self.root/'main.shp');mouth=self.root/'mouth.csv';mouth.write_text('lon,lat\n0,0\n')
        self.candidate={'river_id':'1','display_name':'fixture river','ready':True,'selected':True,'mouth_confirmed':True,
                        'river_order':3,'mainstem_shp':str(main),'mouth_reference':str(mouth),
                        'input_hashes':hashes([main,mouth])}
        write_json(self.selection,{'bay_name':'demo','rivers':[self.candidate]})

    def native_estuary(self,command,native='completed',code=0,artifacts=True):
        target=Path(command[command.index('--output')+1])
        write_json(target/'pipeline_status.json',{'status':native})
        if native=='completed' and artifacts:
            write_json(target/'summary.json',[{'river_id':'1','status':'completed'}])
            folder=target/'results/1'
            for name in estuary.FINAL_LAYERS:dataset(folder/(name+'.shp'))
            write_json(folder/'result.json',{'river_id':'1','status':'completed'})
        return code

class ContractTests(Fixture):
    def test_empty_bay_plan_rejected(self):
        self.data['bay']={};write_json(self.project,self.data)
        with self.assertRaisesRegex(ValueError,'输入'):bay.run(self.project,self.root/'out')

    def test_mutually_exclusive_bay_inputs(self):
        self.data['bay']['scene']='x.tif';write_json(self.project,self.data)
        with self.assertRaises(ValueError):bay.run(self.project,self.root/'out')

    def test_online_dates_and_tide_required(self):
        with self.assertRaises(ValueError):bay.options_from_config({'bay':{'bbox':'0,0,1,1'}},[])
        with self.assertRaisesRegex(ValueError,'潮位'):
            bay.options_from_config({'bay':{'bbox':'0,0,1,1','start':'2024-01-01','end':'2025-01-01','project':'offline'}},[])

    def test_explicit_input_overrides_configured_mode(self):
        options=bay.options_from_config({'bay':{'bbox':'0,0,1,1'}},['--input','local.tif'])
        self.assertIn('--input',options);self.assertNotIn('--bbox',options)

    def test_shared_fes_environment_forwarded(self):
        p={'bay':{'bbox':'0,0,1,1','start':'2024-01-01','end':'2025-01-01','project':'offline','tide_source':'fes'},
           'resources':{'fes_yaml':'model.yaml'},'environments':{'upper_python':'fes-python'}}
        options=bay.options_from_config(p,[])
        self.assertEqual(options[options.index('--fes-python')+1],'fes-python')

    def test_shared_gee_project_forwarded(self):
        p={'gee':{'project_id':'shared'},'bay':{'bbox':[0,0,1,1],'start':'2024-01-01','end':'2025-01-01','noaa_station':'fixture'}}
        options=bay.options_from_config(p,[])
        self.assertEqual(options[options.index('--project')+1],'shared')

    def test_invalid_bbox_rejected_in_plan(self):
        with self.assertRaises(ValueError):
            bay.options_from_config({'bay':{'bbox':'2,0,1,1'}},[])

    def test_local_input_does_not_reuse_configured_fes(self):
        options=bay.options_from_config({'bay':{'bbox':'0,0,1,1','tide_source':'fes','fes_yaml':'x.yaml'}},['--input','x.tif'])
        self.assertNotIn('--fes-yaml',options)

    def test_bay_pass_without_paths_rejected(self):
        def fake(command,log):
            target=Path(command[command.index('--output')+1]);write_json(target/'workflow_result.json',{'status':'PASS'})
            return 0
        with mock.patch.object(bay,'launch',side_effect=fake):
            with self.assertRaises(ValueError):bay.run(self.project,self.root/'out',execute=True)

    def test_bay_pass_missing_sidecar_rejected(self):
        def fake(command,log):
            target=Path(command[command.index('--output')+1])
            main=dataset(target/'water.shp');line=dataset(target/'boundary.shp');main.with_suffix('.prj').unlink()
            write_json(target/'workflow_result.json',{'status':'PASS','artifacts':{'water_polygon_path':str(main),'boundary_path':str(line)}})
            return 0
        with mock.patch.object(bay,'launch',side_effect=fake):
            with self.assertRaises(FileNotFoundError):bay.run(self.project,self.root/'out',execute=True)

    def test_estuary_exit_status_conflict_fails(self):
        with mock.patch.object(estuary,'launch',side_effect=lambda c,l:self.native_estuary(c,code=2)):
            self.assertEqual(estuary.run(self.project,self.selection,self.root/'out',execute=True),1)

    def test_estuary_success_without_artifacts_fails(self):
        with mock.patch.object(estuary,'launch',side_effect=lambda c,l:self.native_estuary(c,artifacts=False)):
            self.assertEqual(estuary.run(self.project,self.selection,self.root/'out',execute=True),1)

    def test_estuary_verified_success(self):
        with mock.patch.object(estuary,'launch',side_effect=lambda c,l:self.native_estuary(c)):
            self.assertEqual(estuary.run(self.project,self.selection,self.root/'out',execute=True),0)

    def test_all_insufficient_stays_blocked(self):
        with mock.patch.object(estuary,'launch',side_effect=lambda c,l:self.native_estuary(c,native='insufficient_evidence',code=2,artifacts=False)):
            self.assertEqual(estuary.run(self.project,self.selection,self.root/'out',execute=True),2)
        self.assertEqual(read_json(self.root/'out/status.json')['status'],'blocked')

    def test_dams_and_t3_config_forwarded(self):
        dam=dataset(self.root/'dams.shp');config=self.root/'t3.json';write_json(config,{})
        self.data['resources']={'dams':str(dam)}
        self.data['estuary'].update(dams_enabled=True,config=str(config));write_json(self.project,self.data)
        cmd=estuary.build_plan(self.project,self.selection,self.root/'out')['jobs'][0]['command']
        self.assertIn('--dam-shp',cmd);self.assertNotIn('--no-dams',cmd)
        self.assertEqual(cmd[cmd.index('--config')+1],str(config))

    def test_local_mode_needs_no_gee_or_upper_python(self):
        self.data['estuary']={'mode':'case_root','case_root':str(self.root/'cases')}
        self.data['environments']['upper_python']=None;write_json(self.project,self.data)
        with mock.patch.object(estuary,'launch',side_effect=lambda c,l:self.native_estuary(c)):
            self.assertEqual(estuary.run(self.project,None,self.root/'out',execute=True),0)

    def test_local_selection_limits_river_id(self):
        self.data['estuary']={'mode':'case_root','case_root':str(self.root/'cases')};write_json(self.project,self.data)
        cmd=estuary.build_plan(self.project,self.selection,self.root/'out')['jobs'][0]['command']
        self.assertEqual(cmd[cmd.index('--river-id')+1],'1')
        self.assertNotIn('--upper-options',cmd)

    def test_environment_scope_ignores_unused_arcgis(self):
        self.data['estuary']={'mode':'case_root','case_root':str(self.root/'cases')}
        self.data['environments']['arcgis_python']=None;self.data['environments']['upper_python']=None
        write_json(self.project,self.data)
        report=check.inspect_project(self.project,modules=['estuary'])
        self.assertEqual(report['errors'],[])
        self.assertEqual([r['role'] for r in report['environments']],['estuary_python'])

    def test_relative_paths_resolve_from_config(self):
        self.data['resources']={'fes_yaml':'model.yaml'};write_json(self.project,self.data)
        self.assertEqual(project_config(self.project)['resources']['fes_yaml'],str(self.root/'model.yaml'))

    def test_offline_check_does_not_require_legacy_drive_dependency(self):
        self.data['bay']['transport']='drive';write_json(self.project,self.data)
        report=check.inspect_project(self.project,modules=['bay'])
        self.assertNotIn('pydrive2',report['environments'][0]['required_modules'])

class FullWorkflowTests(Fixture):
    def setUp(self):
        super().setUp();self.calls=[];self.review_bay=False;self.review_catchment=False
        self.candidate_count=1;self.ready=True;self.estuary_status='completed'
        self.fail_bay=False;self.fail_catalogue=False
        self.output=self.root/'flow';self.csv=self.root/'selection.csv'
        write_csv(self.csv,[{'selected':1,'mouth_confirmed':1,'river_id':'1'}])
        patches=[mock.patch.object(workflow,'signature',side_effect=lambda p:{'project':p}),
                 mock.patch.object(workflow,'inspect_project',return_value={'errors':[]}),
                 mock.patch.object(bay,'run',side_effect=self.fake_bay),
                 mock.patch.object(catchment,'run',side_effect=self.fake_catchment),
                 mock.patch.object(workflow.rivers,'catalogue',side_effect=self.fake_catalogue),
                 mock.patch.object(estuary,'run',side_effect=self.fake_estuary)]
        for patch in patches:patch.start();self.addCleanup(patch.stop)

    def fake_bay(self,project,output,execute=False):
        self.calls.append('bay');output=Path(output)
        if self.fail_bay:
            write_json(output/'status.json',{'execution_status':'failed'});return 1
        water=dataset(output/'result/water.shp');boundary=dataset(output/'result/boundary.shp')
        write_json(output/'status.json',{'execution_status':'completed_with_review' if self.review_bay else 'completed',
            'artifacts':{'water_polygon_path':str(water),'boundary_path':str(boundary)}})
        return 2 if self.review_bay else 0

    def fake_catchment(self,args):
        self.calls.append('catchment')
        p=read_json(args.project);cfg=read_json(p['catchment_config'])
        self.assertEqual(cfg['water_polygon'],read_json(self.output/'status.json')['stages']['bay']['water'])
        output=Path(args.output)
        for path in catchment.expected_outputs(output/'data/demo','demo')[11]:dataset(path)
        write_json(output/'status.json',{'status':'completed_with_review' if self.review_catchment else 'completed'})
        return 2 if self.review_catchment else 0

    def fake_catalogue(self,network,water,output,bay_name,*args):
        self.calls.append('catalogue');output=Path(output);output.mkdir()
        if self.fail_catalogue:raise ValueError('模拟候选步骤中断')
        row={**self.candidate,'selected':False,'mouth_confirmed':False,'ready':self.ready}
        result={'source_network':str(network),'water_polygon':str(water),'source_hashes':hashes([network,water]),
                'bay_name':bay_name,'candidates':[row] if self.candidate_count else []}
        write_json(output/'catalogue.json',result);return result

    def fake_estuary(self,project,selection,output,execute=False):
        self.calls.append('estuary');output=Path(output);output.mkdir()
        self.assertEqual(read_json(selection)['rivers'][0]['river_id'],'1')
        write_json(output/'status.json',{'status':self.estuary_status,'rivers':[]})
        return 1 if self.estuary_status=='failed' else 2 if self.estuary_status=='blocked' else 0

    def test_pause_for_selection_then_resume_without_upstream_rerun(self):
        self.assertEqual(workflow.run(self.project,self.output,True),2)
        self.assertEqual(read_json(self.output/'status.json')['status'],'awaiting_selection')
        self.assertEqual(self.calls,['bay','catchment','catalogue'])
        self.assertEqual(workflow.run(self.project,self.output,True,True,self.csv),0)
        self.assertEqual(self.calls,['bay','catchment','catalogue','estuary'])
        self.assertEqual(workflow.run(self.project,self.output,True,True),0)
        self.assertEqual(self.calls.count('estuary'),1)

    def test_bay_review_pauses_before_catchment_and_explicit_continue(self):
        self.review_bay=True
        self.assertEqual(workflow.run(self.project,self.output,True),2)
        self.assertEqual(self.calls,['bay'])
        self.assertEqual(read_json(self.output/'status.json')['status'],'awaiting_review')
        self.assertEqual(workflow.run(self.project,self.output,True,True,self.csv,['bay']),2)
        self.assertEqual(read_json(self.output/'status.json')['status'],'completed_with_review')
        self.assertEqual(self.calls.count('bay'),1)

    def test_catchment_review_pauses_before_catalogue(self):
        self.review_catchment=True
        workflow.run(self.project,self.output,True)
        self.assertEqual(self.calls,['bay','catchment'])
        self.assertEqual(read_json(self.output/'status.json')['stopped_at'],'catchment')

    def test_no_qualifying_candidates_skips_estuary(self):
        self.candidate_count=0
        self.assertEqual(workflow.run(self.project,self.output,True),0)
        self.assertNotIn('estuary',self.calls)
        self.assertEqual(read_json(self.output/'status.json')['stages']['estuary']['status'],'skipped')

    def test_unusable_candidates_block(self):
        self.ready=False
        self.assertEqual(workflow.run(self.project,self.output,True),2)
        self.assertEqual(read_json(self.output/'status.json')['status'],'blocked')

    def test_modified_upstream_artifact_rejected_on_resume(self):
        workflow.run(self.project,self.output,True)
        (self.output/'bay/result/water.dbf').write_text('changed')
        with self.assertRaisesRegex(ValueError,'成果已改变'):workflow.run(self.project,self.output,True,True,self.csv)

    def test_failed_estuary_can_retry_in_new_attempt(self):
        self.estuary_status='failed'
        self.assertEqual(workflow.run(self.project,self.output,True,selection_csv=self.csv),1)
        self.estuary_status='completed'
        self.assertEqual(workflow.run(self.project,self.output,True,True,self.csv),0)
        self.assertTrue((self.output/'estuary_attempt_002').is_dir())
        self.assertEqual(self.calls.count('bay'),1)

    def test_insufficient_estuary_remains_blocked(self):
        self.estuary_status='blocked'
        self.assertEqual(workflow.run(self.project,self.output,True,selection_csv=self.csv),2)
        self.assertEqual(read_json(self.output/'status.json')['status'],'blocked')

    def test_project_change_requires_new_run(self):
        workflow.run(self.project,self.output,True)
        self.data['bay_name']='changed';write_json(self.project,self.data)
        with self.assertRaisesRegex(ValueError,'已变化'):workflow.run(self.project,self.output,True,True)

    def test_plan_does_not_execute_stages(self):
        self.assertEqual(workflow.run(self.project,self.output),0)
        self.assertEqual(self.calls,[])
        self.assertFalse(read_json(self.output/'plan.json')['executed'])

    def test_v1_spatial_stage_runs_after_estuary(self):
        self.data['spatial']={'enabled':True};write_json(self.project,self.data)
        with mock.patch.object(workflow.spatial_stage,'finish',return_value={'status':'completed_with_review'}) as finish:
            self.assertEqual(workflow.run(self.project,self.output,True,selection_csv=self.csv),2)
        self.assertEqual(self.calls[-1],'estuary');finish.assert_called_once()
        self.assertEqual(read_json(self.output/'status.json')['stages']['spatial']['status'],'completed_with_review')

    def test_v1_spatial_not_run_after_failed_estuary(self):
        self.estuary_status='failed'
        with mock.patch.object(workflow.spatial_stage,'finish') as finish:
            self.assertEqual(workflow.run(self.project,self.output,True,selection_csv=self.csv),1)
        finish.assert_not_called()

    def test_failed_bay_can_retry_in_fresh_directory(self):
        self.fail_bay=True
        with self.assertRaises(ValueError):workflow.run(self.project,self.output,True)
        self.fail_bay=False
        self.assertEqual(workflow.run(self.project,self.output,True,True,self.csv),0)
        self.assertTrue((self.output/'bay_attempt_002').is_dir())

    def test_interrupted_catalogue_can_retry_without_rerunning_bay(self):
        self.fail_catalogue=True
        with self.assertRaises(ValueError):workflow.run(self.project,self.output,True)
        self.fail_catalogue=False
        self.assertEqual(workflow.run(self.project,self.output,True,True,self.csv),0)
        self.assertEqual(self.calls.count('bay'),1)
        self.assertTrue((self.output/'catalogue_attempt_002').is_dir())

class EmptyCoastBranchTests(unittest.TestCase):
    def test_explicit_no_coast_branch_marks_skipped_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'result.txt'
            write_json(root/'Step4_check.json',{'datasets':{'coast':{'count':0}}})
            state={'steps':{'4':{'status':'completed'}}}
            plan={'python':sys.executable,'steps':[{'outputs':[str(out)]}]}
            def fake(command,log):out.write_text('fixture final');return 0
            with mock.patch.object(catchment,'launch',side_effect=fake):
                self.assertEqual(catchment.no_coast_branch(root,plan,state),2)
            self.assertEqual(state['steps']['5']['status'],'skipped')
            self.assertEqual(state['steps']['11']['status'],'completed')
            self.assertEqual(state['status'],'completed_with_review')

    def test_normal_branch_not_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_json(root/'Step4_check.json',{'datasets':{'coast':{'count':1}}})
            self.assertIsNone(catchment.no_coast_branch(root,{},{}))

if __name__=='__main__':unittest.main()
