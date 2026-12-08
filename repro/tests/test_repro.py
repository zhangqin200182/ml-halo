import ast
import csv
import json
from pathlib import Path
import tempfile
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'repro/scripts'))
import data
import run
import review_tracker

class ConfigurationTests(unittest.TestCase):
    def config(self):
        c=run.load_config(ROOT/'repro/configs/npu.example.json')
        c.update(root=str(ROOT),scene_dir='/data/room',scene_key='room',
          generator_config=str(ROOT/'repro/configs/generator-npu.yaml'),
          teacher_checkpoint='/data/teacher.pt',generator_checkpoint='/data/generator.pt',video_motion='/data/labsofa_a.npz')
        return c

    def test_all_stages_have_argument_vectors_and_real_entrypoints(self):
        c=self.config()
        for stage in run.STAGES:
            cwd,argv,env=run.command(stage,c)
            self.assertIsInstance(argv,list);self.assertTrue(argv)
            self.assertTrue(Path(cwd).is_absolute())
            for value in argv:
                if value.endswith('.py'):
                    path=Path(value) if Path(value).is_absolute() else Path(cwd)/value
                    self.assertTrue(path.is_file(),str(path))

    def test_low_steps_and_id_collisions_rejected(self):
        c=self.config()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'config.json'
            for key,value in [('motion_steps',15),('motion_count',1001),('nnodes',0),('node_rank',2)]:
                bad=dict(c);bad[key]=value;p.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):run.load_config(p)

    def test_commands_do_not_shell_interpolate_paths(self):
        c=self.config();c['data_root']='/data/a path; $(do-not-run)'
        _,argv,_=run.command('tracker-csv',c)
        self.assertIn('/data/a path; $(do-not-run)/accepted',argv)

    def test_teacher_data_cap_removed_and_frame_zero_video(self):
        c=self.config()
        _,argv,_=run.command('teacher-train',c)
        self.assertIn('env.commands.motion.max_motions_per_subfolder=null',argv)
        _,argv,_=run.command('teacher-video',c)
        self.assertIn('--start_at_frame_zero',argv)
        self.assertEqual(argv[argv.index('--num_envs')+1],'1')

    def test_missing_selected_model_rejected(self):
        c=self.config();c['teacher_checkpoint']=''
        with self.assertRaises(ValueError):run.command('teacher-video',c)

class GroupingTests(unittest.TestCase):
    def test_both_motion_and_room_are_isolated(self):
        rows=[dict(episode_index=str(i),source_motion_id=f'm{i//2}',scene_id=f'r{i//2}') for i in range(12)]
        split=data.grouped_assign(rows,42)
        self.assertEqual(sum(map(len,split.values())),12)
        by_id={r['episode_index']:r for r in rows}
        for a,b in [('train','dev'),('train','test'),('dev','test')]:
            for field in ('source_motion_id','scene_id'):
                self.assertFalse({by_id[i][field] for i in split[a]} & {by_id[i][field] for i in split[b]})
        self.assertEqual(split,data.grouped_assign(rows,42))

    def test_reused_motions_connect_rooms(self):
        rows=[dict(episode_index=str(i),source_motion_id='same',scene_id=f'r{i}') for i in range(6)]
        with self.assertRaisesRegex(ValueError,'independent'):data.grouped_assign(rows,42)

    def test_missing_metadata_not_silently_grouped(self):
        rows=[dict(episode_index=str(i),source_motion_id=str(i),scene_id='') for i in range(4)]
        with self.assertRaises(ValueError):data.grouped_assign(rows,42)

class ArrayDataTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np;self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def motion(self,base,episode,accepted=True):
        p=base/episode;p.mkdir(parents=True);q=self.np.zeros((3,36));q[:,6]=1
        self.np.save(p/'g1_qpos.npy',q);self.np.save(p/'plan.npy',self.np.zeros(3))
        (p/'episode_spec.json').write_text('{}');(p/'meta.json').write_text(json.dumps({'final_gen_accepted':accepted}))
        return p
    def clip(self,name,n=3,fps=50):
        np=self.np;p=self.root/name
        values={'fps':fps,'joint_names':np.array([f'j{i}' for i in range(29)]),'body_names':np.array(['pelvis']),
                'joint_pos':np.zeros((n,29)),'joint_vel':np.zeros((n,29)),
                'root_pos':np.zeros((n,3)),'root_quat':np.tile([1.,0,0,0],(n,1))}
        for key in ('body_pos_w','body_lin_vel_w','body_ang_vel_w'):values[key]=np.zeros((n,1,3))
        values['body_quat_w']=np.tile([1.,0,0,0],(n,1,1));np.savez(p,**values);return p
    def test_accepted_view_excludes_rejected(self):
        source=self.root/'motion';self.motion(source/'shard_000','episode_0');self.motion(source/'shard_000','episode_1',False)
        r=data.audit_motion(source,self.root/'accepted')
        self.assertEqual(r['candidates'],2);self.assertEqual(r['accepted'],1)
        self.assertTrue((self.root/'accepted/shard_000/episode_0').is_dir())
        self.assertFalse((self.root/'accepted/shard_000/episode_1').exists())
    def test_duplicate_global_episode_rejected(self):
        source=self.root/'motion';self.motion(source/'a','episode_0');self.motion(source/'b','episode_0')
        with self.assertRaisesRegex(ValueError,'duplicate'):data.audit_motion(source)
    def test_nonfinite_motion_rejected(self):
        p=self.motion(self.root/'motion','episode_0');q=self.np.load(p/'g1_qpos.npy');q[0,0]=float('nan');self.np.save(p/'g1_qpos.npy',q)
        with self.assertRaises(ValueError):data.audit_motion(self.root/'motion')
    def test_render_npz_not_accepted_as_tracker(self):
        p=self.root/'traj.npz';self.np.savez(p,qpos=self.np.zeros((2,36)))
        with self.assertRaises(ValueError):data.audit_npz(p)
    def test_wrong_fps_rejected(self):
        p=self.clip('labsofa_a.npz',fps=30)
        with self.assertRaisesRegex(ValueError,'50 Hz'):data.audit_npz(p)
    def test_tracker_split_frozen_disjoint_and_no_overwrite(self):
        for i in range(5):self.clip(f'labsofa_{i}.npz',n=3+i)
        out=self.root/'split';counts=data.split_tracker(self.root,out,1,1,42)
        self.assertEqual(counts,{'dev':1,'test':1,'train':3})
        m=json.loads((out/'manifest.json').read_text());ids=[r['file'] for v in m['splits'].values() for r in v]
        self.assertEqual(len(set(ids)),5)
        with self.assertRaises(ValueError):data.split_tracker(self.root,out,1,1,42)

class EvidenceTests(unittest.TestCase):
    def test_incomplete_or_mixed_checkpoint_results_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'model.pt').write_bytes(b'model')
            m={'splits':{'dev':[{'file':'labsofa_1.npz','sha256':'motion'}]}}
            (p/'manifest.json').write_text(json.dumps(m))
            fields=['motion_file','motion_sha256','checkpoint_sha256','start_frame','status','protocol_id','reviewer','video_path','trace_path']
            row=['labsofa_1.npz','motion',data.sha(p/'model.pt'),'0','stable_sit','v1','reviewer','missing.mp4','missing.json']
            def save(rows):
                with (p/'labels.csv').open('w') as f:w=csv.writer(f);w.writerow(fields);w.writerows(rows)
            save([row])
            with self.assertRaises(ValueError):review_tracker.review(p/'manifest.json',p/'labels.csv',p/'model.pt','dev')
            row[4]='unverified';save([row]);r=review_tracker.review(p/'manifest.json',p/'labels.csv',p/'model.pt','dev')
            self.assertIsNone(r['stable_sit_fraction']);self.assertFalse(r['physics_automatically_verified'])
            save([row,row])
            with self.assertRaises(ValueError):review_tracker.review(p/'manifest.json',p/'labels.csv',p/'model.pt','dev')

class SamplerTests(unittest.TestCase):
    def test_scene_sampler_does_not_call_parent_random_sampler(self):
        p=ROOT/'tracker/training/source/halo_tracker/halo_tracker/tasks/manager_based/tracking/g1/mdp/commands.py'
        tree=ast.parse(p.read_text());classes={x.name:x for x in tree.body if isinstance(x,ast.ClassDef)}
        def method(cls,name):return next(x for x in classes[cls].body if isinstance(x,ast.FunctionDef) and x.name==name)
        child=method('MotionCommandObjectTerrain','_resample_command')
        calls=[x for x in ast.walk(child) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute)]
        self.assertFalse(any(x.func.attr=='_resample_command' for x in calls))
        self.assertEqual(sum(x.func.attr=='_reset_reference_state' for x in calls),1)
        reset=method('MotionCommand','_reset_reference_state')
        self.assertFalse(any(isinstance(x,ast.Attribute) and x.attr in ('randint','_adaptive_sampling') for x in ast.walk(reset)))

    def test_real_scene_selection_keeps_motion_and_start(self):
        import numpy as np
        from types import SimpleNamespace
        from typing import Sequence
        class Tensor(np.ndarray):
            def float(self): return self.astype(float)
            def long(self): return self.astype(int)
            def clamp(self, min): return np.maximum(self,min).view(Tensor)
        def tensor(value): return np.asarray(value).view(Tensor)
        fake=SimpleNamespace(Tensor=Tensor,as_tensor=lambda v,device=None:tensor(v),
            where=lambda x,a,b:np.where(x,a,b).view(Tensor),
            full_like=lambda x,v:np.full_like(x,v).view(Tensor),
            zeros_like=lambda x:np.zeros_like(x).view(Tensor),
            rand=lambda n,device=None:tensor(np.full(n,0.5)))
        path=ROOT/'tracker/training/source/halo_tracker/halo_tracker/tasks/manager_based/tracking/g1/mdp/commands.py'
        tree=ast.parse(path.read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='MotionCommandObjectTerrain')
        fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_resample_command')
        space={'torch':fake,'Sequence':Sequence,'_CALIB_SKIP_FRAMES':10}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),space)
        for at_zero,expected in [(False,155),(True,100)]:
            captures=[]
            subject=SimpleNamespace(device='cpu',cfg=SimpleNamespace(start_at_frame_zero=at_zero),
                motion=SimpleNamespace(motion_start_indices=tensor([0,100]),motion_end_indices=tensor([100,200]),
                                       motion_object_type_ids=tensor([0,1])),
                time_steps=tensor([0]),_sample_compatible_motions=lambda ids:tensor([1]),
                _env_active_obj_type=tensor([-1]),_scene_objects={})
            subject._reset_reference_state=lambda ids:captures.append(subject.time_steps.copy())
            space['_resample_command'](subject,[0])
            self.assertEqual(len(captures),1)
            self.assertEqual(int(captures[0][0]),expected)
            self.assertEqual(int(subject._env_active_obj_type[0]),1)

if __name__=='__main__':unittest.main()
