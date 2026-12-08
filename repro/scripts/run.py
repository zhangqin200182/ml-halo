#!/usr/bin/env python3
"""Build reviewable HALO commands; execute only with --execute. Standard library only."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
STAGES = ('npu-probe', 'motion', 'motion-check', 'scene', 'render', 'stitch',
          'tracker-csv', 'tracker-npz', 'teacher-smoke', 'teacher-train',
          'teacher-video', 'generator-smoke', 'generator-train', 'generator-eval')

def load_config(path):
    c = json.loads(Path(path).read_text())
    c['root'] = str(ROOT)
    for k in ('data_root', 'npu_python', 'kimodo_python', 'tracker_python', 'render_python'):
        if not isinstance(c.get(k), str) or not Path(c[k]).is_absolute():
            raise ValueError(f'{k} must be an absolute path')
    for k in ('motion_count', 'motion_steps', 'motion_batch', 'envs', 'iterations', 'nproc', 'nnodes'):
        if type(c.get(k)) is not int or c[k] < 1:
            raise ValueError(f'{k} must be a positive integer')
    if not 0 <= c.get('node_rank', -1) < c['nnodes']:
        raise ValueError('node_rank must be in [0, nnodes)')
    if not 1 <= c.get('master_port', 0) <= 65535:
        raise ValueError('invalid master_port')
    if c['motion_count'] > 1000:
        raise ValueError('max 1000 episodes/shard, otherwise episode IDs overlap')
    if c['motion_steps'] < 50:
        raise ValueError('keep all segments at >=50 steps; historical all-15 configuration failed')
    return c

def required(c, key):
    value = c.get(key)
    if not value or '<' in str(value):
        raise ValueError(f'fill {key} in local.json first')
    return str(value)

def distributed(py, c):
    return [py, '-m', 'torch.distributed.run', '--nnodes', str(c['nnodes']),
            '--nproc_per_node', str(c['nproc']), '--node_rank', str(c['node_rank']),
            '--master_addr', required(c, 'master_addr'), '--master_port', str(c['master_port'])]

def command(stage, c):
    r, d = Path(c['root']), Path(c['data_root'])
    npu, kimodo, gpu, render = (c[k] for k in ('npu_python','kimodo_python','tracker_python','render_python'))
    shard = int(c.get('shard', 0))
    if shard < 0: raise ValueError('shard must be nonnegative')
    raw = d / 'motion' / f'shard_{shard:03d}'
    accepted = d / 'accepted' / f'shard_{shard:03d}'
    env = {'PYTHONUNBUFFERED':'1'}
    cwd = r
    if stage == 'npu-probe':
        argv = [npu, str(r/'repro/scripts/doctor.py'), '--role', 'npu', '--compute']
    elif stage == 'motion':
        cwd = r/'datagen'
        argv = [kimodo, str(r/'repro/scripts/npu_entry.py'), 'motion_gen/generate_sit_traj.py',
                '--n', str(c['motion_count']), '--shard-id', str(shard), '--seed', str(c['seed']),
                '--out', str(raw), '--steps', str(c['motion_steps']), '--batch', str(c['motion_batch']),
                '--check-workers', str(c.get('check_workers', 2)), '--device', 'npu:0']
    elif stage == 'motion-check':
        cwd = r/'datagen'
        argv = [kimodo, '-m', 'motion_gen.motion_check.run', '--dataset', str(raw),
                '--task', 'sit_on_chair', '--tier', 'industry']
    elif stage == 'scene':
        cwd = r/'datagen'
        env['HALO_S3_ROOT'] = str(d)
        argv = ['bash', 'launch/run_stage.sh', 'scene_gen', 'single', '--shard',
                str(c.get('scene_shard', 0)), '--num-shards', '300', 'LIGHT_GAIN=2.0']
    elif stage == 'render':
        cwd = r/'datagen'; env['MUJOCO_GL'] = 'egl'
        backend = c.get('render_backend', 'mujoco')
        if backend not in ('mujoco','isaac'): raise ValueError('invalid render_backend')
        argv = [render, 'render/render_episodes.py', '--backend', backend,
                '--npy-dir', str(accepted), '--scene-dir', required(c,'scene_dir'),
                '--scene-key', required(c,'scene_key'), '--shard-idx', str(shard),
                '--render-batch', d.name, '--output-dir', str(d/'rendered')]
    elif stage == 'stitch':
        cwd = r/'datagen'
        argv = [render, '-m', 'render.stitch', '--mode', 'stitch', '--source-prefix', str(d/'rendered/dataset')]
    elif stage == 'tracker-csv':
        cwd = r/'tracker'
        argv = [gpu, 'data/scripts/datagen_to_csv.py', '--specs', str(d/'accepted'),
                '--accepted_only', '--out', str(d/'tracker/csv'), '--hold_s', '1']
    elif stage == 'tracker-npz':
        cwd = r/'tracker'
        argv = [gpu, 'data/scripts/batch_process.py', '--input-dir', str(d/'tracker/csv'),
                '--output-dir', str(d/'tracker/npz'), '--headless', '--input_fps', '30', '--output_fps', '50']
    elif stage in ('teacher-smoke', 'teacher-train'):
        cwd = r/'tracker'
        argv = [gpu] if stage == 'teacher-smoke' else distributed(gpu,c)
        argv += ['training/scripts/rsl_rl/train.py', '--task', 'Halo-MotionTracking-Robot_Terrain-PreRL',
                 '--headless', '--num_envs', str(64 if stage == 'teacher-smoke' else c['envs']),
                 '--max_iterations', str(100 if stage == 'teacher-smoke' else c['iterations']),
                 '--motion_data_folder', str(d/'tracker/splits/train'), '--seed', str(c['seed']),
                 '--run_name', d.name + '_' + stage]
        if stage == 'teacher-train': argv += ['--distributed']
        # Explicitly disable the upstream per-leaf limit of 1000 clips.
        argv += ['env.commands.motion.max_motions_per_subfolder=null']
    elif stage == 'teacher-video':
        cwd = r/'tracker'
        argv = [gpu, 'training/scripts/rsl_rl/play.py', '--task','Halo-MotionTracking-Robot_Terrain-PreRL-Play',
                '--headless','--num_envs','1','--checkpoint',required(c,'teacher_checkpoint'),
                '--motion_data', required(c,'video_motion'), '--start_at_frame_zero', '--video', '--robot_id','1',
                '--video_length',str(c.get('video_steps',600))]
    elif stage in ('generator-smoke','generator-train'):
        cwd = r/'generator'
        argv = [npu] if stage == 'generator-smoke' else distributed(npu,c)
        argv += [str(r/'repro/scripts/train_generator.py'), '--config', required(c,'generator_config'),
                 '--train-data',str(d/'generator/splits/train'), '--dev-data',str(d/'generator/splits/dev'),
                 '--output',str(d/'models'/stage), '--device','npu',
                 '--epochs',str(2 if stage == 'generator-smoke' else c.get('generator_epochs', 50))]
    elif stage == 'generator-eval':
        cwd = r/'generator'; env['MUJOCO_GL']='egl'
        argv = [npu, str(r/'repro/scripts/npu_entry.py'), 'scripts/eval_openloop.py',
                '--checkpoint',required(c,'generator_checkpoint'), '--config',required(c,'generator_config'),
                '--data_dir',str(d/'generator/splits/dev'), '--episode_idx',str(c.get('eval_episode',0)),
                '--max_start_frames',str(c.get('eval_windows',48)), '--device','npu:0',
                '--output_dir',str(d/'eval/generator-dev'/f"episode_{c.get('eval_episode',0)}")]
    else: raise ValueError(stage)
    return str(cwd), argv, env

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=STAGES)
    ap.add_argument('--config',default=str(ROOT/'repro/configs/local.json'))
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args();c=load_config(a.config);cwd,argv,extra=command(a.stage,c)
    print(json.dumps({'cwd':cwd,'argv':argv,'env':extra},ensure_ascii=False,indent=2))
    print(shlex.join(argv),flush=True)
    if not a.execute: return
    if sys.platform != 'linux': raise SystemExit('Execution requires a Linux compute node; the Mac can plan and audit.')
    if a.stage in ('generator-smoke', 'generator-train'):
        model_dir=Path(c['data_root'])/'models'/a.stage
        if model_dir.exists() and any(model_dir.iterdir()):
            raise SystemExit(f'Refusing to overwrite {model_dir}; use a new experiment data_root')
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    out=Path(c['data_root'])/'runs'/f'{stamp}-{a.stage}';out.mkdir(parents=True)
    receipt={'stage':a.stage,'status':'running','cwd':cwd,'argv':argv,'env':extra,
             'config_sha256':hashlib.sha256(Path(a.config).read_bytes()).hexdigest(),
             'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
             'git_status':subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True)}
    receipt_path=out/'receipt.json';receipt_path.write_text(json.dumps(receipt,indent=2))
    print(f'Logs: {out}',flush=True)
    try:
        with (out/'console.log').open('w') as log:
            result=subprocess.run(argv,cwd=cwd,env={**os.environ,**extra},stdout=log,stderr=subprocess.STDOUT)
        receipt.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode)
    except BaseException as exc:
        receipt.update(status='interrupted',error=type(exc).__name__)
        raise
    finally:
        receipt_path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
    raise SystemExit(result.returncode)

if __name__=='__main__':
    main()
