#!/usr/bin/env python3
"""Audit, freeze and split HALO data. No accelerator imports; NumPy only for arrays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_new(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f: json.dump(data,f,ensure_ascii=False,indent=2)

def link(src,dst,copy=False):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() or dst.is_symlink(): raise ValueError(f'output already exists: {dst}')
    if copy:
        if src.is_dir(): shutil.copytree(src,dst)
        else: shutil.copy2(src,dst)
    else: dst.symlink_to(src.resolve(),target_is_directory=src.is_dir())

def audit_motion(root,accepted=None,copy=False):
    import numpy as np
    root=Path(root).resolve();rows=[];seen=set()
    for meta_path in sorted(root.rglob('meta.json')):
        ep=meta_path.parent
        if not ep.name.startswith('episode_'): continue
        if ep.name in seen: raise ValueError(f'duplicate global episode ID: {ep.name}')
        seen.add(ep.name)
        for name in ('episode_spec.json','g1_qpos.npy','plan.npy'):
            if not (ep/name).is_file(): raise ValueError(f'missing {ep/name}')
        q=np.load(ep/'g1_qpos.npy',allow_pickle=False)
        if q.ndim!=2 or q.shape[1]!=36 or len(q)<2 or not np.isfinite(q).all():
            raise ValueError(f'invalid [T,36] motion: {ep}')
        norms=np.linalg.norm(q[:,3:7],axis=1)
        if np.max(np.abs(norms-1))>1e-3: raise ValueError(f'non-unit xyzw quaternion: {ep}')
        meta=json.loads(meta_path.read_text());ok=meta.get('final_gen_accepted') is True
        rows.append({'episode':ep.name,'path':str(ep.relative_to(root)),'accepted':ok,'frames':len(q),
                     'sha256':{name:sha(ep/name) for name in ('meta.json','episode_spec.json','g1_qpos.npy','plan.npy')}})
    if not rows: raise ValueError('no complete episodes')
    if accepted:
        dst=Path(accepted)
        if dst.exists(): raise ValueError('accepted destination must be new')
        dst.mkdir(parents=True)
        for row in rows:
            if row['accepted']: link(root/row['path'],dst/row['path'],copy)
    return {'kind':'motion','root':str(root),'candidates':len(rows),'accepted':sum(r['accepted'] for r in rows),'rows':rows}

def audit_npz(path):
    import numpy as np
    keys=['joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w','root_pos','root_quat']
    with np.load(path,allow_pickle=False) as n:
        for k in ['fps','body_names','joint_names',*keys]:
            if k not in n: raise ValueError(f'{path}: missing {k}; render traj.npz is NOT a Tracker clip')
        if float(np.asarray(n['fps']).reshape(-1)[0])!=50: raise ValueError(f'{path}: expected 50 Hz')
        length=len(n['joint_pos'])
        if n['joint_pos'].shape!=(length,29) or length<2: raise ValueError(f'{path}: joint shape')
        for k in keys:
            if len(n[k])!=length or not np.isfinite(n[k]).all(): raise ValueError(f'{path}: invalid {k}')
        if len(n['joint_names'])!=29: raise ValueError(f'{path}: joint names')
        if n['body_pos_w'].shape!=(length,len(n['body_names']),3): raise ValueError(f'{path}: body shape')
    return {'file':Path(path).name,'sha256':sha(path),'frames':length,'fps':50}

def split_tracker(root,out,dev,test,seed,copy=False):
    root=Path(root).resolve();out=Path(out)
    if out.exists(): raise ValueError('split destination must be new')
    files=sorted(root.rglob('*.npz'))
    if dev<1 or test<1 or len(files)<=dev+test: raise ValueError('need nonempty train/dev/test')
    names=set();hashes=set();rows=[]
    for f in files:
        if not f.name.startswith('labsofa_'): raise ValueError(f'not a sofa motion: {f.name}')
        row=audit_npz(f)
        if f.name in names or row['sha256'] in hashes: raise ValueError(f'duplicate motion/name: {f}')
        names.add(f.name);hashes.add(row['sha256']);rows.append((f,row))
    random.Random(seed).shuffle(rows)
    groups={'dev':rows[:dev],'test':rows[dev:dev+test],'train':rows[dev+test:]}
    manifest={'kind':'tracker','seed':seed,'source':str(root),'splits':{}}
    for name,group in groups.items():
        manifest['splits'][name]=[]
        for src,row in sorted(group,key=lambda x:x[0].name):
            link(src,out/name/src.name,copy);manifest['splits'][name].append(row)
    write_new(out/'manifest.json',manifest)
    return {k:len(v) for k,v in manifest['splits'].items()}

def grouped_assign(rows,seed):
    """Connected components of shared source motion OR room prevent both leakage types."""
    parent={str(r['episode_index']):str(r['episode_index']) for r in rows}
    def find(x):
        while x!=parent[x]: parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b): parent[find(a)]=find(b)
    seen={}
    for r in rows:
        ep=str(r['episode_index'])
        for field in ('source_motion_id','scene_id'):
            value=r.get(field)
            if not value: raise ValueError(f'{ep}: missing {field}')
            key=(field,value)
            if key in seen: union(ep,seen[key])
            seen[key]=ep
    groups={}
    for r in rows: groups.setdefault(find(str(r['episode_index'])),[]).append(str(r['episode_index']))
    ordered=sorted(groups.values(),key=lambda g:sorted(g))
    if len(ordered)<3: raise ValueError('need >=3 independent motion-room groups; collect independent held-out motions AND rooms')
    random.Random(seed).shuffle(ordered)
    n=max(1,round(len(ordered)*0.2))
    return {'dev':sum(ordered[:n],[]),'test':sum(ordered[n:2*n],[]),'train':sum(ordered[2*n:],[])}

def split_generator(root,mapping,out,seed,copy=False):
    root=Path(root).resolve();out=Path(out)
    if out.exists(): raise ValueError('split destination must be new')
    with Path(mapping).open() as f: rows=list(csv.DictReader(f))
    ids=[str(int(r['episode_index'])) for r in rows]
    if len(set(ids))!=len(ids): raise ValueError('duplicate episode_index in mapping')
    for row,ep in zip(rows,ids): row['episode_index']=ep
    metadata=[json.loads(x) for x in (root/'meta/episodes.jsonl').read_text().splitlines() if x.strip()]
    by_id={str(x['episode_index']):x for x in metadata}
    if len(by_id)!=len(metadata) or set(ids)!=set(by_id): raise ValueError('mapping must match every metadata episode exactly')
    assignment=grouped_assign(rows,seed);manifest={'kind':'generator','seed':seed,'mapping_sha256':sha(mapping),'splits':{}}
    # Check every file before making any view.
    for ep in ids:
        for rel in (f'data/episode_{int(ep):06d}.parquet',f'episode_specs/episode_{int(ep):06d}.json',
                    f'videos/observation.images.fpv_cam/episode_{int(ep):06d}.mp4',
                    f'videos/observation.images.tpv_cam/episode_{int(ep):06d}.mp4'):
            if not (root/rel).is_file() or (root/rel).stat().st_size==0: raise ValueError(f'missing/empty {rel}')
    for split,eps in assignment.items():
        dest=out/split;dest.mkdir(parents=True);(dest/'meta').mkdir()
        selected=[by_id[e] for e in sorted(eps,key=int)]
        info=json.loads((root/'meta/info.json').read_text())
        info.update(total_episodes=len(selected),total_frames=sum(x['length'] for x in selected))
        write_new(dest/'meta/info.json',info)
        (dest/'meta/episodes.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in selected))
        link(root/'meta/tasks.jsonl',dest/'meta/tasks.jsonl',copy)
        manifest['splits'][split]=[]
        for ep in sorted(eps,key=int):
            files=[Path(f'data/episode_{int(ep):06d}.parquet'),Path(f'episode_specs/episode_{int(ep):06d}.json')]
            files += [v.relative_to(root) for v in sorted((root/'videos').glob(f'*/episode_{int(ep):06d}.mp4'))]
            hashes={}
            for rel in files: link(root/rel,dest/rel,copy);hashes[str(rel)]=sha(root/rel)
            manifest['splits'][split].append({'episode_index':int(ep),'sha256':hashes})
    write_new(out/'manifest.json',manifest)
    return {k:len(v) for k,v in assignment.items()}

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('motion');p.add_argument('--root',required=True);p.add_argument('--accepted');p.add_argument('--manifest',required=True);p.add_argument('--copy',action='store_true')
    p=sub.add_parser('tracker');p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--dev',type=int,default=40);p.add_argument('--test',type=int,default=100);p.add_argument('--seed',type=int,default=42);p.add_argument('--copy',action='store_true')
    p=sub.add_parser('generator');p.add_argument('--root',required=True);p.add_argument('--mapping',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--copy',action='store_true')
    a=ap.parse_args()
    if a.cmd=='motion':
        result=audit_motion(a.root,a.accepted,a.copy);write_new(a.manifest,result)
        print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    elif a.cmd=='tracker': print(split_tracker(a.root,a.out,a.dev,a.test,a.seed,a.copy))
    else: print(split_generator(a.root,a.mapping,a.out,a.seed,a.copy))

if __name__=='__main__': main()
