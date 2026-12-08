#!/usr/bin/env python3
"""Separate motion/room train and dev views; reuse HALO's model and Flow Matching trainer.

Native NPU entry. Hardware verification is required. No claim of exact historical R22/DDP replay.
"""
import argparse
import os
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'generator'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('config','train-data','dev-data','output'): p.add_argument('--'+key,required=True)
    p.add_argument('--device',choices=['npu','cuda'],default='npu');p.add_argument('--epochs',type=int,default=2)
    a=p.parse_args()
    if a.epochs<1: raise SystemExit('epochs must be positive')
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler
    if a.device=='npu':
        import torch_npu  # noqa: F401
        backend=torch.npu;comm='hccl'
    else: backend=torch.cuda;comm='nccl'
    if not backend.is_available(): raise SystemExit(f'{a.device} unavailable; no CPU fallback')
    local=int(os.environ.get('LOCAL_RANK',0));backend.set_device(local)
    device=f'{a.device}:{local}'
    distributed='RANK' in os.environ
    if distributed: dist.init_process_group(backend=comm)
    rank=dist.get_rank() if distributed else 0;world=dist.get_world_size() if distributed else 1
    from configs.config import load_config
    from data.dataset import MotionDataset, collate_fn, _share_normalizer
    from data.transforms import get_vlm_image_transform
    from models.motion_generator import MotionGenerator, model_config_from
    from training.trainer import Trainer
    from scripts.train import create_training_config
    cfg=load_config(a.config)
    if cfg.data.streaming_chunk_size: raise ValueError('this entry requires frozen local data views, streaming_chunk_size=0')
    if cfg.model.vlm_gpu_preprocess: raise ValueError('disable vlm_gpu_preprocess for the NPU baseline')
    if cfg.training.accumulation_steps != 1:
        raise ValueError('baseline uses accumulation_steps=1; validate epoch tails before enabling accumulation')
    cfg.device=device;cfg.training.num_epochs=a.epochs;cfg.training.checkpoint_dir=str(Path(a.output).resolve())
    cfg.training.eval_every=0  # explicit NPU-aware evaluation command, no unadapted subprocess
    random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed)
    backend.manual_seed_all(cfg.seed)
    common=dict(image_size=cfg.data.image_size,trajectory_length=cfg.data.trajectory_length,
                transform=get_vlm_image_transform(cfg.data.image_size),normalize_motion=cfg.data.normalize_motion,
                cache_frames=cfg.data.cache_frames,streaming=False,prev_chunk_frames=cfg.model.prev_chunk_frames,
                cold_start_augment=cfg.data.cold_start_augment)
    # Prepare frame caches once on each host before distributed training (see guide).
    train=MotionDataset(data_dir=a.train_data,fit_normalizer=rank==0,**common)
    if distributed and cfg.data.normalize_motion: _share_normalizer(train)
    dev=MotionDataset(data_dir=a.dev_data,fit_normalizer=False,**common)
    dev.set_normalizer(train.get_normalizer())
    train_ids={x[0] for x in train.samples};dev_ids={x[0] for x in dev.samples}
    if train_ids & dev_ids: raise ValueError('train/dev episode IDs overlap')
    if not len(train) or not len(dev): raise ValueError('train and dev must both contain valid windows')
    sampler=DistributedSampler(train,shuffle=True,seed=cfg.seed) if distributed else None
    train_loader=DataLoader(train,batch_size=cfg.data.batch_size,shuffle=sampler is None,sampler=sampler,
                            num_workers=cfg.data.num_workers,pin_memory=False,collate_fn=collate_fn)
    # No duplicate padding for dev evaluation; reduce exact sums/counts across ranks in Trainer.
    if distributed: dev.samples=dev.samples[rank::world]
    dev_loader=DataLoader(dev,batch_size=cfg.data.batch_size,shuffle=False,num_workers=0,collate_fn=collate_fn)
    model=MotionGenerator(model_config_from(cfg));model.normalizer=train.get_normalizer()
    class ReproTrainer(Trainer):
        @torch.no_grad()
        def _validate(self, epoch):
            # FP32 collective avoids upstream FP64 on NPU. Weight by sample count,
            # allowing ranks to have different numbers of held-out windows.
            self.model.eval();total=0.0;count=0
            for batch in self.val_loader:
                rgb,language,target=self._batch_to_device(batch)
                noise=torch.randn_like(target)
                t=self.flow_scheduler.sample_timestep(target.shape[0],self.device)
                noisy=self.flow_scheduler.add_noise(target,noise,t)
                velocity=self.flow_scheduler.get_velocity_target(target,noise)
                noisy,model_t,mask=self._apply_prev_chunk_inpainting(target,noisy,t)
                predicted=self.model(rgb,language,noisy_trajectory=noisy,timestep=model_t)
                loss=self.flow_loss_fn(predicted['velocity'],velocity,mask=mask)['loss']
                total+=float(loss)*target.shape[0];count+=target.shape[0]
            metrics=torch.tensor([total,count],device=self.device,dtype=torch.float32)
            if self.is_distributed: dist.all_reduce(metrics)
            total,count=metrics.tolist()
            if count==0: raise ValueError('empty development set')
            return {'loss':total/count}
    a.wandb=False;a.wandb_project='halo-reproduction'
    tc=create_training_config(cfg,a)
    output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    if rank==0:
        import json
        (output/'reproduction.json').write_text(json.dumps({'device':device,'world_size':world,
          'train_data':str(Path(a.train_data).resolve()),'dev_data':str(Path(a.dev_data).resolve()),
          'train_windows':len(train),'train_episodes':len(train_ids),'dev_episodes':len(dev_ids),
          'global_batch_nominal':cfg.data.batch_size*world*cfg.training.accumulation_steps,
          'epochs':a.epochs,'resume_supported':False,'hardware_status':'runtime_check_required'},indent=2))
    try:
        ReproTrainer(model,train_loader,dev_loader,tc,device).train()
    finally:
        if distributed: dist.destroy_process_group()

if __name__=='__main__': main()
