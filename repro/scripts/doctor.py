#!/usr/bin/env python3
"""Record versions and optionally test a real accelerator; never print credentials."""
import argparse
import importlib.metadata as md
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--role',choices=['mac','npu','tracker','render'],required=True)
    ap.add_argument('--compute',action='store_true');ap.add_argument('--output');a=ap.parse_args()
    report={'role':a.role,'platform':platform.platform(),'machine':platform.machine(),'python':sys.version,
            'packages':{},'commands':{},'compute':'not_run'}
    for package in ('torch','torch-npu','torchvision','transformers','kimodo','numpy','mujoco',
                    'isaacsim','isaaclab','rsl-rl-lib','pyarrow','av'):
        try: report['packages'][package]=md.version(package)
        except md.PackageNotFoundError: report['packages'][package]=None
    for cmd in ('npu-smi','nvidia-smi','ffmpeg','cmake','conda'):
        report['commands'][cmd]=shutil.which(cmd)
    errors=[]
    if a.role in ('npu','tracker','render') and platform.system()!='Linux': errors.append('Linux required for this role')
    if a.role=='tracker':
        for name,ver in [('isaacsim','5.1.0'),('isaaclab','2.3.2')]:
            if report['packages'][name]!=ver: errors.append(f'{name} must match recorded baseline {ver}')
    if a.compute:
        try:
            import torch
            if a.role=='npu':
                import torch_npu  # noqa: F401
                device='npu:0';backend=torch.npu
            elif a.role in ('tracker','render'):
                device='cuda:0';backend=torch.cuda
            else: raise ValueError('--compute is only for accelerator roles')
            if not backend.is_available(): raise RuntimeError(f'{device} not available')
            torch.manual_seed(42)
            x=torch.randn(32,32,requires_grad=True);ref=(x@x.T).square().mean();ref.backward()
            y=x.detach().to(device).requires_grad_(True);loss=(y@y.T).square().mean();loss.backward();backend.synchronize()
            grad_err=(y.grad.cpu()-x.grad).norm()/x.grad.norm().clamp_min(1e-8)
            if not torch.isfinite(loss) or float(grad_err)>1e-3: raise RuntimeError(f'gradient parity failed: {grad_err}')
            report['compute']={'device':str(y.device),'relative_gradient_error':float(grad_err),'loss':float(loss)}
        except Exception as exc: errors.append(f'{type(exc).__name__}: {exc}')
    report['errors']=errors;report['status']='fail' if errors else 'inventory_only' if not a.compute else 'probe_pass'
    text=json.dumps(report,ensure_ascii=False,indent=2);print(text)
    if a.output:
        p=Path(a.output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
    raise SystemExit(bool(errors))

if __name__=='__main__': main()
