#!/usr/bin/env python3
"""Experimental compatibility launcher, not the colleague's unavailable NPU patch."""
import os
from pathlib import Path
import runpy
import sys

def main():
    if len(sys.argv)<2: raise SystemExit('usage: npu_entry.py SCRIPT [arguments...]')
    script=Path(sys.argv[1]).resolve()
    if not script.is_file(): raise SystemExit(f'missing script: {script}')
    import torch
    import torch_npu  # noqa: F401
    if not torch.npu.is_available(): raise SystemExit('No NPU available; refusing CPU fallback')
    # Official opt-in compatibility tool. It cannot port CUDA C++/Triton extensions.
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
    torch.npu.set_device(int(os.environ.get('LOCAL_RANK','0')))
    print('EXPERIMENTAL NPU compatibility entry; validate numerics and operators before scaling.',flush=True)
    sys.argv=[str(script),*sys.argv[2:]]
    sys.path.insert(0,str(script.parent))
    runpy.run_path(str(script),run_name='__main__')

if __name__=='__main__': main()
