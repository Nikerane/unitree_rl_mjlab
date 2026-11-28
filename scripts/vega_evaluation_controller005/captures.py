"""Lossless bounded scheduler envelopes outside the compact decision journal."""
import hashlib
import os
from pathlib import Path
import stat
from journal import Hold, encoded, sync_directory, MAX_CONTROLS, EMERGENCY_CONTROLS

SLOT_CAP=92274688
CAPTURE_CAP=1048576

def usage(root,cap,pending=0):
    total=pending;nodes=0
    for parent in (Path(root),*Path(root).parents):
        if parent.exists() and (parent.is_symlink() or not parent.is_dir()):raise Hold('capture parent is not a directory')
    for base,dirs,files in os.walk(root,followlinks=False):
        for name in dirs+files:
            nodes+=1;info=os.lstat(Path(base)/name)
            if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):raise Hold('capture special node')
            if stat.S_ISREG(info.st_mode):
                if info.st_nlink!=1:raise Hold('capture hardlink')
                total+=info.st_size
            if total>cap or nodes>8192:raise Hold('capture pending byte/node cap')
    if total>cap:raise Hold('capture pending byte cap')
    return total

def publish(root,name,value,*,slot=True):
    root=Path(root);data=encoded(value)+b'\n'
    if len(data)>CAPTURE_CAP:raise Hold('scheduler envelope exceeds1MiB')
    usage(root,SLOT_CAP if slot else MAX_CONTROLS-EMERGENCY_CONTROLS,len(data))
    path=root/name
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:
        pending=memoryview(data)
        while pending:
            count=os.write(fd,pending[:65536])
            if count<=0:raise Hold('short scheduler capture write')
            pending=pending[count:]
        os.fsync(fd)
    finally:os.close(fd)
    sync_directory(root)
    return {'path':str(path),'sha256':hashlib.sha256(data).hexdigest()}
