"""Reviewed016 ownership and race-safe scanner, copied without changes."""
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time
from . import admission as a


def process_identity(pid):
    """Linux kernel startticks distinguish PID reuse; no portable fallback."""
    raw=Path(f'/proc/{pid}/stat').read_text()
    # comm may contain spaces/parentheses; fields after final ')' start at3.
    ticks=raw.rsplit(')',1)[1].split()[19]
    a.need(ticks.isdigit(),'invalid process startticks')
    return dict(pid=pid,startticks=ticks)


class _LinuxProcesses:
    """Dedicated Linux subreaper backend; capability work is lazy and fail closed."""
    def __init__(self): self.parent_pid=os.getpid();self.parent_start=None
    def _row(self,pid):
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        a.need(len(fields)>=20,'ownership uncertainty: malformed /proc identity')
        return dict(pid=pid,state=fields[0],ppid=int(fields[1]),pgid=int(fields[2]),sid=int(fields[3]),startticks=int(fields[19]))
    def _children(self,pid):
        """Read all task children; missing API is distinct from an exit race."""
        task=Path('/proc')/str(pid)/'task'
        threads=[]
        try:
            for thread in task.iterdir():
                a.need(len(threads)<65536,'ownership uncertainty: thread snapshot cap exceeded')
                threads.append(thread)
        except FileNotFoundError:
            try:self._row(pid)
            except FileNotFoundError:
                a.need(pid!=self.parent_pid,'ownership uncertainty: supervisor disappeared')
                return ()
            raise ValueError('ownership uncertainty: required children API missing')
        a.need(len(threads)<=65536,'ownership uncertainty: thread snapshot cap exceeded')
        children=set()
        for thread in threads:
            if not thread.name.isdigit():continue
            try:
                with (thread/'children').open('r',encoding='ascii') as stream:body=stream.read(2*1024**2+1)
            except FileNotFoundError:
                try:thread.stat()
                except FileNotFoundError:continue  # task exited during scan
                raise ValueError('ownership uncertainty: required children API missing')
            a.need(len(body)<=2*1024**2,'ownership uncertainty: children API byte cap exceeded')
            for token in body.split():
                a.need(token.isdigit() and int(token)>0,'ownership uncertainty: malformed child PID')
                children.add(int(token))
                a.need(len(children)<=65536,'ownership uncertainty: child snapshot cap exceeded')
        return children
    def snapshot(self):
        # Rooted at this dedicated subreaper, never enumerate foreign /proc/PID
        # entries. A child forked by any thread is included via task/*/children.
        rows={};seen=set();pending=[self.parent_pid];queued={self.parent_pid}
        while pending:
            pid=pending.pop();queued.remove(pid)
            if pid in seen:continue
            a.need(len(seen)<65536,'ownership uncertainty: process snapshot cap exceeded')
            seen.add(pid)
            try:row=self._row(pid)
            except FileNotFoundError:
                a.need(pid!=self.parent_pid,'ownership uncertainty: supervisor disappeared')
                continue
            children=self._children(pid)
            try:after=self._row(pid)
            except FileNotFoundError:
                a.need(pid!=self.parent_pid,'ownership uncertainty: supervisor disappeared')
                continue
            a.need(after['startticks']==row['startticks'],'ownership uncertainty: process identity changed during traversal')
            rows[pid]=after
            for child in children:
                if child in seen or child in queued:continue
                a.need(len(seen)+len(queued)<65536,'ownership uncertainty: traversal queue cap exceeded')
                pending.append(child);queued.add(child)
        parent=rows.get(self.parent_pid)
        a.need(parent is not None and (self.parent_start is None or parent['startticks']==self.parent_start),'ownership uncertainty: supervisor identity changed')
        return rows
    def require_empty(self):
        rows=self.snapshot()
        a.need(not any(r['ppid']==self.parent_pid for r in rows.values()),'ownership uncertainty: pre-existing direct children')
    def prepare(self):
        import ctypes
        import platform
        a.need(sys.platform=='linux' and platform.machine()=='x86_64','qualified Linux x86_64 ownership backend required')
        a.need(all(hasattr(os,k) for k in ('waitid','P_ALL','WEXITED','WNOHANG','WNOWAIT')),'nonreaping child proof unavailable')
        self.require_empty();self.parent_start=self._row(self.parent_pid)['startticks']
        libc=ctypes.CDLL(None,use_errno=True);self._ctypes=ctypes;self._libc=libc
        # libc exports when available, otherwise exact x86_64 kernel ABI only.
        if hasattr(libc,'pidfd_open') and hasattr(libc,'pidfd_send_signal'):
            op=libc.pidfd_open;op.argtypes=(ctypes.c_int,ctypes.c_uint);op.restype=ctypes.c_int
            send=libc.pidfd_send_signal;send.argtypes=(ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_uint);send.restype=ctypes.c_int
            self._open=lambda pid:op(pid,0)
            self._send=lambda fd,sig:send(fd,sig,None,0)
        else:
            syscall=libc.syscall;syscall.restype=ctypes.c_long
            self._open=lambda pid:syscall(ctypes.c_long(434),ctypes.c_int(pid),ctypes.c_uint(0))
            self._send=lambda fd,sig:syscall(ctypes.c_long(424),ctypes.c_int(fd),ctypes.c_int(sig),ctypes.c_void_p(),ctypes.c_uint(0))
        # No child is constructed unless subreaper, pidfd and waitid capability
        # are proved in this already-counted software/setup preflight.
        a.need(libc.prctl(36,1,0,0,0)==0,'PR_SET_CHILD_SUBREAPER unsupported')
        enabled=ctypes.c_int()
        a.need(libc.prctl(37,ctypes.byref(enabled),0,0,0)==0 and enabled.value==1,'subreaper activation not verified')
        fd=self._open(self.parent_pid)
        a.need(fd>=0,'pidfd_open unsupported')
        try:a.need(self._send(fd,0)==0,'pidfd_send_signal unsupported')
        finally:os.close(fd)
        a.need(self.no_children(),'unexpected direct child before issue');self.require_empty()
    def open_identity(self,identity):
        import errno
        fd=self._open(identity[0])
        if fd<0:
            if self._ctypes.get_errno()==errno.ESRCH:return None
            raise ValueError('ownership uncertainty: pidfd_open failed')
        try:
            row=self._row(identity[0])
            if row['startticks']!=identity[1]:os.close(fd);return None
        except FileNotFoundError:os.close(fd);return None
        except BaseException:os.close(fd);raise
        return fd
    def signal(self,fd,sig):
        import errno
        if self._send(fd,sig)!=0:
            a.need(self._ctypes.get_errno()==errno.ESRCH,'ownership uncertainty: pidfd signal failed')
    def reap(self,identities,leader_pid):
        for pid,ticks in identities:
            if pid==leader_pid:continue  # Popen alone owns leader wait/status.
            try:row=self._row(pid)
            except FileNotFoundError:continue
            if row['startticks']!=ticks or row['ppid']!=self.parent_pid or row['state']!='Z':continue
            try:reaped,_=os.waitpid(pid,os.WNOHANG)
            except ChildProcessError:continue
            a.need(reaped in (0,pid),'ownership uncertainty: wrong adopted child reaped')
    def no_children(self):
        try:os.waitid(os.P_ALL,0,os.WEXITED|os.WNOHANG|os.WNOWAIT)
        except ChildProcessError:return True
        return False  # includes a live child or an unreaped exit; never reap here
    def close(self,fd):os.close(fd)


class OwnedTree:
    """Track descendants and adopted orphans by PID/startticks, never PGID/SID.

    Requires a dedicated subreaper parent with no unrelated direct children.
    Snapshot/open/signal/reap are injected for pure independent kernel fixtures.
    """
    def __init__(self,api,leader_pid):
        self.api=api;self.leader_pid=leader_pid;self.identities={};self.rows={}
    def refresh(self):
        try:
            rows=self.api.snapshot();a.need(type(rows) is dict and len(rows)<=65536,'process snapshot cap/type differs')
            for pid,row in rows.items():
                a.need(type(pid) is int and pid>0 and type(row) is dict and set(row)=={'pid','ppid','pgid','sid','state','startticks'},'process identity fields differ')
                a.need(row['pid']==pid and all(type(row[k]) is int and row[k]>=0 for k in ('pid','ppid','pgid','sid','startticks')) and type(row['state']) is str and len(row['state'])==1,'process identity values differ')
            owned={pid for pid,r in rows.items() if r['ppid']==self.api.parent_pid or (pid,r['startticks']) in self.identities}
            while True:
                expanded=owned|{pid for pid,r in rows.items() if r['ppid'] in owned}
                if expanded==owned:break
                owned=expanded
                a.need(len(owned)<=4096,'owned descendant cap exceeded')
            for pid in owned:
                identity=(pid,rows[pid]['startticks'])
                if identity not in self.identities:
                    a.need(len(self.identities)<4096,'owned identity cap exceeded')
                    self.identities[identity]=self.api.open_identity(identity)
            self.rows={pid:rows[pid] for pid in owned}
            return self.rows
        except BaseException as exc:
            raise ValueError('ownership uncertainty: snapshot/identity tracking failed') from exc
    def signal_all(self,sig):
        error=None
        try:self.refresh()
        except BaseException as exc:error=exc
        # On an uncertain scan still stop every identity already pinned; never
        # turn a partial scan into clearance or signal an unpinned numeric PID.
        for identity,fd in self.identities.items():
            if fd is None:continue
            try:self.api.signal(fd,sig)
            except BaseException as exc:error=error or exc
        if error is not None:raise ValueError('ownership uncertainty: owned signal/refresh failed') from error
    def pending(self):
        self.refresh();self.api.reap(tuple(self.identities),self.leader_pid);self.refresh()
        live=any(row['state'] not in ('Z','X') and (row['pid'],row['startticks']) in self.identities for row in self.rows.values())
        return live or not self.api.no_children()
    def close(self):
        for fd in self.identities.values():
            if fd is not None:self.api.close(fd)
        self.identities.clear()


class _Child:
    def __init__(self,p,api):self.p=p;self.owned=OwnedTree(api,p.pid)
    def poll(self):self.owned.refresh();return self.p.poll()
    def terminate_group(self):self.owned.signal_all(signal.SIGTERM)
    def kill_group(self):self.owned.signal_all(signal.SIGKILL)
    def group_alive(self):return self.owned.pending()
    def wait(self,timeout=None):return self.p.wait(timeout=timeout)
    def close_ownership(self):self.owned.close()


class _Runner:
    def __init__(self):self.api=_LinuxProcesses();self.api.prepare()
    def start(self,command,env,stdout,stderr):
        self.api.require_empty()
        # Return the owned handle without any fallible postspawn kernel reads.
        # First refresh happens only once parent has saved it under signal mask.
        return _Child(subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,
            stdout=stdout,stderr=stderr,start_new_session=True,close_fds=True),self.api)


def _cleanup(child,*,clock=time.monotonic,sleep=time.sleep):
    """Abort owned descendants; uncertainty never skips best-effort stop/reap."""
    errors=[]
    def attempt(fn):
        try:return fn()
        except BaseException as exc:errors.append(exc)
    attempt(child.terminate_group)
    try:child.wait(timeout=1)
    except subprocess.TimeoutExpired:
        attempt(child.kill_group);attempt(lambda:child.wait(timeout=5))
    except BaseException as exc:
        errors.append(exc);attempt(child.kill_group)
    else:
        # A completed leader does not establish disappearance of descendants.
        attempt(child.kill_group)
    deadline=clock()+1
    while True:
        try:alive=child.group_alive()
        except BaseException as exc:
            raise ValueError('cleanup uncertainty: owned descendant observation failed') from exc
        a.need(type(alive) is bool,'cleanup uncertainty: invalid owned descendant observation')
        if not alive:break
        a.need(clock()<deadline,'cleanup uncertainty: owned descendants remain')
        attempt(child.kill_group)  # rescan newly forked/adopted identities
        sleep(.01)
    close=getattr(child,'close_ownership',None)
    if close is not None:attempt(close)
    if errors:raise ValueError('cleanup uncertainty: signal/reap operation failed') from errors[0]


def tree_bytes(path):
    """Snapshot regular bytes; only vanished entries are an ignorable race.

    Directory descriptors prevent symlink traversal after discovery. Each entry
    has one non-following stat snapshot for its type and size. A directory open
    is checked against that identity before scanning; replacement fails closed.
    """
    def kind(mode):
        for check,label in ((stat.S_ISREG,'regular'),(stat.S_ISDIR,'directory'),
                            (stat.S_ISLNK,'symlink'),(stat.S_ISFIFO,'fifo'),
                            (stat.S_ISSOCK,'socket'),(stat.S_ISCHR,'character-device'),
                            (stat.S_ISBLK,'block-device')):
            if check(mode): return label
        return 'unknown'

    def snapshot(name,display,dir_fd=None):
        try: return os.stat(name,dir_fd=dir_fd,follow_symlinks=False)
        except FileNotFoundError: return None
        except OSError as exc:
            raise ValueError(f'{display}: type=unreadable; lstat failed: {exc}') from exc

    def directory(name,display,before,dir_fd=None):
        a.need(stat.S_ISDIR(before.st_mode),f'{display}: type={kind(before.st_mode)}; directory required')
        try: fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=dir_fd)
        except FileNotFoundError: return 0
        except OSError as exc:
            raise ValueError(f'{display}: type=directory-open-failure (non-directory/symlink/unreadable); {exc}') from exc
        try:
            opened=os.fstat(fd)
            a.need((before.st_dev,before.st_ino)==(opened.st_dev,opened.st_ino),
                   f'{display}: type={kind(opened.st_mode)}; directory identity changed')
            try:
                with os.scandir(fd) as entries:
                    discovered=[(entry.name,entry.is_dir(follow_symlinks=False)) for entry in entries]
            except FileNotFoundError: return 0
            except OSError as exc:
                raise ValueError(f'{display}: type=directory; listing failed: {exc}') from exc
            total=0
            for child,was_directory in discovered:
                child_path=display/child
                item=snapshot(child,child_path,fd)
                if item is None: continue
                item_kind=kind(item.st_mode)
                a.need(item_kind in ('regular','directory'),f'{child_path}: type={item_kind}; forbidden case/control entry')
                a.need(was_directory==stat.S_ISDIR(item.st_mode),f'{child_path}: type={item_kind}; discovered file type changed')
                if item_kind=='regular': total+=item.st_size
                else: total+=directory(child,child_path,item,fd)
            return total
        finally: os.close(fd)

    path=Path(path)
    root=snapshot(path,path)
    return 0 if root is None else directory(path,path,root)
