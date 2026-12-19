"""Desktop-wide GPU and system-memory telemetry without optional dependencies."""
import ctypes
import os
import subprocess


def gpu_memory_mib(index=0):
    try:
        result=subprocess.run(
            ['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],
            capture_output=True,text=True,check=True,timeout=3,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        used,total=result.stdout.splitlines()[index].split(',')
        return float(used),float(total)
    except (OSError,ValueError,IndexError,subprocess.SubprocessError):
        return None


def ram_mib():
    if os.name!='nt':
        return None
    class MemoryStatus(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                  ('total_phys',ctypes.c_ulonglong),('avail_phys',ctypes.c_ulonglong),
                  ('total_page',ctypes.c_ulonglong),('avail_page',ctypes.c_ulonglong),
                  ('total_virtual',ctypes.c_ulonglong),('avail_virtual',ctypes.c_ulonglong),
                  ('avail_extended',ctypes.c_ulonglong)]
    status=MemoryStatus()
    status.length=ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.total_phys/1024**2,status.avail_phys/1024**2
