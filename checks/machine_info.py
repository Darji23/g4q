"""Runs on the Colab machine: prints its CPU, memory, disk and GPU."""
import os
import platform
import shutil
import subprocess

print("System :", platform.platform())
print("Python :", platform.python_version())
cpu = platform.processor()
if os.path.exists("/proc/cpuinfo"):
    with open("/proc/cpuinfo") as f:
        cpu = next((line.split(":")[1].strip() for line in f if line.startswith("model name")), cpu)
print("CPU    : %s, %s cores" % (cpu, os.cpu_count()))
if os.path.exists("/proc/meminfo"):
    with open("/proc/meminfo") as f:
        print("Memory : %.1f GB" % (int(f.readline().split()[1]) / 1024 ** 2))
disk = shutil.disk_usage("/")
print("Disk   : %.0f GB free of %.0f GB" % (disk.free / 1e9, disk.total / 1e9))
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    try:
        import torch
        print("PyTorch %s sees the GPU: %s" % (torch.__version__, torch.cuda.is_available()))
    except ImportError:
        print("PyTorch is not installed")
else:
    print("GPU    : none")
