"""Batch-one FP32 synthetic tensor timing; not full video pipeline FPS."""
import time
import statistics
import torch

@torch.inference_mode()
def benchmark_batches(fn,x,device,warmup=5,repeats=20):
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    for _ in range(warmup):fn(x)
    sync()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    times=[]
    for _ in range(repeats):
        sync();start=time.perf_counter();fn(x);sync();times.append(time.perf_counter()-start)
    mean=statistics.mean(times)
    return {'scope':'synthetic tensor model call; excludes file IO/preprocessing; detector postprocessing differs by architecture','batch':1,'precision':'fp32','device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'mean_ms':mean*1000,'median_ms':statistics.median(times)*1000,'fps':1/mean,'warmup':warmup,'repeats':repeats,'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated(device)/1048576 if device.type=='cuda' else None}
