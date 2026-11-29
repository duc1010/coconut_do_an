import json
import shutil
import subprocess
import time
import threading
import psutil
from .db import DATA

def sample(pid):
    rss=0
    try:
        proc=psutil.Process(pid)
        for p in [proc,*proc.children(recursive=True)]:
            try:rss+=p.memory_info().rss
            except psutil.Error:pass
    except psutil.Error:pass
    result={"sample_time":time.time(),"worker_rss_bytes":rss,"gpus":[]}
    exe=shutil.which("nvidia-smi")
    if exe:
        try:
            p=subprocess.run([exe,"--query-gpu=index,utilization.gpu,memory.used,memory.total","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=3,check=True)
            for line in p.stdout.splitlines():
                index,util,used,total=[x.strip() for x in line.split(",")]
                result["gpus"].append(dict(index=index,utilization_percent=float(util),memory_used_bytes=int(used)*1048576,memory_total_bytes=int(total)*1048576))
        except (OSError,ValueError,subprocess.SubprocessError):pass
    return result

class Monitor:
    def __init__(self,pid):
        self.pid=pid;self.stop=threading.Event();self.lock=threading.Lock();self.active=None;self.peak={}
        self.thread=threading.Thread(target=self.loop,daemon=True)
    def start_job(self,jid):
        with self.lock:self.active=jid;self.peak={}
    def finish_job(self,jid):
        with self.lock:
            result=dict(self.peak);self.active=None
        result["note"]="Samples every 2 seconds; RSS process-tree sum, VRAM device-wide (may include other processes)."
        p=DATA/"uploads"/jid/"resource_summary.json"
        p.write_text(json.dumps(result,indent=2),encoding="utf-8")
    def loop(self):
        while not self.stop.is_set():
            try:
                x=sample(self.pid)
                with self.lock:
                    x["job_id"]=self.active
                    if self.active:
                        self.peak["samples"]=self.peak.get("samples",0)+1
                        self.peak["peak_sampled_rss_bytes"]=max(self.peak.get("peak_sampled_rss_bytes",0),x["worker_rss_bytes"])
                        if x["gpus"]:
                            self.peak["peak_sampled_gpu_device_memory_bytes"]=max(self.peak.get("peak_sampled_gpu_device_memory_bytes",0),max(g["memory_used_bytes"] for g in x["gpus"]))
                tmp=DATA/"worker_metrics.tmp"
                tmp.write_text(json.dumps(x),encoding="utf-8")
                tmp.replace(DATA/"worker_metrics.json")
            except OSError:pass
            self.stop.wait(2)
