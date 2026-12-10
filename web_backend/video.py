"""Offline conversion of result MP4 to a browser-compatible derivative."""
import argparse
import os
import shutil
import subprocess
from pathlib import Path
from .db import Session, Job, run_dir, init
from .model_profile import write_json_atomic

def find_ffmpeg():
    explicit=os.environ.get("COCONUT_FFMPEG")
    if explicit:return explicit if Path(explicit).is_file() else shutil.which(explicit)
    exe=shutil.which("ffmpeg")
    if exe:return exe
    if os.name=="nt" and os.environ.get("LOCALAPPDATA"):
        root=Path(os.environ["LOCALAPPDATA"])/"Microsoft"/"WinGet"
        link=root/"Links"/"ffmpeg.exe"
        if link.is_file():return str(link)
        for p in sorted((root/"Packages").glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"),reverse=True):
            if p.is_file():return str(p)
    return None

def encode(final,fast=False):
    final=Path(final)
    source=final/"result_global_reid.mp4"
    output=final/"browser_result.mp4"
    tmp=final/"browser_result.tmp.mp4"
    status=final/"browser_video_status.json"
    if output.is_file() and output.stat().st_size>0:return True
    exe=find_ffmpeg()
    if not exe or not source.is_file():
        write_json_atomic(status,{"status":"unavailable","reason":"FFmpeg not found" if not exe else "Source video missing"})
        return False
    try:
        with (final/"ffmpeg.log").open("wb") as log:
            result=subprocess.run([exe,"-nostdin","-y","-i",str(source),"-map","0:v:0","-an",
                "-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2","-c:v","libx264","-preset","veryfast" if fast else "fast","-crf","20",
                "-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        if result.returncode or not tmp.is_file() or not tmp.stat().st_size:
            raise RuntimeError("FFmpeg failed; see ffmpeg.log")
        tmp.replace(output)
        write_json_atomic(status,{"status":"ready","codec":"h264","preset":"veryfast" if fast else "fast"})
        return True
    except (OSError,RuntimeError,subprocess.TimeoutExpired) as e:
        tmp.unlink(missing_ok=True)
        write_json_atomic(status,{"status":"failed","reason":str(e)})
        return False

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",required=True)
    a=p.parse_args()
    init()
    with Session() as s:
        j=s.get(Job,a.job)
        if not j or j.status!="completed":p.error("Only a completed web job can be converted")
    ok=encode(run_dir(a.job)/"final_results")
    print("Browser video ready" if ok else "Conversion unavailable; see browser_video_status.json and ffmpeg.log")
    raise SystemExit(0 if ok else 1)
if __name__=="__main__":main()
