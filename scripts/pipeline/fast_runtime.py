"""Bounded I/O overlap and CUDA batch backoff; no frame sampling or model changes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar

_current = ContextVar("coconut_image_writer", default=None)

class BoundedWriter:
    def __init__(self, executor, capacity=4):
        self.executor=executor
        self.capacity=capacity
        self.pending=deque()

    def submit(self, fn, file, img, quality):
        if len(self.pending)>=self.capacity:
            self.pending.popleft().result()
        # Snapshot protects from drawing/mutation on the producer thread.
        self.pending.append(self.executor.submit(fn,file,img.copy(),quality))

    def flush(self):
        while self.pending:
            self.pending.popleft().result()

@contextmanager
def image_writes(enabled):
    if not enabled:
        yield
        return
    with ThreadPoolExecutor(max_workers=2) as executor:
        writer=BoundedWriter(executor)
        token=_current.set(writer)
        try:
            yield
            writer.flush()
        finally:
            _current.reset(token)

def write_image(fn,file,img,quality):
    writer=_current.get()
    if writer is None:
        fn(file,img,quality)
    else:
        writer.submit(fn,file,img,quality)

def flush_images():
    writer=_current.get()
    if writer is not None:writer.flush()

def batch_predict(fn,items,on_oom=None):
    """Retry ONLY CUDA allocation failures with smaller ordered batches."""
    try:
        return list(fn(items))
    except RuntimeError as exc:
        oom=("cuda out of memory" in str(exc).lower() or
             ("cuda" in str(exc).lower() and type(exc).__name__=="OutOfMemoryError"))
        if not oom or on_oom is None or len(items)<2:raise
    on_oom()
    mid=len(items)//2
    print(f"CUDA batch backoff: {len(items)} -> {mid}+{len(items)-mid}",flush=True)
    return batch_predict(fn,items[:mid],on_oom)+batch_predict(fn,items[mid:],on_oom)

def clear_cuda_cache():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
