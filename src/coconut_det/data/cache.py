"""Non-destructive, metadata-fingerprinted square detection cache under runs/."""
import hashlib
import json
from pathlib import Path
from PIL import Image
from src.coconut_core.image_geometry import letterbox_image, transform_yolo_labels
from src.coconut_core.experiment_audit import IMAGE_EXTS, detection_dirs
from src.coconut_core.baseline_config import SPLITS


def _records(source):
    for split in SPLITS:
        images,labels=detection_dirs(source,split)
        for p in sorted(images.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                yield split,p,labels/(p.stem+'.txt')


def prepare_cache(source,output,size):
    source,output=Path(source).resolve(),Path(output).resolve()
    if source==output or source in output.parents:
        raise ValueError('Cache must be outside dataset')
    rows=list(_records(source)); digest=hashlib.sha256()
    names=set()
    for split,p,l in rows:
        key=(split,p.stem.casefold())
        if key in names:
            raise ValueError(f'Duplicate image stem: {p}')
        names.add(key)
        for f in (p,l):
            stat=f.stat(); digest.update(f'{f.relative_to(source)}|{stat.st_size}|{stat.st_mtime_ns}\n'.encode())
    manifest=output/'manifest.json'
    expected={'source':str(source),'size':size,'signature':digest.hexdigest(),
              'geometry':'RGB Lanczos aspect-preserving pad114 v1'}
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8'))!=expected:
            raise RuntimeError('Stale cache; choose a new output root')
        for split,p,l in rows:
            if not (output/split/'images'/f'{p.stem}.png').is_file() or not (output/split/'labels'/l.name).is_file():
                raise RuntimeError('Incomplete cache')
        return output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Partial cache; inspect it and choose a new output root')
    for split,p,l in rows:
        dest=output/split/'images'/f'{p.stem}.png'; label=output/split/'labels'/l.name
        dest.parent.mkdir(parents=True,exist_ok=True); label.parent.mkdir(parents=True,exist_ok=True)
        with Image.open(p) as im:
            canvas,g=letterbox_image(im,size)
        transformed=transform_yolo_labels(l.read_text(encoding='utf-8-sig'),g)
        canvas.save(dest,format='PNG',compress_level=4)
        label.write_text(transformed,encoding='utf-8')
    manifest.write_text(json.dumps(expected,indent=2),encoding='utf-8')
    return output
