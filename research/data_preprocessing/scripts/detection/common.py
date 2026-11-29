import json
from pathlib import Path

CLASSES = ['dua_can_thu_hoach', 'dua_non', 'dua_thu_hoach', 'hoa_dua']

def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def verify(data, root=None):
    images = data.get('images', [])
    anns = data.get('annotations', [])
    cats = data.get('categories', [])
    image_ids = [x['id'] for x in images]
    ann_ids = [x['id'] for x in anns]
    cat_ids = {x['id'] for x in cats}
    image_lookup = {x['id']: x for x in images}
    errors = []
    if len(image_ids) != len(set(image_ids)): errors.append('Duplicate image IDs')
    if len(ann_ids) != len(set(ann_ids)): errors.append('Duplicate annotation IDs')
    for a in anns:
        im = image_lookup.get(a.get('image_id'))
        if im is None:
            errors.append(f"Annotation {a.get('id')}: missing image")
            continue
        if a.get('category_id') not in cat_ids: errors.append(f"Annotation {a.get('id')}: invalid category")
        b = a.get('bbox', [])
        if len(b) != 4 or b[2] <= 0 or b[3] <= 0: errors.append(f"Annotation {a.get('id')}: invalid bbox")
        elif b[0] < -0.001 or b[1] < -0.001 or b[0]+b[2] > im['width']+0.001 or b[1]+b[3] > im['height']+0.001:
            errors.append(f"Annotation {a.get('id')}: bbox outside image")
    if root:
        for im in images:
            if not (Path(root)/im['file_name']).is_file(): errors.append(f"Missing file: {im['file_name']}")
    return errors
