from pathlib import Path
from common import load, verify

sets = {}
for split in ('train','val','test'):
    folder = Path('output/split')/split
    data = load(folder/'annotations_4class.json')
    names = {im['file_name'] for im in data['images']}
    sets[split] = names
    issues = verify(data, folder/'images')
    print(f'{split}: {len(names)} images; {len(data["annotations"])} boxes; {len(issues)} issues')
    for issue in issues[:20]: print(' -', issue)
for a,b in [('train','val'),('train','test'),('val','test')]:
    overlap = sets[a] & sets[b]
    print(f'Overlap {a}/{b}: {len(overlap)} images')
    assert not overlap, f'Data leakage between {a} and {b}'
