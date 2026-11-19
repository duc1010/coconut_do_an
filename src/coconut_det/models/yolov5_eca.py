"""Controlled, explicit YOLOv5 v7.0 source adapter for C3+ECA.

YOLOv5 needs the custom module available to its model parser. This adapter does
NOT run automatically: invoke --check and then --apply when ready. Original
files are backed up before changing the vendored third_party/yolov5 source.
"""
from pathlib import Path
import argparse
import csv
import re
import yaml

PATCH = '''\n\n# === Coconut proposed model: C3 + ECA ===\nclass C3ECA(C3):\n    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):\n        super().__init__(c1, c2, n, shortcut, g, e)\n        import math\n        k = max(3, int(abs((math.log2(c2) + 1) / 2)))\n        k += (k % 2 == 0)\n        self.eca_pool = nn.AdaptiveAvgPool2d(1)\n        self.eca_conv = nn.Conv1d(1, 1, k, padding=(k-1)//2, bias=False)\n        self.eca_sigmoid = nn.Sigmoid()\n    def forward(self, x):\n        y = super().forward(x)\n        a = self.eca_pool(y).squeeze(-1).transpose(-1, -2)\n        a = self.eca_sigmoid(self.eca_conv(a)).transpose(-1, -2).unsqueeze(-1)\n        return y * a\n# === End Coconut proposed model ===\n'''


def validate_repo(repo):
    repo = Path(repo).resolve()
    common = repo / 'models' / 'common.py'
    parser = repo / 'models' / 'yolo.py'
    template = repo / 'models' / 'yolov5s.yaml'
    if not (common.is_file() and parser.is_file() and template.is_file()):
        raise FileNotFoundError(f'Expected YOLOv5 source under {repo}')
    common_text = common.read_text(encoding='utf-8')
    parser_text = parser.read_text(encoding='utf-8')
    if 'class C3(nn.Module)' not in common_text or 'def parse_model(d, ch)' not in parser_text:
        raise RuntimeError('Unknown YOLOv5 version; do not modify it')
    return common, parser, template, common_text, parser_text


def _updated_parser(parser_text):
    """Register C3ECA in both C3 channel/repeat sets without assuming member order.

    YOLOv5 versions differ slightly in the order and members of the two sets.
    Only patch a recognizable YOLOv5 parse_model implementation: we require
    exactly two C3+BottleneckCSP membership sets, with no mixed patch state.
    """
    start = parser_text.find('def parse_model(d, ch)')
    if start < 0:
        raise RuntimeError('Unknown YOLOv5 parse_model signature; no source changed')
    source = parser_text[start:]
    expression = re.compile(r'if\s+m\s+in\s*\{(?P<members>[^{}]+)\}\s*:', re.DOTALL)
    candidates = []
    for match in expression.finditer(source):
        tokens = {token.strip() for token in match.group('members').split(',')}
        if 'C3' in tokens and 'BottleneckCSP' in tokens:
            candidates.append(match)
    if len(candidates) != 2:
        raise RuntimeError(
            'Unsupported YOLOv5 parser: expected exactly two C3/BottleneckCSP '
            f'channel/repeat sets, found {len(candidates)}. No source changed. '
            'Check the commit/version of third_party/yolov5/models/yolo.py.'
        )
    flags = ['C3ECA' in {v.strip() for v in match.group('members').split(',')}
             for match in candidates]
    if flags[0] != flags[1]:
        raise RuntimeError('YOLOv5 parser has partial C3ECA registration; no source changed')
    if all(flags):
        return parser_text, True
    # Build replacements from right to left to preserve character offsets.
    for match in reversed(candidates):
        members = match.group('members')
        updated, n = re.subn(r'\bC3\b', 'C3, C3ECA', members, count=1)
        if n != 1:
            raise RuntimeError('C3 membership not found; no source changed')
        source = source[:match.start('members')] + updated + source[match.end('members'):]
    return parser_text[:start] + source, False


def patch_repo(repo, apply=False):
    """Read-only by default. Explicit --apply backs up both vendor files."""
    common, parser, template, ct, pt = validate_repo(repo)
    new_pt, parser_patched = _updated_parser(pt)
    common_patched = 'class C3ECA(C3):' in ct
    if parser_patched != common_patched:
        raise RuntimeError(
            'Partial C3ECA registration detected between models/common.py and '
            'models/yolo.py. Inspect the vendored repository before continuing.'
        )
    result = {
        'repo': str(Path(repo).resolve()),
        'already_patched': parser_patched and common_patched,
        'compatible_parser': True,
        'source_unchanged': not apply,
    }
    if not apply or result['already_patched']:
        return result

    backup_common = common.with_suffix('.py.before_coconut_eca')
    backup_parser = parser.with_suffix('.py.before_coconut_eca')
    for backup in (backup_common, backup_parser):
        if backup.exists():
            raise FileExistsError(
                f'Backup already exists: {backup}. Inspect before changing vendor source.'
            )
    # Check both updates and backup paths BEFORE changing either vendor file.
    backup_common.write_bytes(common.read_bytes())
    backup_parser.write_bytes(parser.read_bytes())
    def write_preserving_newlines(path, content):
        original = path.read_bytes()
        normalized = content.replace('\r\n', '\n')
        if b'\r\n' in original:
            normalized = normalized.replace('\n', '\r\n')
        path.write_bytes(normalized.encode('utf-8'))

    try:
        write_preserving_newlines(common, ct + PATCH)
        write_preserving_newlines(parser, new_pt)
    except BaseException:
        # Restore both files from untouched backups if either write fails.
        common.write_bytes(backup_common.read_bytes())
        parser.write_bytes(backup_parser.read_bytes())
        raise
    result['already_patched'] = True
    result['source_unchanged'] = False
    return result


def architecture_yaml(repo, path, proposed=True):
    _, _, source, _, _ = validate_repo(repo)
    net = yaml.safe_load(source.read_text(encoding='utf-8'))
    net['nc'] = 1
    if proposed:
        for index in (4, 6):
            if net['backbone'][index][2] != 'C3':
                raise ValueError(f'Expected C3 at YOLOv5s backbone[{index}]')
            net['backbone'][index][2] = 'C3ECA'
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(net, sort_keys=False), encoding='utf-8')
    with dest.with_suffix('.layers.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'part', 'from', 'repeat', 'module', 'args'])
        for i, (frm, repeat, module, args) in enumerate(net['backbone'] + net['head']):
            writer.writerow([i, 'backbone' if i < len(net['backbone']) else 'head', frm, repeat, module, args])
    return dest


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default='third_party/yolov5')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--apply', action='store_true')
    a = p.parse_args()
    print(patch_repo(a.repo, apply=a.apply))
    if a.check:
        print('READ-ONLY: no source changes.')
    else:
        print('Patched vendored YOLOv5 source; backups *.before_coconut_eca created.')


if __name__ == '__main__':
    main()
