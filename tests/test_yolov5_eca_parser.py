"""stdlib-only regression tests; no YOLOv5 install or pytest needed."""
import tempfile
import unittest
from pathlib import Path

from src.coconut_det.models.yolov5_eca import patch_repo, _updated_parser


class AdapterTests(unittest.TestCase):
    def source_repo(self, root, version='v7', eol='\n'):
        models = Path(root) / 'models'
        models.mkdir(parents=True)
        common = 'import torch\nclass C3(nn.Module):\n    pass\n'
        if version == 'v7':
            memberships = (
                'Conv, GhostConv, BottleneckCSP, C3, C3TR, C3SPP, C3Ghost, C3x',
                'BottleneckCSP, C3, C3TR, C3Ghost, C3x',
            )
        elif version == 'variation':
            memberships = (
                'Conv, C3, C3x, BottleneckCSP, C3Ghost',
                'C3Ghost, C3, BottleneckCSP',
            )
        else:
            memberships = ('Conv, BottleneckCSP, C3', 'C3, C3Ghost')
        parser = ('def parse_model(d, ch):\n'
                  '    if m in {' + memberships[0] + '}:\n'
                  '        pass\n'
                  '    if m in {' + memberships[1] + '}:\n'
                  '        pass\n')
        (models / 'common.py').write_bytes(common.replace('\n', eol).encode())
        (models / 'yolo.py').write_bytes(parser.replace('\n', eol).encode())
        (models / 'yolov5s.yaml').write_text('nc: 80\n', encoding='utf-8')
        return models

    def test_v7_parser_is_registered_twice_and_backup(self):
        with tempfile.TemporaryDirectory() as root:
            models = self.source_repo(root, 'v7', eol='\r\n')
            before = (models / 'yolo.py').read_bytes()
            state = patch_repo(root, apply=False)
            self.assertFalse(state['already_patched'])
            self.assertEqual((models / 'yolo.py').read_bytes(), before)
            state = patch_repo(root, apply=True)
            self.assertTrue(state['already_patched'])
            self.assertEqual((models/'yolo.py.before_coconut_eca').read_bytes(), before)
            updated = (models / 'yolo.py').read_bytes()
            self.assertIn(b'\r\n', updated)
            self.assertEqual(updated.count(b'C3ECA'), 2)
            self.assertTrue(patch_repo(root, apply=False)['already_patched'])
            self.assertTrue(patch_repo(root, apply=True)['already_patched'])

    def test_reordered_members_still_supported(self):
        with tempfile.TemporaryDirectory() as root:
            models = self.source_repo(root, 'variation')
            self.assertTrue(patch_repo(root, apply=True)['already_patched'])
            self.assertEqual((models / 'yolo.py').read_text().count('C3ECA'), 2)

    def test_unknown_parser_fails_without_writes(self):
        with tempfile.TemporaryDirectory() as root:
            models = self.source_repo(root, 'unknown')
            data = (models/'yolo.py').read_bytes()
            with self.assertRaisesRegex(RuntimeError, 'expected exactly two'):
                patch_repo(root, apply=True)
            self.assertEqual((models/'yolo.py').read_bytes(), data)
            self.assertFalse((models/'common.py.before_coconut_eca').exists())

    def test_partial_patch_fails_without_writes(self):
        with tempfile.TemporaryDirectory() as root:
            models = self.source_repo(root, 'v7')
            p = models / 'yolo.py'
            p.write_text(p.read_text().replace('C3, C3TR, C3SPP', 'C3, C3ECA, C3TR, C3SPP'))
            with self.assertRaisesRegex(RuntimeError, 'partial C3ECA'):
                patch_repo(root, apply=True)
            self.assertFalse((models/'common.py.before_coconut_eca').exists())

    def test_parser_updates_not_duplicated(self):
        sample = ('def parse_model(d, ch):\n'
                  ' if m in {C3, BottleneckCSP, C3Ghost}:\n  pass\n'
                  ' if m in {BottleneckCSP, C3}:\n  pass\n')
        result, patched = _updated_parser(sample)
        self.assertFalse(patched)
        result2, patched2 = _updated_parser(result)
        self.assertTrue(patched2)
        self.assertEqual(result, result2)


if __name__ == '__main__':
    unittest.main()
