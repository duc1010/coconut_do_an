import tempfile
import unittest
from pathlib import Path
from PIL import Image
from benchmark.compact_web_history import compact_job

class CompactHistoryTest(unittest.TestCase):
    def test_keep_paths_dimensions_and_non_preview_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final = root / "final_results"
            final.mkdir()
            (final / "yield_summary.json").write_text("{}")
            (final / "result_global_reid.mp4").write_bytes(b"video")
            frames = root / "frames"
            frames.mkdir()
            path = frames / "frame_00000001.jpg"
            im = Image.effect_noise((640, 480), 80).convert("RGB")
            im.save(path, quality=95)
            crops = root / "crops"
            crops.mkdir()
            crop = crops / "frame_00000001.jpg"
            im.save(crop, quality=95)
            original = crop.read_bytes()
            before = path.stat().st_size
            stats = compact_job(root)
            self.assertGreater(stats["saved_bytes"], 0)
            self.assertLess(path.stat().st_size, before)
            with Image.open(path) as image:
                self.assertEqual(image.size, (640, 480))
            self.assertEqual(crop.read_bytes(), original)
            self.assertEqual((final / "result_global_reid.mp4").read_bytes(), b"video")
            self.assertEqual(compact_job(root), stats)

if __name__ == "__main__":
    unittest.main()
