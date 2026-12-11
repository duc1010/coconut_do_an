import unittest
from scripts.pipeline.global_frame_coverage import coverage_filter

class GlobalCoverageTests(unittest.TestCase):
    def test_465_frame_threshold(self):
        groups=[{12},{22},{26},{15,16}]
        observed={12:set(range(1,18)),22:set(range(1,10)),26:set(range(1,15)),15:set(range(1,320)),16:{164,165,166,167,168}}
        kept,audit=coverage_filter(groups,observed,465,.04)
        self.assertEqual(kept,[(4,{15,16})])
        self.assertEqual([r["observed_frames"] for r in audit],[17,9,14,319])
        self.assertEqual(audit[0]["minimum_observed_frames"],19)
        self.assertEqual(audit[3]["global_id"],"G00004")

    def test_threshold_inclusive_and_union(self):
        groups=[{1,2},{3},{4}]
        observed={1:{1,2,3},2:{3,4},3:{1,2,3},4:{1,2,3,4}}
        kept,audit=coverage_filter(groups,observed,100,.04)
        self.assertEqual(kept,[(1,{1,2}),(3,{4})])
        self.assertEqual(audit[0]["observed_frames"],4)
        self.assertEqual(audit[1]["decision"],"REJECT_LOW_VIDEO_COVERAGE")

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):coverage_filter([],{},0,.04)
        with self.assertRaises(ValueError):coverage_filter([{1}],{1:{101}},100,.04)
