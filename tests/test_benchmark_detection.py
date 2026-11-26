import unittest
from benchmark.detection_eval import iou,match,metrics

class TestDetectionEval(unittest.TestCase):
    def test_match_duplicates_and_misses(self):
        a=(0,0,10,10);b=(20,20,30,30)
        self.assertEqual(iou(a,a),1)
        self.assertEqual(iou(a,b),0)
        self.assertEqual(match([a,b],[(.9,a),(.8,a)],.5),(1,1,1))
        self.assertEqual(metrics(1,1,1)["f1"],.5)
    def test_empty(self):
        self.assertEqual(match([],[],.5),(0,0,0))
        self.assertIsNone(metrics(0,0,0)["f1"])
