import unittest
import cv2
import numpy as np
from scripts.pipeline.foreground_filter import box_evidence,reject_detection,summarize_tracks,young_color_conflict,can_recover

def image(h,s,v):
    hsv=np.zeros((100,100,3),np.uint8);hsv[:]=(h,s,v)
    return cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)

class ForegroundTests(unittest.TestCase):
    def test_brown_green_geometry(self):
        b=box_evidence(image(15,180,140),(20,20,60,60))
        g=box_evidence(image(55,180,150),(20,20,60,60))
        self.assertEqual(reject_detection(b),"BROWN_DOMINANT")
        self.assertEqual(reject_detection(g),"")
        self.assertEqual(reject_detection(box_evidence(image(55,180,150),(1,1,95,95))),"OVERSIZED_BOX")
        self.assertEqual(reject_detection(box_evidence(image(55,180,150),(1,1,90,10))),"EXTREME_ASPECT")
    def test_ground_requires_context(self):
        img=image(15,140,110)
        img[80:95,40:60]=image(0,0,140)[:15,:20]
        e=box_evidence(img,(40,80,60,95))
        self.assertTrue(e["ground_like"])
        self.assertFalse(box_evidence(image(55,180,150),(40,80,60,95))["ground_like"])
        self.assertFalse(box_evidence(img,(20,10,40,25))["ground_like"])
    def test_multiframe(self):
        rows=[dict(track_id=1,frame=i) for i in range(1,5)]
        e=dict(brown=.5,green=.1,ground_like=False)
        out=summarize_tracks(rows,{(i,1):e for i in range(1,5)})
        self.assertEqual(out[1]["decision"],"REJECT_BROWN_TRACK")
        e=dict(brown=.3,green=.1,ground_like=False)
        out=summarize_tracks(rows,{(i,1):e for i in range(1,5)})
        self.assertEqual(out[1]["decision"],"KEEP")
        self.assertTrue(young_color_conflict([1],out))
        e=dict(brown=.05,green=.1,ground_like=True)
        out=summarize_tracks(rows,{(i,1):e for i in range(1,5)})
        self.assertEqual(out[1]["decision"],"REJECT_GROUND_LIKE_TRACK")
    def test_low_conf_recovery(self):
        m={i:dict(segment=0,matrix=[[1,0,0],[0,1,0],[0,0,1]]) for i in range(1,8)}
        a={1:(1,[10,10,30,30],3)}
        self.assertTrue(can_recover([11,10,31,30],2,a,m))
        self.assertFalse(can_recover([60,60,80,80],2,a,m))
        self.assertFalse(can_recover([11,10,31,30],5,a,m))
        self.assertFalse(can_recover([11,10,31,30],2,{1:(1,[10,10,30,30],1)},m))
        self.assertFalse(can_recover([11,10,31,30],2,{**a,2:(1,[10,10,30,30],3)},m))
