import unittest
from src.coconut_cls.checkpoint_compat import unpack_checkpoint

class CheckpointCompatibilityTest(unittest.TestCase):
    def test_raw(self):
        state = {"fc.weight": object()}
        self.assertEqual(unpack_checkpoint(state,224,[]),(state,False))
    def test_baseline(self):
        state = {"fc.weight": object()}
        ckpt = {"model_name":"resnet101","config":{"size":768},"model_state":state}
        self.assertEqual(unpack_checkpoint(ckpt,768,[]),(state,True))
        with self.assertRaises(ValueError):
            unpack_checkpoint(ckpt,224,[])
        with self.assertRaises(ValueError):
            unpack_checkpoint(dict(ckpt,model_name="resnet50"),768,[])
        with self.assertRaises(ValueError):
            unpack_checkpoint(dict(ckpt,classes=["wrong"]),768,["right"])

if __name__ == "__main__":
    unittest.main()
