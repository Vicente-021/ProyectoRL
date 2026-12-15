import unittest

import numpy as np

from fortress_rl.preview import scale_preview_frame


class PreviewScalingTests(unittest.TestCase):
    def test_upscales_small_craftground_capture_to_readable_size(self):
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        frame[10, 20] = (255, 64, 32)

        scaled = scale_preview_frame(frame)

        self.assertEqual(scaled.shape, (360, 640, 3))
        self.assertTrue(np.all(scaled[40:44, 80:84] == (255, 64, 32)))
        self.assertEqual(frame.shape, (90, 160, 3))

    def test_does_not_change_frames_already_at_preview_resolution(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.assertIs(scale_preview_frame(frame), frame)


if __name__ == "__main__":
    unittest.main()
