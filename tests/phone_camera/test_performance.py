import math
import unittest

import numpy as np
from phone_camera.performance import mouth_cues, expression, infer_expression


class PerformanceTests(unittest.TestCase):
    def test_duration_mapping_keeps_closed_lips_and_silences(self):
        audio = np.full(24000, .2, np.float32)
        audio[12000:16000] = 0
        cues, source = mouth_cues(audio, 24000, 'maʊ', [3, 12, 12, 12, 1])
        self.assertEqual(source, 'kokoro_durations')
        self.assertEqual(cues[0]['viseme'], 'closed')
        self.assertIn('open', {cue['viseme'] for cue in cues})
        self.assertIn('round', {cue['viseme'] for cue in cues})
        self.assertTrue(any(cue['viseme']=='rest' and .52<=cue['start']<=.64 for cue in cues))
        self.assertEqual(cues[-1]['end'], 1.)
        self.assertTrue(all(a['end']==b['start'] for a,b in zip(cues,cues[1:])))

    def test_vocab_filter_matches_model_duration_indices(self):
        cues, source = mouth_cues(np.full(2400,.2),24000,'ˈm',[3,4,1],{'m': 1})
        self.assertEqual(source,'kokoro_durations')
        self.assertEqual(cues[0]['viseme'],'closed')

    def test_missing_or_misaligned_duration_is_marked_fallback(self):
        for durations in (None, [1,2], [3,float('nan'),1]):
            cues, source = mouth_cues(np.zeros(2400),24000,'m',durations)
            self.assertEqual(source,'audio_energy')
            self.assertTrue(all(cue['open']==0 for cue in cues))

    def test_expression_input_bounds(self):
        for kwargs in ({'emotion':'unknown'}, {'intensity':math.nan}, {'blush':2}, {'gaze_x':-2}, {'duration_s':301}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): expression(**kwargs)
        self.assertEqual(infer_expression('I am not happy about this.')['emotion'],'neutral')
        self.assertEqual(infer_expression('Welcome back!')['emotion'],'happy')
        self.assertEqual(infer_expression('The sensor reports 42.')['emotion'],'neutral')
