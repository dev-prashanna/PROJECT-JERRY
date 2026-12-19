import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np
from phone_camera.backend import FaceBackend


class Phone:
    def __init__(self):
        self.sent=[]; self.identity=0; self.completed=threading.Event(); self.uploaded=threading.Event()
    def base_url(self): return 'http://phone/session/'
    def status(self, **kwargs):
        return {'face_api_version':1,'audio_id':self.identity,'audio_state':'completed' if self.completed.is_set() else 'playing',
                'audio_route':'phone_speaker','face':{'utterance_id':self.sent[-1]['utterance_id'] if self.sent else None}}
    def play_speech(self,audio,rate,metadata,**kwargs):
        self.sent.append(metadata); self.identity+=1; self.uploaded.set(); return self.status()
    def stop_audio(self,**kwargs): self.identity+=1; return {'audio_state':'stopped'}


class Engine:
    def __init__(self): self.entered=threading.Event(); self.release=threading.Event(); self.release.set()
    def synthesize_performance(self,*args,**kwargs):
        self.entered.set(); self.release.wait(3)
        return SimpleNamespace(audio=np.full(2400,.1),sample_rate=24000,performance={
            'cues':[dict(start=0.,end=.1,viseme='open',open=.5)],'timing_source':'kokoro_durations'})


def wait_for(predicate):
    end=time.monotonic()+3
    while time.monotonic()<end:
        if predicate(): return
        time.sleep(.01)
    assert predicate()


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.phone=Phone(); self.engine=Engine(); self.backend=FaceBackend(self.phone, lambda:self.engine)
    def tearDown(self): self.engine.release.set(); self.backend.close()
    def job(self,identity): return self.backend.status(identity)['jobs'][0]
    def test_segments_have_exact_audio_offsets_and_completion_is_confirmed(self):
        queued=self.backend.speak(segments=[{'text':'Hello','emotion':'happy'},{'text':'Sorry','emotion':'sad'}])
        self.assertEqual(queued['state'],'queued'); identity=queued['utterance_id']
        self.assertTrue(self.phone.uploaded.wait(1))
        metadata=self.phone.sent[0]
        self.assertEqual([(x['start'],x['end']) for x in metadata['expressions']],[(0.,.1),(.1,.2)])
        self.assertEqual(metadata['cues'][1]['start'],.1)
        self.assertNotEqual(self.job(identity)['state'],'completed')
        self.phone.completed.set(); wait_for(lambda:self.job(identity)['state']=='completed')
    def test_stop_during_synthesis_never_uploads_late_audio(self):
        self.engine.release.clear()
        identity=self.backend.speak('Hello')['utterance_id']
        self.assertTrue(self.engine.entered.wait(1)); self.backend.stop(); self.engine.release.set()
        self.backend._queue.join()
        self.assertEqual(self.job(identity)['state'],'cancelled'); self.assertEqual(self.phone.sent,[])
    def test_queue_is_bounded_and_cancelled_jobs_do_not_replay(self):
        import queue
        self.engine.release.clear(); identity=self.backend.speak('First')['utterance_id']; self.engine.entered.wait(1)
        pending=[self.backend.speak('Next')['utterance_id'] for _ in range(4)]
        with self.assertRaises(queue.Full): self.backend.speak('Overflow')
        self.backend.stop(); self.engine.release.set(); self.backend._queue.join()
        self.assertTrue(all(self.job(key)['state']=='cancelled' for key in [identity]+pending))
        self.assertEqual(self.phone.sent,[])
    def test_invalid_requests_are_not_enqueued(self):
        for kwargs in ({'text':''},{'text':'x','segments':[{'text':'y'}]}, {'text':'x','emotion':'bogus'},
                       {'text':'x','speed':float('nan')},{'segments':[]},{'text':'x'*2001}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): self.backend.speak(**kwargs)
        self.assertEqual(self.backend.status()['jobs'],[])
