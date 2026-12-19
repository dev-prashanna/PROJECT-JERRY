"""Physical/emulator validation using a caller-provided URL, never a saved token.

Start streaming in the app first. For an emulator use adb forward and pass
--url http://127.0.0.1:18080/TOKEN/. This script uses real Kokoro audio supplied
by --wav and --performance. It never changes the project's url.txt.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import wave

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from phone_camera.control import PhoneClient, PhoneControlError
from phone_camera.performance import EMOTIONS


def check(phone, audio, rate, performance):
    from phone_camera import PhoneCamera
    with PhoneCamera(phone.base_url()) as camera:
        camera.read(timeout=8)
        return check_active(phone, audio, rate, performance, camera)


def check_active(phone, audio, rate, performance, camera):
    initial=phone.status()
    assert initial['face_api_version']==1
    assert initial['camera_facing']=='front'
    assert initial['stream_mirrored'] is False
    # Validate expressions independently of speech.
    for feeling in EMOTIONS:
        result=phone.set_expression(feeling, .8, .3, duration_s=.3)
        assert result['face']['emotion']==feeling
    time.sleep(.4)
    assert phone.status()['face']['emotion']=='neutral'
    for gesture in ('blink','wink_left','wink_right','blush','look_left','look_center'):
        phone.gesture(gesture)
    # Invalid metadata must leave a valid ongoing utterance intact.
    performance=dict(performance,utterance_id='hardware-validation')
    duration=len(audio)/rate
    performance['expressions']=[dict(start=0,end=round(duration/2,4),emotion='happy',intensity=.8),
                                dict(start=round(duration/2,4),end=duration,emotion='shy',intensity=.8,blush=.7)]
    accepted=phone.play_speech(audio,rate,performance)
    identity=accepted['audio_id']
    invalid=dict(performance,cues=[dict(start=0,end=duration+10,viseme='open',open=1)])
    try: phone.play_speech(audio,rate,invalid)
    except PhoneControlError: pass
    else: raise AssertionError('Invalid timeline accepted')
    samples=[]
    frames=set()
    deadline=time.monotonic()+duration+8
    shapes=set(); emotions=set()
    while time.monotonic()<deadline:
        state=phone.status()
        assert state['audio_id']==identity
        frames.add(camera.read(timeout=3, max_age=1.).frame_id)
        face=state['face']; samples.append({'state':state['audio_state'],**face})
        if state['audio_state']=='completed':
            assert state['audio_route']=='phone_speaker'
            assert face['mouth_open']==0 and face['utterance_id'] is None
            break
        assert state['audio_state'] not in ('stopped','failed'), state
        if state['audio_state']=='playing':
            shapes.add(face['viseme']); emotions.add(face['emotion'])
        time.sleep(.04)
    else: raise AssertionError('Playback completion timed out')
    positions=[item['playback_s'] for item in samples if item['state']=='playing']
    assert positions==sorted(positions)
    assert positions[-1]>duration*.8
    assert {'happy','shy'}<=emotions
    assert len(shapes)>=3, shapes
    assert len(frames)>10, 'Camera did not continue during speech'
    phone.play_speech(audio,rate,dict(performance,utterance_id='cancel-validation'))
    time.sleep(.2)
    stopped=phone.stop_audio()
    assert stopped['audio_state']=='stopped'
    assert stopped['face']['mouth_open']==0
    assert stopped['face']['utterance_id'] is None
    phone.reset_face()
    return dict(camera_facing=initial['camera_facing'],duration_s=duration,
                timing_source=performance['timing_source'],observed_visemes=sorted(shapes),
                observed_emotions=sorted(emotions),camera_frames_during_speech=len(frames),samples=samples,cancellation='passed',invalid_timeline='rejected')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',required=True)
    parser.add_argument('--wav',type=Path,required=True)
    parser.add_argument('--performance',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    with wave.open(str(args.wav)) as wav:
        assert wav.getnchannels()==1 and wav.getsampwidth()==2
        rate=wav.getframerate(); audio=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32767
    report=check(PhoneClient(args.url,timeout=8),audio,rate,json.loads(args.performance.read_text()))
    args.report.write_text(json.dumps(report,indent=2))
    print(json.dumps({key:value for key,value in report.items() if key!='samples'}))


if __name__=='__main__': main()
