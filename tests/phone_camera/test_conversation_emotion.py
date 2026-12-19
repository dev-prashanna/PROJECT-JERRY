import threading
import time
from types import SimpleNamespace
import pytest

from phone_camera.conversation_emotion import reaction_to_user
from phone_camera.lifecycle import FaceLifecycle


@pytest.mark.parametrize(('utterance', 'emotion'), [
    ('The sensor reads 42.', 'neutral'),
    ('I have good news!', 'happy'),
    ('I won the contest!', 'excited'),
    ('I failed my exam', 'sad'),
    ("I can't stop crying", 'crying'),
    ('This is bad and I am furious', 'angry'),
    ('This is annoying', 'annoyed'),
    ('That is a shocking fact', 'surprised'),
    ("I don't understand", 'confused'),
    ('I feel embarrassed', 'shy'),
    ('I love you', 'affectionate'),
    ('I am so tired', 'sleepy'),
    ('Let me think about it', 'thinking'),
    ('What does angry mean?', 'thinking'),
    ('I am not angry', 'neutral'),
])
def test_immediate_reaction_covers_every_supported_face(utterance, emotion):
    pose = reaction_to_user(utterance)
    assert pose['emotion'] == emotion
    assert pose['duration_s'] == 0


def test_reaction_uses_background_face_worker_and_is_conditional_on_idle():
    sent = []
    arrived = threading.Event()

    class Phone:
        def face_command(self, command):
            sent.append(command)
            arrived.set()

    face = FaceLifecycle(Phone(), lambda: True)
    def wait_for(predicate):
        deadline = time.monotonic() + 1
        while not predicate() and time.monotonic() < deadline:
            arrived.wait(.01)
            arrived.clear()
        assert predicate()
    try:
        face.transition(SimpleNamespace(current=SimpleNamespace(value='INTERPRETING')))
        face.react('I have good news!')
        wait_for(lambda: any(c.get('emotion') == 'happy' for c in sent))
        assert any(command.get('emotion') == 'happy' and command.get('if_idle') is True for command in sent)
        assert any(command.get('mode') == 'thinking' for command in sent)
        face.finish_reply({'emotion': 'surprised', 'intensity': .8, 'blush': 0.})
        wait_for(lambda: any(c.get('emotion') == 'surprised' for c in sent))
        assert any(command.get('emotion') == 'surprised' and command.get('duration_s') == 5. for command in sent)
        face.react('Tell me about it', visual_pose={'emotion': 'angry', 'intensity': .75})
        wait_for(lambda: sent[-1].get('emotion') == 'angry')
        assert sent[-1]['emotion'] == 'angry'
    finally:
        face.transition(SimpleNamespace(current=SimpleNamespace(value='SHUTDOWN')))
