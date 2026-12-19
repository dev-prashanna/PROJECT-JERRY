"""Coalesced AURA state -> phone face modes, without network work on agent threads."""
import threading


class FaceLifecycle:
    def __init__(self, phone, enabled):
        self.phone, self.enabled = phone, enabled
        self._condition = threading.Condition()
        self._pending = None
        self._pending_pose = None
        self._closed = False
        self._worker = threading.Thread(target=self._run, name='phone-face-mode', daemon=True)
        self._worker.start()

    def transition(self, transition):
        state = transition.current.value
        mode = ('listening' if state == 'LISTENING' else 'thinking'
                if state in {'TRANSCRIBING','INTERPRETING','CAPTURING','PERCEIVING','GENERATING'} else 'idle')
        with self._condition:
            if self._closed: return
            self._pending = mode if self.enabled() else None
            if state == 'SPEAKING':
                self._pending_pose = None
            if state == 'SHUTDOWN': self._closed = True
            self._condition.notify()

    def react(self, transcript, visual_pose=None):
        from .conversation_emotion import reaction_to_user
        pose = reaction_to_user(transcript)
        if visual_pose is not None and pose is not None and pose['emotion'] in {'neutral', 'thinking'}:
            pose = visual_pose
        if pose is None or not self.enabled():
            return
        with self._condition:
            if self._closed: return
            self._pending_pose = pose
            self._condition.notify()

    def finish_reply(self, pose):
        """Keep the reply's face briefly after playback, including on older apps."""
        if not pose or not self.enabled():
            return
        with self._condition:
            if self._closed: return
            self._pending_pose = {**pose, 'duration_s': 5.}
            self._condition.notify()

    def _run(self):
        previous = None
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._pending_pose is not None or self._closed)
                mode, self._pending = self._pending, None
                pose, self._pending_pose = self._pending_pose, None
                closed = self._closed
            if pose is not None or (mode is not None and mode != previous):
                try:
                    command = dict(pose or {})
                    if pose is not None:
                        command['if_idle'] = True
                    if mode is not None:
                        command['mode'] = mode
                    self.phone.face_command(command)
                    if mode is not None: previous = mode
                except Exception:
                    # Optional mode display cannot break camera/speech on older apps.
                    previous = None
            if closed: return
