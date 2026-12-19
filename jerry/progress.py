"""Measured mission progress; exploring known corridors must not look stalled."""
import math
from collections import deque
from statistics import median


class MeasuredTravel:
    """Filter small pose noise without dropping short translating phases.

    Phase changes preserve the anchor. Coordinate revisions and untrusted
    samples break continuity so relocalization jumps are never travel.
    """
    def __init__(self):
        self.revision = None
        self.stamp = None
        self.anchor = None
        self.points = deque(maxlen=3)
        self.distance = 0.

    def update(self, point, stamp, revision, translating, ready=True):
        if not ready or not all(math.isfinite(v) for v in (*point, stamp)):
            self.anchor = None
            self.points.clear()
            return self.distance
        if self.revision != revision or (self.stamp is not None and stamp < self.stamp):
            self.revision = revision
            self.anchor = None
            self.points.clear()
        if self.stamp is not None and stamp == self.stamp:
            return self.distance
        self.stamp = stamp
        if self.anchor is None:
            self.anchor = tuple(point)
        if not translating:
            return self.distance
        self.points.append(tuple(point))
        filtered = tuple(median(p[i] for p in self.points) for i in (0, 1))
        delta = math.dist(self.anchor, filtered)
        if delta >= .02:
            self.distance += delta
            self.anchor = filtered
        return self.distance


class MissionProgress:
    def __init__(self,now,timeout=20.):
        self.last_progress=now
        self.timeout=timeout
        self.area=0.
        self.completed=0
        self.goal_identity=None
        self.best_distance=math.inf
        self.best_heading=math.inf

    def update(self,snapshot,now):
        changed=False
        area=snapshot.get('observed_m2',0.)
        completed=snapshot.get('completed_goals',0)
        if area>=self.area+.02:
            self.area=area
            changed=True
        if completed>self.completed:
            self.completed=completed
            changed=True
        goal=snapshot.get('goal')
        pose=snapshot.get('pose')
        if goal is not None and pose is not None and snapshot.get('ready',False):
            identity=(snapshot.get('map_revision',0),snapshot.get('goal_id'),tuple(goal))
            if identity!=self.goal_identity:
                self.goal_identity=identity
                # A new coordinate/goal identity establishes a baseline; it
                # does not prove the robot moved or aligned to that goal.
                self.best_distance=math.dist(pose[:2],goal)
                bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0])-pose[2]
                self.best_heading=abs((bearing+math.pi)%(2*math.pi)-math.pi)
            distance=math.dist(pose[:2],goal)
            angle=math.atan2(goal[1]-pose[1],goal[0]-pose[0])-pose[2]
            heading=abs((angle+math.pi)%(2*math.pi)-math.pi)
            if distance<=self.best_distance-.02:
                self.best_distance=distance
                changed=True
            if heading<=self.best_heading-.05:
                self.best_heading=heading
                changed=True
        if changed:self.last_progress=now
        return now-self.last_progress<=self.timeout
