"""Conservative camera-relative-depth local avoidance.
Relative depth provides ranking, never metres. No simulator pose is consumed.
"""
from dataclasses import dataclass
import math
import numpy as np

SIDES=('rear',)
@dataclass(frozen=True)
class RangeReading:
    value: float
    age_wall: float
    age_sensor: float
    minimum: float=.02
    maximum: float=4.
    def usable(self):
        return (0<=self.age_wall<=.8 and -.1<=self.age_sensor<=.65 and not math.isnan(self.value)
                and (not math.isfinite(self.value) or self.minimum<=self.value<=self.maximum))
    def clearance(self):
        if self.value==math.inf:return self.maximum
        if self.value==-math.inf:return 0.
        return self.value
@dataclass(frozen=True)
class DepthView:
    proximity: np.ndarray
    scores: tuple[float,float,float]
    fractions: tuple[float,float,float]
    valid_fraction: float
    usable: bool

@dataclass(frozen=True)
class MetricView:
    clearance_m: tuple[float,float,float]
    valid_fraction: float
    usable: bool

@dataclass(frozen=True)
class Decision:
    linear: float
    angular: float
    state: str
    reason: str

def analyze_depth(depth: np.ndarray, convention: str='inverse')->DepthView:
    if depth.ndim!=2 or depth.size==0:
        return DepthView(np.zeros((1,1),np.float32),(1.,)*3,(1.,)*3,0.,False)
    finite=np.isfinite(depth);valid=float(finite.mean());p=np.zeros_like(depth,dtype=np.float32)
    if valid<.95:return DepthView(p,(1.,)*3,(1.,)*3,valid,False)
    lo,hi=np.percentile(depth[finite],[2,98]);span=hi-lo
    if span<=max(1e-6,abs(float(hi))*1e-6):return DepthView(p,(1.,)*3,(1.,)*3,valid,False)
    p[finite]=np.clip((depth[finite]-lo)/span,0,1)
    if convention=='forward':p[finite]=1.-p[finite]
    p[~finite]=1.
    h,w=p.shape;scores=[];fractions=[]
    # Exclude sky and near floor: these ROIs inspect the forward obstacle band.
    for a,b in [(.06,.34),(.34,.66),(.66,.94)]:
        roi=p[int(.20*h):max(int(.20*h)+1,int(.70*h)),int(a*w):max(int(a*w)+1,int(b*w))]
        scores.append(float(np.percentile(roi,80)));fractions.append(float(np.mean(roi>.72)))
    return DepthView(p,tuple(scores),tuple(fractions),valid,True)

def analyze_metric_depth(depth: np.ndarray) -> MetricView:
    """Measure the obstacle band above the floor in Gazebo depth metres."""
    if depth.ndim!=2 or min(depth.shape)<20:
        return MetricView((0.,)*3,0.,False)
    h,w=depth.shape
    band=depth[int(.30*h):int(.54*h),:]
    valid=np.isfinite(band) | np.isposinf(band)
    valid_fraction=float(valid.mean())
    if valid_fraction<.8:return MetricView((0.,)*3,valid_fraction,False)
    metres=np.where(np.isposinf(band),5.,band)
    scores=[]
    for a,b in [(.06,.34),(.34,.66),(.66,.94)]:
        roi=metres[:,int(a*w):int(b*w)]
        samples=roi[np.isfinite(roi) & (roi>.04)]
        if samples.size<roi.size*.8:return MetricView((0.,)*3,valid_fraction,False)
        scores.append(float(np.percentile(samples,15)))
    return MetricView(tuple(scores),valid_fraction,True)

def preferred_sector(view: DepthView) -> int:
    """Pick the clearest image column, preferring straight travel near a tie."""
    costs=[score+.7*fraction for score,fraction in zip(view.scores,view.fractions)]
    best=int(np.argmin(costs))
    return 1 if costs[1] <= costs[best]+.08 else best

def uninformative_forward_image(bgr: np.ndarray) -> bool:
    """A nearly featureless camera view cannot support an advance decision."""
    if bgr is None or bgr.ndim!=3 or bgr.shape[2]<3:return True
    h,w=bgr.shape[:2]
    if h<20 or w<20:return True
    roi=bgr[int(.15*h):int(.75*h),int(.1*w):int(.9*w),:3]
    gray=roi.astype(np.float32).mean(axis=2)
    return float(gray.std())<3.5

class AvoidancePolicy:
    """Local space seeking from relative depth.

    Slow, bounded pivots cannot certify unseen side clearance. Never reverse
    automatically. Camera/depth must remain fresh.
    """
    def __init__(self, require_rear=False, require_metric=False):
        self.require_rear = require_rear
        self.require_metric = require_metric
        self.turn=0.;self.turn_start=0.;self.exhausted=False
        self.scan_start=None;self.scan_direction=0.;self.clear_since=None;self.exhausted_reason=''
    def reset(self):
        self.turn=0.;self.exhausted=False
        self.scan_start=None;self.scan_direction=0.;self.clear_since=None;self.exhausted_reason=''
    def decide(self,view,readings,now,depth_age,camera_age,clock_age,visual_blocked=False,metric=None,metric_age=0.):
        def stop(reason):return Decision(0.,0.,'STOP',reason)
        if not all(math.isfinite(x) and x>=-.1 for x in (now,depth_age,camera_age,clock_age)):
            return stop('Invalid sensor timing')
        if clock_age>1.:return stop('Simulation clock paused or missing')
        if camera_age>.65:return stop('Camera stream stale or missing')
        if view is None or not view.usable:return stop('Depth unavailable or unreliable')
        if depth_age>.45:return stop('Depth prediction stale')
        if self.require_metric:
            if metric is None or not metric.usable:return stop('Metric depth unavailable or unreliable')
            if not math.isfinite(metric_age) or metric_age<-.1 or metric_age>.45:return stop('Metric depth stale')
        rear_clearance = None
        if self.require_rear:
            for side in SIDES:
                if side not in readings or not readings[side].usable():return stop(side.upper()+' ultrasound stale or invalid')
            rear_clearance=readings['rear'].clearance()
            if rear_clearance<.18:return stop('REAR emergency clearance < 0.18 m')
        ls,cs,rs=view.scores;lf,cf,rf=view.fractions
        mc=metric.clearance_m if metric is not None and metric.usable else None
        blocked=mc[1]<.65 if mc else cf>.22 and cs>.78
        forward_clear=(mc[1]>=.9 if mc else cf<.16 and cs<.70) and not visual_blocked
        if self.exhausted:return stop(self.exhausted_reason)
        if self.scan_start is not None:
            if rear_clearance is not None and rear_clearance<.20:return stop('Rear clearance too small for pivot')
            if forward_clear:
                if self.clear_since is None:self.clear_since=now
                if now-self.clear_since>=.7:
                    self.scan_start=None;self.scan_direction=0.;self.clear_since=None
                else:
                    return Decision(0.,self.scan_direction,'SCAN','Checking a possible clear forward view')
            else:self.clear_since=None
            if self.scan_start is not None:
                if now-self.scan_start>=24.:
                    self.exhausted=True;self.scan_start=None
                    self.exhausted_reason='No clear forward view found during bounded sweep; inspect surroundings'
                    return stop(self.exhausted_reason)
                return Decision(0.,self.scan_direction,'SCAN','Scanning for a clear forward view')
        all_blocked=visual_blocked or (blocked and (max(mc[0],mc[2])<.75 if mc else min(ls+.7*lf,rs+.7*rf)>.95))
        if all_blocked and (not self.turn or now-self.turn_start>=.7):
            if rear_clearance is not None and rear_clearance<.20:return stop('Rear clearance too small for pivot')
            self.scan_start=now;self.clear_since=None
            self.scan_direction=self.turn or ((.30 if mc[0]>=mc[2] else -.30) if mc else (.30 if ls+.7*lf<=rs+.7*rf else -.30))
            self.turn=0.
            reason='Camera view lacks visual detail; scanning for an opening' if visual_blocked else 'All visible sectors blocked; scanning in place for an opening'
            return Decision(0.,self.scan_direction,'SCAN',reason)
        if self.turn:
            if rear_clearance is not None and rear_clearance<.20:return stop('Rear clearance too small for pivot')
            if forward_clear and now-self.turn_start>.7:
                self.turn=0.;self.exhausted=False
            elif now-self.turn_start>8.:
                self.exhausted=True
                self.exhausted_reason='Turn timeout; Stop and inspect before restarting'
                return stop(self.exhausted_reason)
            else:return Decision(0.,self.turn,'TURN','Turning toward the clearer depth sector')
        if blocked:
            if rear_clearance is not None and rear_clearance<.20:return stop('Rear clearance too small for pivot')
            self.turn=(.30 if mc[0]>=mc[2] else -.30) if mc else (.30 if ls+.7*lf<=rs+.7*rf else -.30)
            self.turn_start=now
            return Decision(0.,self.turn,'TURN','Obstacle ahead; selecting clearer depth sector')
        speed=.03*float(np.clip((mc[1]-.45)/.55,.25,1.)) if mc else .03*float(np.clip(1.-cf,.25,1.))
        target=(1 if mc[1]>=max(mc)-.25 else int(np.argmax(mc))) if mc else preferred_sector(view)
        yaw=(.12 if target==0 else -.12 if target==2 else 0.)
        yaw=float(np.clip(yaw+((mc[0]-mc[2])*.04 if mc else (rs-ls)*.08),-.16,.16))
        # Steer toward lower relative proximity, without claiming metric depth.
        return Decision(speed,yaw,'ADVANCE','Seeking open space using simulated metric depth' if mc else 'Seeking open space using live relative depth')
