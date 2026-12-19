from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realtime_depth_app.src.camera import Frame,LatestSlot
from realtime_depth_app.src.pipeline import Pipeline,InferenceWorker
from realtime_depth_app.src.temporal_filter import DepthSmoother
from realtime_depth_app.src.geometry import CameraIntrinsics
from realtime_depth_app.src.robot_memory import write_memory,read_memory,default_memory_path
from realtime_depth_app.src.robot_slam import OccupancyMap,FrontierPlanner,PathFollower


def load_app():
    path=Path(__file__).resolve().parents[1]/'main.py'
    spec=importlib.util.spec_from_file_location('audit_depth_app',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_shutdown_timeout_keeps_resource_ownership_and_discards_late_result():
    entered=threading.Event();release=threading.Event();released=[]
    def infer(*args,**kwargs):
        entered.set();release.wait(5.)
        return NS(depth=np.ones((2,2)))
    frames=LatestSlot();depths=LatestSlot()
    worker=InferenceWorker(NS(infer=infer),frames,depths,DepthSmoother(False,.5,1))
    pipeline=Pipeline.__new__(Pipeline)
    pipeline.capture=NS(stop=lambda:None,is_alive=lambda:False)
    pipeline.inference=worker;pipeline.source=NS(release=lambda:released.append(True));pipeline._started=True
    worker.start()
    try:
        frames.put(Frame(1,np.zeros((2,2,3),np.uint8),0.))
        assert entered.wait(2.)
        with pytest.raises(TimeoutError):pipeline.stop(timeout_s=.01)
        assert pipeline.started and not released
        release.set();pipeline.stop()
        assert not worker.is_alive() and not pipeline.started and released
        assert depths.get() is None
    finally:release.set();worker.join(2.)


def test_headless_error_always_stops_pipeline():
    app=load_app();stopped=[];instance=app.DepthApp.__new__(app.DepthApp)
    instance.pipeline=NS(start=lambda:None,depth_slot=NS(wait_new=lambda *a,**kw:(0,None)),
        inference=NS(error='forced error'),stop=lambda:stopped.append(True))
    assert instance.run_headless(1,.1)==2 and stopped==[True]


def test_undistortion_enabled_scaled_and_depth_aligned(cfg,tmp_path,monkeypatch):
    app=load_app()
    path=tmp_path/'intrinsics.json'
    import json
    path.write_text(json.dumps(CameraIntrinsics(40.,40.,16.,12.,32,24,dist=[.3,0.,0.,0.,0.]).to_dict()))
    cfg.geometry.intrinsics=str(path);cfg.geometry.undistort=True
    monkeypatch.setattr(app,'DepthEngine',lambda _:NS(device='cpu',estimation_type='relative'))
    monkeypatch.setattr(app,'Pipeline',lambda *a,**kw:NS())
    instance=app.DepthApp(cfg)
    assert instance.undistorter is not None
    depth=np.indices((48,64)).sum(axis=0).astype(np.float32)
    frame=np.repeat(depth[:,:,None],3,axis=2)
    corrected=instance._prepare_frame(frame)
    measured=instance._prepare_depth(depth)
    assert corrected.shape==frame.shape and measured.shape==depth.shape
    assert instance.undistorter.intrinsics.width==64
    assert not np.array_equal(corrected,frame)
    expected=instance.undistorter.apply_depth(depth)
    assert np.array_equal(measured,expected)


def test_concurrent_checkpoint_writers_publish_only_complete_archives(tmp_path,monkeypatch):
    import realtime_depth_app.src.robot_memory as memory
    original=memory.np.savez_compressed;barrier=threading.Barrier(2)
    def synchronize(*args,**kwargs):
        original(*args,**kwargs);barrier.wait(3.)
    monkeypatch.setattr(memory.np,'savez_compressed',synchronize)
    path=tmp_path/'checkpoint.npz'
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(write_memory,path,{'identity':i,'array':np.full(100,i)}) for i in range(2)]
        for job in jobs:job.result(5.)
    state=read_memory(path)
    assert np.all(state['array']==state['identity'])
    assert not list(tmp_path.glob('*.tmp'))


def test_checkpoint_names_isolate_domains_and_worlds(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID','87');first=default_memory_path(True)
    monkeypatch.setenv('ROS_DOMAIN_ID','88');assert default_memory_path(True)!=first
    second=default_memory_path(True)
    monkeypatch.setenv('JERRY_WORLD_NAME','another/world');assert default_memory_path(True)!=second


def test_no_frontier_fast_path_skips_graph_search(monkeypatch):
    import realtime_depth_app.src.robot_slam as slam
    occupancy=OccupancyMap();occupancy.observed[:]=True;occupancy.logodds[:]=-3
    monkeypatch.setattr(slam.heapq,'heappop',lambda _:pytest.fail('No graph traversal is necessary'))
    planner=FrontierPlanner();planner.plan(occupancy,[0.,0.,0.])
    assert planner.state=='NO_REACHABLE_FRONTIER' and planner.goal is None


def test_cached_clearance_invalidates_on_same_array_occupancy_change():
    occupancy=OccupancyMap(size=80);occupancy.observed[:]=True;occupancy.logodds[:]=-3
    grid=occupancy.grid();navigation={'grid':grid,'resolution':.05}
    follower=PathFollower();first=follower.safe_map(navigation)
    assert follower.safe_map(navigation) is first
    grid[40,40]=100
    second=follower.safe_map(navigation)
    assert second is not first and not second[40,40]
    grid[40,40]=-1
    assert not follower.safe_map(navigation)[40,40]


def test_monitor_position_does_not_count_as_autonomous_arrival():
    occupancy=OccupancyMap();occupancy.observed[:]=True;occupancy.logodds[:]=-3
    planner=FrontierPlanner();planner.goal=[.025,.025];planner.goal_id=1
    for stamp in [0.,.6]:planner.plan(occupancy,[0.,0.,0.],stamp,movement_enabled=False)
    assert planner.completed_goals==0


def test_calibration_check_loads_profile_and_honors_skip(cfg,tmp_path,monkeypatch):
    path=Path(__file__).resolve().parents[1]/'tools/calibrate.py'
    spec=importlib.util.spec_from_file_location('audit_calibration_tool',path)
    tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
    loaded=[];released=[]
    monkeypatch.setattr(tool,'load_profile',lambda path:(loaded.append(path) or NS(model='probe')))
    monkeypatch.setattr(tool,'DepthEngine',lambda _:NS())
    monkeypatch.setattr(tool,'CameraSource',lambda _:NS(release=lambda:released.append(True),
        read=lambda:pytest.fail('Skipped distance must not capture')))
    monkeypatch.setattr('builtins.input',lambda _:'s')
    args=NS(out=str(tmp_path/'profile.json'),distances='1.0',samples=1,region=3,interval=0.)
    assert tool.run_check(cfg,args)==1 and loaded and released
