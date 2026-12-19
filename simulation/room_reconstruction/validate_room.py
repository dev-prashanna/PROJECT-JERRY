#!/usr/bin/env python3
"""Check resource paths, SDF, robot clearance, and optional real Gazebo physics/rendering."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parent


def validate_files():
    config=json.loads((ROOT/'layout.json').read_text())
    parts=json.loads((ROOT/'parts.json').read_text())
    paths=[ROOT/'assets/captured_room/model.sdf',ROOT/'worlds/captured_room.sdf']
    if (ROOT/'worlds/captured_room_vbmd.sdf').exists():paths.append(ROOT/'worlds/captured_room_vbmd.sdf')
    env=dict(os.environ,SDF_PATH=str(ROOT/'assets'),GZ_SIM_RESOURCE_PATH=str(ROOT/'assets'))
    checks={}
    for path in paths:
        result=subprocess.run(['gz','sdf','-k',str(path)],env=env,capture_output=True,text=True,timeout=30)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        checks[path.name]=result.stdout.strip()
    model=ET.parse(paths[0]).getroot()
    for node in model.findall('.//uri')+model.findall('.//albedo_map'):
        value=node.text.removeprefix('model://captured_room/')
        assert (paths[0].parent/value).is_file(), node.text
    all_names=[p['name'] for p in parts];assert len(set(all_names))==len(all_names)
    assert all(all(v>0 for v in p['size']) for p in parts)
    assert model.find('model/static').text=='true'
    assert not any(c.find('geometry/mesh') is not None for c in model.findall('.//collision'))
    assert any(p['name']=='ceiling_collision' and not p['visual'] and p['collision'] for p in parts)
    report=json.loads((ROOT/'build_report.json').read_text())
    assert report['spawn_clearance_m']>=config['spawn']['clearance_radius']
    return dict(sdf=checks,primitive_collisions=True,resources_exist=True,unique_parts=True,
                spawn_clearance_m=report['spawn_clearance_m'],visuals=report['visuals'],collisions=report['collisions'])


def live_check(with_robot=False):
    # Import transport only for a live test, after isolated partition is configured.
    os.environ['GZ_PARTITION']='captured_room_validation_'+str(os.getpid())
    os.environ['GZ_IP']='127.0.0.1'
    from gz.transport13 import Node
    from gz.msgs10.image_pb2 import Image as GzImage
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.msgs10.laserscan_pb2 import LaserScan
    from PIL import Image
    import numpy as np
    root=ET.parse(ROOT/'worlds'/('captured_room_vbmd.sdf' if with_robot else 'captured_room.sdf')).getroot();world=root.find('world')
    # No actuator commands are sent. Falling spheres are independent contact probes.
    probes={'floor':([.70,-.40,.65],.04),'bed':([-1.4,0,.95],.64),
            'under_desk':([-.35,1.18,.40],.04),'wardrobe':([1.6,.50,2.45],2.14),
            'ceiling':([.4,-.3,3.25],2.87)}
    for name,(xyz,_) in probes.items():
        model=ET.SubElement(world,'model',name='probe_'+name);ET.SubElement(model,'pose').text=' '.join(map(str,xyz+[0,0,0]));link=ET.SubElement(model,'link',name='ball')
        inertial=ET.SubElement(link,'inertial');ET.SubElement(inertial,'mass').text='.1';inertia=ET.SubElement(inertial,'inertia')
        for tag,value in [('ixx','.000064'),('iyy','.000064'),('izz','.000064'),('ixy','0'),('ixz','0'),('iyz','0')]:ET.SubElement(inertia,tag).text=value
        for tag in ['collision','visual']:
            node=ET.SubElement(link,tag,name='ball_'+tag);geo=ET.SubElement(node,'geometry');ET.SubElement(ET.SubElement(geo,'sphere'),'radius').text='.04'
    for name,pose,size in [('overhead','0 0 2.65 0 1.5707963 1.5707963',(1024,1024)),('room_view','-1.05 -1.10 1.65 0 0.35 0.65',(1280,720))]:
        model=ET.SubElement(world,'model',name='inspection_'+name);ET.SubElement(model,'static').text='true';ET.SubElement(model,'pose').text=pose
        link=ET.SubElement(model,'link',name='camera_link');sensor=ET.SubElement(link,'sensor',name='camera',type='camera');ET.SubElement(sensor,'topic').text='/room_validation/'+name;ET.SubElement(sensor,'always_on').text='true';ET.SubElement(sensor,'update_rate').text='2'
        camera=ET.SubElement(sensor,'camera');ET.SubElement(camera,'horizontal_fov').text='1.65';image=ET.SubElement(camera,'image');ET.SubElement(image,'width').text=str(size[0]);ET.SubElement(image,'height').text=str(size[1]);ET.SubElement(image,'format').text='R8G8B8'
        clip=ET.SubElement(camera,'clip');ET.SubElement(clip,'near').text='.03';ET.SubElement(clip,'far').text='20'
    directory=ROOT/'validation';directory.mkdir(exist_ok=True)
    path=directory/'physics_render_check.sdf';ET.ElementTree(root).write(path)
    frames={};poses={};ranges={};node=Node()
    def frame_cb(name):
        def callback(msg):frames[name]=copy.deepcopy(msg)
        return callback
    def pose_cb(msg):
        for pose in msg.pose:
            if pose.name.startswith('probe_') or pose.name=='vbmd':poses[pose.name]=[pose.position.x,pose.position.y,pose.position.z]
    node.subscribe(Pose_V,'/world/captured_room/dynamic_pose/info',pose_cb)
    for name in ['overhead','room_view']:node.subscribe(GzImage,'/room_validation/'+name,frame_cb(name))
    expected_ranges=[]
    if with_robot:
        node.subscribe(GzImage,'/camera/image_raw',frame_cb('robot_camera'))
        expected_ranges=[s.findtext('topic').rsplit('/',1)[-1] for s in world.findall("model[@name='vbmd']/link/sensor") if s.get('type')=='gpu_lidar' and '/sim/sonar_rays/' in s.findtext('topic','')]
        for side in expected_ranges:
            def range_cb(msg,s=side):ranges[s]=list(msg.ranges)
            node.subscribe(LaserScan,'/sim/sonar_rays/'+side,range_cb)
    env=dict(os.environ,GZ_SIM_RESOURCE_PATH=str(ROOT/'assets'),SDF_PATH=str(ROOT/'assets'),GZ_HOMEDIR=str(directory/'gz_home'))
    log_path=directory/'gazebo_runtime.log'
    with log_path.open('w') as log:
        proc=subprocess.Popen(['gz','sim','-s','-r','--headless-rendering','-v','3',str(path)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+55
            settled=False
            while time.monotonic()<deadline:
                if proc.poll() is not None:raise RuntimeError('Gazebo exited: '+log_path.read_text()[-5000:])
                settled=all('probe_'+name in poses and abs(poses['probe_'+name][2]-expected)<.015 for name,(_,expected) in probes.items())
                robot_ok=not with_robot or ('vbmd' in poses and len(ranges)==len(expected_ranges) and 'robot_camera' in frames)
                if settled and len(frames)>=(3 if with_robot else 2) and robot_ok:break
                time.sleep(.25)
            assert settled, f'Contact probes failed: {poses}'
            assert len(frames)>=(3 if with_robot else 2), f'Missing camera frames: {list(frames)}; inspect {log_path}'
            if with_robot:
                assert set(ranges)==set(expected_ranges) and all(len(r)>0 for r in ranges.values()), ranges
                assert 'vbmd' in poses and abs(poses['vbmd'][2])<.025, poses.get('vbmd')
            camera_report={}
            for name,msg in frames.items():
                arr=np.frombuffer(msg.data,np.uint8).reshape(msg.height,msg.step)[:,:msg.width*3].reshape(msg.height,msg.width,3)
                assert float(arr.std())>12, f'Blank camera: {name}'
                Image.fromarray(arr).save(directory/(name+'.png'))
                camera_report[name]={'width':msg.width,'height':msg.height,'std':float(arr.std())}
            report={'physics_contact_probes':{name:{'expected_z':expected,'observed_xyz':poses['probe_'+name]} for name,(_,expected) in probes.items()},'rendered_cameras':camera_report,'engine':'Gazebo Sim 8.15.0','partition':os.environ['GZ_PARTITION']}
            if with_robot:report['robot']={'settled_xyz':poses['vbmd'],'sonar_rays':ranges,'actuator_commands_sent':False}
            return report
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGINT)
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true');parser.add_argument('--robot',action='store_true');args=parser.parse_args()
    report=validate_files()
    if args.live:report['live']=live_check(args.robot)
    target=ROOT/'validation'/('live_report.json' if args.live else 'file_report.json');target.parent.mkdir(exist_ok=True);target.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
