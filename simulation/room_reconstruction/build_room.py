#!/usr/bin/env python3
"""Build a photo-informed Gazebo room, portable OBJ, map and previews offline."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parent / 'ros2_ws/src/vbmd_description'
ASSET = ROOT / 'assets/captured_room'
PARTS = []
TEXTURES = {}
PI = math.pi


def el(parent, tag, text=None, **attrs):
    node = ET.SubElement(parent, tag, attrs)
    if text is not None:
        node.text = str(text)
    return node


def nums(values):
    return ' '.join(f'{v:.7g}' for v in values)


def write_xml(root, path):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)


def rotation(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])


def part(name, xyz, size, color, *, kind='box', rpy=(0, 0, 0), collision=True, visual=True, texture=None):
    record = dict(name=name, xyz=list(xyz), size=list(size), color=list(color),
                  kind=kind, rpy=list(rpy), collision=collision, visual=visual, texture=texture)
    PARTS.append(record)
    return record


PINK = (0.72, 0.39, 0.52)
WOOD = (0.43, 0.21, 0.07)
HONEY = (0.61, 0.34, 0.10)
DARK = (0.035, 0.035, 0.04)
CREAM = (0.88, 0.84, 0.70)
STEEL = (0.50, 0.54, 0.52)
BLUE = (0.24, 0.59, 0.72)


def photo(name):
    return np.array(ImageOps.exif_transpose(Image.open(ROOT/'source'/name)).convert('RGB'))


def crop_texture(name, filename, quad, size):
    """Perspective rectify a manually selected quadrilateral; coordinates normalized."""
    im = photo(filename)
    height, width = im.shape[:2]
    source = np.float32(quad) * [width, height]
    w, h = size
    dest = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    out = cv2.warpPerspective(im, cv2.getPerspectiveTransform(source.astype(np.float32), dest), size)
    target = ASSET/'materials/textures'/f'{name}.jpg'
    Image.fromarray(out).save(target, quality=91)
    TEXTURES[name] = dict(source=filename, quadrilateral_normalized=quad, output=str(target.relative_to(ROOT)))


def textures():
    crop_texture('wardrobe', 'IMG_20261213_122314.jpg',
                 [[.237,.080],[.650,.052],[.655,.632],[.271,.570]], (1024,1024))
    crop_texture('metal_cabinet', 'IMG_20261213_122314.jpg',
                 [[.684,.170],[.948,.187],[.917,.666],[.685,.612]], (640,1024))
    crop_texture('bed_drawers', 'IMG_20261213_122359.jpg',
                 [[.013,.435],[.991,.436],[.988,.699],[.017,.687]], (1024,300))
    crop_texture('bookcase', 'IMG_20261213_122332.jpg',
                 [[.125,.154],[.330,.166],[.333,.254],[.138,.246]], (512,256))
    crop_texture('curtain', 'IMG_20261213_122330.jpg',
                 [[.035,.012],[.364,.012],[.365,.378],[.035,.358]], (768,768))
    crop_texture('rug', 'IMG_20261213_122314.jpg',
                 [[.398,.602],[.796,.702],[.678,.992],[.224,.836]], (768,1024))
    crop_texture('floor_tile', 'IMG_20261213_122332.jpg',
                 [[.823,.565],[.907,.598],[.852,.684],[.768,.639]], (256,256))
    crop_texture('wood_grain', 'IMG_20261213_122359.jpg',
                 [[.395,.476],[.540,.476],[.540,.640],[.395,.640]], (256,256))


def decal(name, xyz, width, height, texture, rpy=(0, 0, 0)):
    return part(name, xyz, (width,height,0.001), (1,1,1), kind='quad', rpy=rpy, collision=False, texture=texture)


def geometry(cfg):
    room = cfg['room']; w, d, h, t = [room[k] for k in ('width','depth','height','wall_thickness')]
    o = cfg['objects']
    part('floor', (0,0,-.06), (w+2*t,d+2*t,.12), (.25,.29,.14))
    # A tiled image on the floor preserves texture cues without expensive collision triangles.
    part('floor_pattern', (0,0,.0005), (w,d,.001), (1,1,1), kind='quad', collision=False, texture='floor_tile')
    part('wall_west', (-w/2-t/2,0,h/2), (t,d,h), PINK)
    part('wall_east', (w/2+t/2,0,h/2), (t,d,h), PINK)
    part('wall_south', (0,-d/2-t/2,h/2), (w+2*t,t,h), PINK)
    door = o['door']; left, right = door['x']-door['width']/2, door['x']+door['width']/2
    part('wall_north_left', ((-w/2+left)/2,d/2+t/2,h/2), (left+w/2,t,h), PINK)
    part('wall_north_right', ((right+w/2)/2,d/2+t/2,h/2), (w/2-right,t,h), PINK)
    part('door_lintel', (door['x'],d/2+t/2,(h+door['height'])/2), (door['width'],t,h-door['height']), PINK)
    part('closed_door', (door['x'],d/2+.015,door['height']/2), (door['width'],.045,door['height']), WOOD, collision=door['closed'], visual=door['closed'])
    if door['closed']:
        for z in [.52,1.55]:
            part(f'door_panel_{z}', (door['x'],d/2-.012,z), (door['width']-.13,.02,.73), (.30,.14,.045), collision=False)
        part('door_handle', (right-.09,d/2-.06,1.02), (.09,.045,.025), STEEL, collision=False)
    part('ceiling_collision', (0,0,h+.04), (w+2*t,d+2*t,.08), CREAM, visual=False)
    for wall,xyz,size in [('w',(-w/2+.009,0,.075),(.018,d,.15)),('e',(w/2-.009,0,.075),(.018,d,.15)),('s',(0,-d/2+.009,.075),(w,.018,.15)),('n',(0,d/2-.009,.075),(w,.018,.15))]:
        part('skirting_'+wall,xyz,size,(.65,.65,.58),collision=False)
    # Window positions behind the cloth are unknown; the exterior walls remain solid.
    decal('west_curtains', (-w/2+.025,-.15,1.55), d-.38,2.30,'curtain',(PI/2,0,PI/2))
    decal('south_curtains', (.15,-d/2+.025,1.55), w-.55,2.30,'curtain',(PI/2,0,PI))
    for x in [-w/2+.045]:
        part('curtain_rod_west',(x,0,h-.10),(.025,d-.12,.025),STEEL,collision=False)
    part('curtain_rod_south',(0,-d/2+.045,h-.10),(w-.15,.025,.025),STEEL,collision=False)
    rug=o['rug'];x,y=rug['xy'];sx,sy,sz=rug['size']
    decal('central_rug',(x,y,.002),sx,sy,'rug')
    bed=o['bed'];x,y=bed['xy'];sx,sy,sz=bed['size']
    part('bed_base',(x,y,sz/2),(sx,sy,sz),HONEY)
    part('bed_mattress',(x,y,sz+.07),(sx-.045,sy-.045,.14),BLUE)
    part('bed_headboard',(x,y-sy/2+.02,.61),(sx+.05,.09,1.02),WOOD)
    part('bed_headboard_top',(x,y-sy/2-.005,1.13),(sx+.08,.08,.055),HONEY,collision=False)
    for xx in np.linspace(x-sx/2+.10,x+sx/2-.10,7):
        part(f'headboard_spindle_{xx:.3f}',(xx,y-sy/2-.035,.88),(.035,.035,.40),HONEY,collision=False)
    part('bed_pillow',(x,y-.65,sz+.19),(sx*.73,.34,.17),(.78,.78,.65),collision=False)
    part('folded_yellow_blanket',(x,y-.78,sz+.29),(sx*.78,.18,.10),(.77,.56,.12),collision=False)
    part('bed_clothing',(x+.18,y-.15,sz+.19),(.39,.35,.12),(.10,.13,.08),collision=False)
    decal('bed_storage_front',(x+sx/2+.002,y,.25),sy-.04,.35,'bed_drawers',(PI/2,0,PI/2))
    desk=o['desk'];x,y=desk['xy'];sx,sy,sz=desk['size']
    part('desk_top',(x,y,sz-.025),(sx,sy,.05),HONEY)
    for dx in [-sx/2+.07,sx/2-.07]:
        for dy in [-sy/2+.06,sy/2-.06]:
            part(f'desk_leg_{dx}_{dy}',(x+dx,y+dy,(sz-.05)/2),(.065,.065,sz-.05),WOOD)
    part('desk_drawer_pedestal',(x+sx/2-.19,y,.43),(.34,sy-.045,.54),WOOD)
    part('desk_back_apron',(x,y+sy/2-.04,.49),(sx-.08,.04,.43),WOOD)
    for z in [.26,.44,.62]:
        part('desk_drawer_'+str(z),(x+sx/2-.19,y-sy/2-.003,z),(.30,.02,.15),HONEY,collision=False)
        part('desk_drawer_handle_'+str(z),(x+sx/2-.19,y-sy/2-.025,z),(.09,.025,.017),DARK,collision=False)
    part('monitor_base',(x-.22,y+.02,sz+.018),(.28,.17,.035),DARK,collision=False)
    part('monitor_stand',(x-.22,y+.07,sz+.16),(.035,.035,.28),STEEL,collision=False)
    part('monitor_frame',(x-.22,y+.085,sz+.36),(.62,.045,.37),DARK,collision=False)
    part('monitor_screen',(x-.22,y+.060,sz+.36),(.585,.002,.332),(.075,.06,.20),collision=False)
    part('keyboard',(x-.20,y-.19,sz+.018),(.43,.13,.025),DARK,collision=False)
    part('laptop_base',(x+.42,y-.04,sz+.012),(.29,.23,.022),STEEL,collision=False)
    part('laptop_screen',(x+.42,y+.06,sz+.12),(.29,.023,.21),DARK,collision=False)
    # Screen lines provide small visual features without exposing the source screen's text.
    for i in range(12):
        part(f'monitor_line_{i}',(x-.35+(i%3)*.015,y+.057,sz+.49-i*.022),(.16+(i%4)*.055,.001,.004),(.42,.32,.54),collision=False)
    bc=o['bookcase'];x,y=bc['xy'];sx,sy,sz=bc['size']
    part('bookcase',(x,y,sz/2),(sx,sy,sz),WOOD)
    decal('bookcase_front',(x,y-sy/2-.002,sz-.21),sx-.045,.32,'bookcase',(PI/2,0,0))
    part('bookcase_lower_cabinet',(x,y-sy/2-.005,.23),(sx-.04,.02,.42),HONEY,collision=False)
    for i in range(12):
        bh=.16+(i%4)*.025
        part('shelf_book_'+str(i),(x-sx/2+.06+i*.047,y-sy/2-.012,.52+bh/2),(.033,.025,bh),[(.25,.37,.40),(.60,.50,.33),(.32,.25,.20)][i%3],collision=False)
    for i in range(5):
        part(f'book_stack_{i}',(x-.12+(i%2)*.26,y,sz+.025+i*.028),(.28,.24,.026),(.63+i*.025,.62,.53),collision=False)
    chair=o['chair'];x,y=chair['xy'];yaw=chair['yaw']
    part('chair_pedestal',(x,y,.21),(.065,.065,.34),STEEL,kind='cylinder')
    part('chair_seat',(x,y,.48),(.48,.45,.09),DARK,rpy=(0,0,yaw))
    part('chair_back',(x-.03,y-.23,.79),(.44,.09,.62),DARK,rpy=(0,-.10,yaw))
    for side in [-1,1]:
        part('chair_arm_'+str(side),(x+side*.275,y,.64),(.055,.33,.055),(.48,.47,.42))
        part('chair_arm_support_'+str(side),(x+side*.25,y-.10,.55),(.035,.035,.20),STEEL)
    for i in range(5):
        a=2*PI*i/5
        part('chair_spoke_'+str(i),(x+.15*math.cos(a),y+.15*math.sin(a),.065),(.33,.035,.035),STEEL,rpy=(0,0,a))
        part('chair_caster_'+str(i),(x+.30*math.cos(a),y+.30*math.sin(a),.036),(.065,.065,.07),DARK,kind='cylinder')
    heater=o['heater'];x,y=heater['xy'];sx,sy,sz=heater['size']
    part('heater_unpowered',(x,y,sz/2),(sx,sy,sz),(.43,.40,.32))
    part('heater_grille',(x,y-sy/2-.003,sz/2),(.19,.008,.32),(.20,.15,.09),collision=False)
    for key,color in [('wooden_wardrobe',HONEY),('metal_cabinet',STEEL)]:
        item=o[key];x,y=item['xy'];sx,sy,sz=item['size']
        base=.09 if key=='metal_cabinet' else .035
        part(key,(x,y,(sz+base)/2),(sx,sy,sz-base),color)
        decal(key+'_front',(x-sx/2-.002,y,(sz+base)/2),sy,sz-base,'wardrobe' if key=='wooden_wardrobe' else 'metal_cabinet',(PI/2,0,-PI/2))
        if key=='metal_cabinet':
            for dy in [-sy/2+.07,sy/2-.07]:
                for dx in [-sx/2+.06,sx/2-.06]:
                    part(f'cabinet_foot_{dx}_{dy}',(x+dx,y+dy,base/2),(.04,.04,base),STEEL)
        for i in range(2):
            part(key+'_top_bedding_'+str(i),(x,y,sz+.07+i*.10),(sx-.02,sy*.89,.12),(.72-i*.13,.64-i*.17,.61-i*.13),collision=False)
    for key in ['bag','bedside','window_bench']:
        item=o[key];x,y=item['xy'];sx,sy,sz=item['size']
        part(key,(x,y,sz/2),(sx,sy,sz),DARK if key=='bag' else HONEY)
        if key=='bedside':
            for z in [.19,.43]:
                part('bedside_drawer_'+str(z),(x,y+sy/2+.008,z),(sx-.05,.02,.20),WOOD,collision=False)
                part('bedside_knob_'+str(z),(x,y+sy/2+.025,z),(.025,.03,.025),STEEL,collision=False)
        if key=='window_bench':
            for i in range(3):
                part('bench_books_'+str(i),(x+.22,y,sz+.018+i*.035),(.28,.20,.03),(.68,.62-i*.10,.43),collision=False)
    # Fan stands beside the wardrobe, matching the close-up near the door.
    x,y=1.42,1.59
    part('floor_fan_base',(x,y,.035),(.24,.20,.07),(.59,.72,.70))
    part('floor_fan_stand',(x,y,.18),(.05,.05,.25),STEEL)
    part('floor_fan_head',(x,y-.015,.32),(.25,.25,.10),(.40,.68,.70),kind='cylinder',rpy=(PI/2,0,0))


def make_geometry(parent, item):
    g=el(parent,'geometry');sx,sy,sz=item['size']
    if item['kind']=='quad':
        m=el(g,'mesh');el(m,'uri','meshes/'+item['texture']+'_quad.obj');el(m,'scale',nums([sx,sy,1]))
    elif item['kind']=='cylinder':
        c=el(g,'cylinder');el(c,'radius',sx/2);el(c,'length',sz)
    else:
        el(el(g,'box'),'size',nums(item['size']))


def make_model(cfg):
    root=ET.Element('sdf',version='1.9');model=el(root,'model',name=cfg['name']);el(model,'static','true')
    link=el(model,'link',name='room')
    for item in PARTS:
        pose=nums(item['xyz']+item['rpy'])
        if item['collision']:
            c=el(link,'collision',name=item['name']+'_collision');el(c,'pose',pose);make_geometry(c,item)
            surface=el(c,'surface');fric=el(el(surface,'friction'),'ode');el(fric,'mu',.8);el(fric,'mu2',.8)
        if item['visual']:
            v=el(link,'visual',name=item['name']);el(v,'pose',pose);make_geometry(v,item)
            mat=el(v,'material');el(mat,'ambient',nums([*item['color'],1]));el(mat,'diffuse',nums([*item['color'],1]));el(mat,'specular','0.05 0.05 0.05 1')
            if item['texture']:
                metal=el(el(mat,'pbr'),'metal');el(metal,'albedo_map','model://captured_room/materials/textures/'+item['texture']+'.jpg');el(metal,'roughness',.86);el(metal,'metalness',0)
    write_xml(root,ASSET/'model.sdf')
    conf=ET.Element('model');el(conf,'name','Captured room (estimated scale)');el(conf,'version','1.0');el(conf,'sdf','model.sdf',version='1.9')
    author=el(conf,'author');el(author,'name','VBMD');el(conf,'description',cfg['method'])
    write_xml(conf,ASSET/'model.config')


def write_quad(cfg):
    # A horizontal quad with CCW normals and UVs; the floor repeats its photo tile.
    (ASSET/'meshes/unit_quad.dae').write_text('''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><created>2026-12-13T00:00:00Z</created><modified>2026-12-13T00:00:00Z</modified><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
<library_geometries><geometry id="quad" name="quad"><mesh>
<source id="positions"><float_array id="positions-array" count="12">-.5 -.5 0 .5 -.5 0 .5 .5 0 -.5 .5 0</float_array><technique_common><accessor source="#positions-array" count="4" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
<source id="uv"><float_array id="uv-array" count="8">0 0 1 0 1 1 0 1</float_array><technique_common><accessor source="#uv-array" count="4" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
<vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices><triangles count="2"><input semantic="VERTEX" source="#vertices" offset="0"/><input semantic="TEXCOORD" source="#uv" offset="1" set="0"/><p>0 0 1 1 2 2 0 0 2 2 3 3</p></triangles>
</mesh></geometry></library_geometries><library_visual_scenes><visual_scene id="Scene"><node id="quad-node"><instance_geometry url="#quad"/></node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#Scene"/></scene></COLLADA>''')
    source=(ASSET/'meshes/unit_quad.dae').read_text()
    u,v=cfg['room']['width']/.30,cfg['room']['depth']/.30
    source=source.replace('0 0 1 0 1 1 0 1</float_array>',f'0 0 {u} 0 {u} {v} 0 {v}</float_array>')
    (ASSET/'meshes/floor_quad.dae').write_text(source)
    for image in (ASSET/'materials/textures').glob('*.jpg'):
        name=image.stem;u,v=(cfg['room']['width']/.30,cfg['room']['depth']/.30) if name=='floor_tile' else (1,1)
        obj=f'''mtllib {name}_quad.mtl
o textured_quad
v -0.5 -0.5 0
v 0.5 -0.5 0
v 0.5 0.5 0
v -0.5 0.5 0
vt 0 0
vt {u} 0
vt {u} {v}
vt 0 {v}
vn 0 0 1
usemtl photo_surface
f 1/1/1 2/2/1 3/3/1
f 1/1/1 3/3/1 4/4/1
'''
        (ASSET/'meshes'/f'{name}_quad.obj').write_text(obj)
        (ASSET/'meshes'/f'{name}_quad.mtl').write_text(f'newmtl photo_surface\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 2\nmap_Kd ../materials/textures/{name}.jpg\n')


def resolve_robot():
    robot=copy.deepcopy(ET.parse(PACKAGE/'models/vbmd.sdf').getroot().find('model'))
    for uri in robot.findall('.//mesh/uri'):
        prefix='model://vbmd_description/'
        if uri.text.startswith(prefix):
            source=PACKAGE/uri.text[len(prefix):]
            uri.text=str(source.resolve())
    return robot


def make_world(cfg, robot=False):
    root=ET.Element('sdf',version='1.9');w=el(root,'world',name='captured_room')
    el(w,'gravity','0 0 -9.81');el(w,'magnetic_field','0 2.15e-5 -4.27e-5')
    phys=el(w,'physics',name='room_physics',type='ignored');el(phys,'max_step_size',.001);el(phys,'real_time_factor',1)
    for filename,name in [('physics','Physics'),('user-commands','UserCommands'),('scene-broadcaster','SceneBroadcaster'),('sensors','Sensors'),('imu','Imu'),('magnetometer','Magnetometer')]:
        p=el(w,'plugin',filename='gz-sim-'+filename+'-system',name='gz::sim::systems::'+name)
        if name=='Sensors':el(p,'render_engine','ogre2')
        if name=='Magnetometer':el(p,'use_units_gauss','false');el(p,'use_earth_frame_ned','false')
    scene=el(w,'scene');el(scene,'ambient','.65 .65 .65 1');el(scene,'background','.17 .20 .25 1');el(scene,'shadows','true')
    for name,xyz,direction,intensity in [('ceiling_light',[0,0,2.65],[0,0,-1],.75),('window_light',[-1.6,-1.3,2.3],[.6,.3,-.5],.45)]:
        light=el(w,'light',name=name,type='directional');el(light,'pose',nums(xyz+[0,0,0]));el(light,'direction',nums(direction));el(light,'diffuse',nums([intensity]*3+[1]));el(light,'specular','.08 .08 .08 1');el(light,'cast_shadows','true')
    inc=el(w,'include');el(inc,'uri','model://captured_room')
    if robot:
        rb=resolve_robot();pose=rb.find('pose')
        if pose is None:pose=el(rb,'pose')
        pose.text=nums(cfg['spawn']['xyz']+[0,0,cfg['spawn']['yaw']]);w.append(rb)
    gui=el(w,'gui',fullscreen='false');view=el(gui,'plugin',filename='MinimalScene',name='3D View')
    el(view,'engine','ogre2');el(view,'scene','scene');el(view,'camera_pose','-0.05 -0.20 7 0 1.48 1.57')
    for filename,name in [('GzSceneManager','Scene Manager'),('InteractiveViewControl','View Control'),('EntityContextMenuPlugin','Context Menu'),('WorldControl','World Control'),('WorldStats','World Stats')]:el(gui,'plugin',filename=filename,name=name)
    target=ROOT/'worlds'/('captured_room_vbmd.sdf' if robot else 'captured_room.sdf');write_xml(root,target)


def vertices_faces(item):
    sx,sy,sz=item['size']
    if item['kind']=='quad':
        v=np.array([[-sx/2,-sy/2,0],[sx/2,-sy/2,0],[sx/2,sy/2,0],[-sx/2,sy/2,0]])
        faces=[[0,1,2,3]]
    elif item['kind']=='cylinder':
        n=16;v=np.array([[sx/2*math.cos(2*PI*i/n),sx/2*math.sin(2*PI*i/n),z] for z in [-sz/2,sz/2] for i in range(n)])
        faces=[list(range(n-1,-1,-1)),list(range(n,2*n))]+[[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
    else:
        v=np.array([[-sx/2,-sy/2,-sz/2],[sx/2,-sy/2,-sz/2],[sx/2,sy/2,-sz/2],[-sx/2,sy/2,-sz/2],[-sx/2,-sy/2,sz/2],[sx/2,-sy/2,sz/2],[sx/2,sy/2,sz/2],[-sx/2,sy/2,sz/2]])
        faces=[[3,2,1,0],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]]
    return v@rotation(item['rpy']).T+item['xyz'],faces


def export_obj():
    lines=['# Photo-informed room; metres, Z up. Estimated scale.','mtllib captured_room.mtl'];mats=[];offset=1
    for i,item in enumerate(PARTS):
        if not item['visual']:continue
        v,faces=vertices_faces(item);material='material_'+str(i)
        lines+=['o '+item['name'],'usemtl '+material]+['v '+nums(x) for x in v]
        mats+=['newmtl '+material,'Kd '+nums(item['color']),'Ka 0.15 0.15 0.15','d 1']
        if item['texture']:
            mats+=['map_Kd ../assets/captured_room/materials/textures/'+item['texture']+'.jpg']
            # Texture coords use a separate index space shared by every quad.
            uv_offset=5 if item['name']=='floor_pattern' else 1
            lines += ['f '+' '.join(f'{offset+j}/{j+uv_offset}' for j in face) for face in faces]
        else:lines+=['f '+' '.join(str(offset+j) for j in face) for face in faces]
        offset+=len(v)
    floor=next(p for p in PARTS if p['name']=='floor_pattern');u,v=floor['size'][0]/.3,floor['size'][1]/.3
    lines[2:2]=['vt 0 0','vt 1 0','vt 1 1','vt 0 1','vt 0 0',f'vt {u} 0',f'vt {u} {v}',f'vt 0 {v}']
    (ROOT/'exports/captured_room.obj').write_text('\n'.join(lines)+'\n')
    (ROOT/'exports/captured_room.mtl').write_text('\n'.join(mats)+'\n')


def occupancy(cfg):
    """Conservative projected collision map for this robot's height band."""
    w,d=cfg['room']['width'],cfg['room']['depth'];res=cfg['navigation']['resolution'];pad=.20
    nx,ny=math.ceil((w+2*pad)/res),math.ceil((d+2*pad)/res)
    ox,oy=-nx*res/2,-ny*res/2
    xx,yy=np.meshgrid(ox+(np.arange(nx)+.5)*res,oy+(np.arange(ny)+.5)*res)
    mask=(abs(xx)>=w/2)|(abs(yy)>=d/2)
    low,high=cfg['navigation']['collision_height_band']
    for item in PARTS:
        if not item['collision'] or item['name'] in ['floor','ceiling_collision']:continue
        verts,_=vertices_faces(item)
        if verts[:,2].max()<=low or verts[:,2].min()>=high:continue
        # Project all vertices. This is conservative for inclined furniture.
        hull=cv2.convexHull(verts[:,:2].astype(np.float32))[:,0,:]
        poly=np.round((hull-[ox,oy])/res-.5).astype(np.int32)
        layer=np.zeros((ny,nx),np.uint8);cv2.fillConvexPoly(layer,poly,1);mask|=layer.astype(bool)
    image=np.flipud(np.where(mask,0,254).astype(np.uint8))
    Image.fromarray(image).save(ROOT/'maps/room.pgm')
    (ROOT/'maps/room.yaml').write_text(f'image: room.pgm\nmode: trinary\nresolution: {res}\norigin: [{ox}, {oy}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    dist=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)*res
    # Largest connected region after inflating obstacles by a full robot radius.
    safe=(dist>=cfg['navigation']['robot_radius']).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(safe)
    spawn=cfg['spawn'];sx,sy,_=spawn['xyz'];ix,iy=int((sx-ox)/res),int((sy-oy)/res)
    assert 0<=ix<nx and 0<=iy<ny and dist[iy,ix]>=spawn['clearance_radius'], f'Spawn obstructed: {dist[iy,ix]} m'
    component=labels[iy,ix];assert component>0
    candidates=[]
    for ry in range(0,ny,12):
        for rx in range(0,nx,12):
            if labels[ry,rx]==component and dist[ry,rx]>=spawn['clearance_radius']:
                candidates.append({'x':round(float(xx[ry,rx]),3),'y':round(float(yy[ry,rx]),3),'yaw':0.0})
    (ROOT/'maps/training_spawns.json').write_text(json.dumps({'description':'Estimated free poses in the connected robot-inflated region. Recheck after layout edits; not all are valid goals for every robot.','robot_radius_m':cfg['navigation']['robot_radius'],'spawns':candidates},indent=2))
    return {'origin':[ox,oy],'resolution':res,'pixels':[nx,ny],'spawn_clearance_m':float(dist[iy,ix]),'connected_free_area_m2':float(stats[component,cv2.CC_STAT_AREA]*res**2),'candidate_spawns':len(candidates),'occupied_pixels':int(mask.sum())}


def previews(cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    w,d,h=[cfg['room'][k] for k in ['width','depth','height']]
    render_preview(cfg)
    fig,ax=plt.subplots(figsize=(10,10),facecolor='#f4f1eb')
    ax.set_aspect('equal');ax.set_xlim(-w/2-.15,w/2+.15);ax.set_ylim(-d/2-.15,d/2+.15)
    ax.add_patch(Rectangle((-w/2,-d/2),w,d,facecolor='#d3d0b5',edgecolor='#9d667b',lw=10))
    colors={'bed':'#78baca','desk':'#b27c42','bookcase':'#8e4e28','wooden_wardrobe':'#a56c29','metal_cabinet':'#a3b0ad','heater':'#666052','bag':'#303b36','bedside':'#a96e31','window_bench':'#bb915d','rug':'#ac4547'}
    for name,item in cfg['objects'].items():
        if name not in colors:continue
        x,y=item['xy'];sx,sy,_=item['size'];ax.add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,facecolor=colors[name],edgecolor='white',alpha=.9,zorder=1 if name=='rug' else 3))
        ax.text(x,y,name.replace('_','\n'),ha='center',va='center',fontsize=8,zorder=4)
    x,y=cfg['objects']['chair']['xy'];ax.add_patch(Circle((x,y),.33,color='#35373b',zorder=4));ax.text(x,y,'Chair',color='white',ha='center',zorder=5)
    x,y,_=cfg['spawn']['xyz'];ax.add_patch(Circle((x,y),cfg['navigation']['robot_radius'],fill=False,edgecolor='#21a680',lw=2,zorder=6));ax.plot(x,y,'o',color='#21a680',zorder=6);ax.text(x,y-.27,'Robot spawn',ha='center',fontsize=9,zorder=6)
    door=cfg['objects']['door'];ax.plot([door['x']-door['width']/2,door['x']+door['width']/2],[d/2,d/2],color='#4b2e1e',lw=9);ax.text(door['x'],d/2-.15,'Closed door',ha='center',fontsize=8)
    ax.set_title(f'Estimated room layout · {w:g} × {d:g} m\nDesk wall at top · all dimensions editable');ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');ax.grid(alpha=.18)
    fig.tight_layout();fig.savefig(ROOT/'floorplan.png',dpi=160);plt.close(fig)


def render_preview(cfg):
    """Small orthographic triangle renderer with a depth buffer and photo UVs."""
    from PIL import ImageDraw, ImageFont
    width,height=1400,1250
    pixels=np.full((height,width,3),[239,236,230],np.uint8);depth=np.full((height,width),np.inf)
    eye=np.array([-6.,-7.,7.]);target=np.array([0.,0.,1.1]);forward=target-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward)
    transform=np.stack([right,up,forward]);scale=210
    excluded={'wall_west','wall_south','west_curtains','south_curtains','curtain_rod_west','curtain_rod_south','skirting_w','skirting_s'}
    light=np.array([-.5,-.3,1.]);light/=np.linalg.norm(light)
    cache={}
    for item in PARTS:
        if not item['visual'] or item['name'] in excluded:continue
        verts,faces=vertices_faces(item);camera=(verts-target)@transform.T
        screen=np.stack([width/2+camera[:,0]*scale,height/2+80-camera[:,1]*scale,camera[:,2]],axis=1)
        uv=np.array([[0,0],[1,0],[1,1],[0,1]],float)
        if item['name']=='floor_pattern':uv*=np.array([cfg['room']['width']/.3,cfg['room']['depth']/.3])
        texture=None
        if item['texture']:
            if item['texture'] not in cache:cache[item['texture']]=np.array(Image.open(ASSET/'materials/textures'/f"{item['texture']}.jpg"))
            texture=cache[item['texture']]
        for face in faces:
            normal=np.cross(verts[face[1]]-verts[face[0]],verts[face[2]]-verts[face[0]])
            normal/=max(np.linalg.norm(normal),1e-9)
            shade=.64+.36*max(0,float(normal@light))
            for i in range(1,len(face)-1):
                ids=[face[0],face[i],face[i+1]];a,b,c=screen[ids]
                xmin=max(0,int(min(a[0],b[0],c[0])));xmax=min(width-1,int(max(a[0],b[0],c[0]))+1)
                ymin=max(0,int(min(a[1],b[1],c[1])));ymax=min(height-1,int(max(a[1],b[1],c[1]))+1)
                if xmax<xmin or ymax<ymin:continue
                den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
                if abs(den)<1e-8:continue
                yy,xx=np.mgrid[ymin:ymax+1,xmin:xmax+1];px,py=xx+.5,yy+.5
                wa=((b[1]-c[1])*(px-c[0])+(c[0]-b[0])*(py-c[1]))/den
                wb=((c[1]-a[1])*(px-c[0])+(a[0]-c[0])*(py-c[1]))/den;wc=1-wa-wb
                zz=wa*a[2]+wb*b[2]+wc*c[2]
                block=depth[ymin:ymax+1,xmin:xmax+1];mask=(wa>=0)&(wb>=0)&(wc>=0)&(zz<block)
                if not mask.any():continue
                out=pixels[ymin:ymax+1,xmin:xmax+1]
                if texture is not None:
                    uvs=wa[mask,None]*uv[ids[0]]+wb[mask,None]*uv[ids[1]]+wc[mask,None]*uv[ids[2]]
                    tx=np.clip(((uvs[:,0]%1)*(texture.shape[1]-1)).astype(int),0,texture.shape[1]-1)
                    ty=np.clip(((1-uvs[:,1]%1)*(texture.shape[0]-1)).astype(int),0,texture.shape[0]-1)
                    out[mask]=(texture[ty,tx]*shade).astype(np.uint8)
                else:out[mask]=np.array(item['color'])*255*shade
                block[mask]=zz[mask]
    im=Image.fromarray(pixels);draw=ImageDraw.Draw(im)
    font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(font_path,27) if Path(font_path).exists() else ImageFont.load_default()
    draw.text((55,35),'Your room · Gazebo simulation model',font=font,fill='#3d3d38')
    draw.text((55,78),'Estimated scale · near walls and ceiling hidden for this view',font=font,fill='#66665f')
    im.save(ROOT/'preview_3d.png')


def portable_zip():
    with ZipFile(ROOT/'captured_room_gazebo.zip','w',ZIP_DEFLATED) as z:
        for path in sorted((ROOT/'assets').rglob('*')):
            if path.is_file():z.write(path,'captured_room_package/'+str(path.relative_to(ROOT)))
        for folder in ['exports','maps']:
            for path in sorted((ROOT/folder).glob('*')):
                if path.is_file():z.write(path,'captured_room_package/'+str(path.relative_to(ROOT)))
        for name in ['layout.json','README.md','floorplan.png','preview_3d.png','build_room.py','run_room.sh','validate_room.py','build_report.json','parts.json','validation/live_report.json','validation/room_view.png','validation/overhead.png','validation/robot_camera.png']:
            path=ROOT/name
            if path.exists():z.write(path,'captured_room_package/'+name)
        path=ROOT/'worlds/captured_room.sdf';z.write(path,'captured_room_package/worlds/captured_room.sdf')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--layout',type=Path,default=ROOT/'layout.json');parser.add_argument('--reuse-textures',action='store_true');args=parser.parse_args()
    cfg=json.loads(args.layout.read_text());PARTS.clear()
    for sub in ['assets/captured_room/meshes','assets/captured_room/materials/textures','worlds','maps','exports','validation']:(ROOT/sub).mkdir(parents=True,exist_ok=True)
    if not args.reuse_textures:textures()
    elif (ROOT/'build_report.json').exists():TEXTURES.update(json.loads((ROOT/'build_report.json').read_text()).get('textures',{}))
    write_quad(cfg);geometry(cfg);make_model(cfg);make_world(cfg)
    if (PACKAGE/'models/vbmd.sdf').exists():make_world(cfg,robot=True)
    export_obj();metrics=occupancy(cfg);previews(cfg)
    (ROOT/'parts.json').write_text(json.dumps(PARTS,indent=2))
    provenance={**metrics,'scale_status':cfg['scale_status'],'method':cfg['method'],'visuals':sum(p['visual'] for p in PARTS),'collisions':sum(p['collision'] for p in PARTS),'textures':TEXTURES,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'source').glob('*')) if p.is_file()}}
    (ROOT/'build_report.json').write_text(json.dumps(provenance,indent=2));portable_zip()
    print(json.dumps({k:v for k,v in provenance.items() if k not in ['textures','source_sha256']},indent=2))


if __name__=='__main__':main()
