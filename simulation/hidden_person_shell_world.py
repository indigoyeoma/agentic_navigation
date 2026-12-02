"""Add a static person/occluder for a bounded moving-camera research trial.

This helper writes scene geometry only. It does not synthesize images or
detections, choose a viewpoint, or move the vehicle. The visibility statements
are geometry proxies for two specified camera poses, not detector outcomes.
"""
from copy import deepcopy
import hashlib
from itertools import product
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET


PROJECT=Path(__file__).resolve().parents[1]
SOURCE_WORLD=PROJECT/'rea_super_sim/worlds/person_rigid.sdf'
ASSET_PATH=PROJECT/'reference/gazebo_models_person/person_standing/meshes/standing.dae'
ASSET_COMMIT='8163eb4b5e7e21985c6591d1c0bfb56468c0093f'
PERSON_POSITION=(3.5,0.,0.)
WALL_LOWER=(1.1,-.9,0.)
WALL_UPPER=(1.2,.06,2.2)
WALL_NAME='shell_occlusion_wall'
PERSON_NAME='shell_person'
SQUARE_BLOCK_LOWER=(1.65,-2.5,0.)
SQUARE_BLOCK_UPPER=(4.15,2.5,2.2)
SQUARE_PERSON_POSITION=(5.5,0.,0.)
COLLIDER_SIZE=(1.,1.,2.2)
COLLIDER_CENTER=(0.,0.,1.)
CAMERA_OFFSET=(.35,0.,.05)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text(values):
    return ' '.join(repr(float(v)) for v in values)


def segment_intersects_box(start,end,lower=WALL_LOWER,upper=WALL_UPPER):
    """Closed geometric segment/AABB test; touching counts as occlusion."""
    if (any(len(p)!=3 for p in (start,end,lower,upper)) or
            not all(type(v) in (int,float) and math.isfinite(v) for p in (start,end,lower,upper) for v in p)
            or any(a>=b for a,b in zip(lower,upper))):
        raise ValueError('invalid visibility segment or box')
    first,last=0.,1.
    for a,b,lo,hi in zip(start,end,lower,upper):
        delta=b-a
        if delta==0:
            if not lo<=a<=hi: return False
            continue
        near,far=sorted(((lo-a)/delta,(hi-a)/delta))
        first,last=max(first,near),min(last,far)
        if first>last: return False
    return True


def _asset_bounds(asset):
    """Bound every position vertex of this local, identity-node COLLADA asset."""
    root=ET.parse(asset).getroot(); ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}
    unit=root.find('c:asset/c:unit',ns); up=root.findtext('c:asset/c:up_axis',namespaces=ns)
    if unit is None or unit.get('meter')!='1' or up!='Z_UP':
        raise ValueError('person asset requires metre units and Z-up axes')
    identity=[1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.]
    for node in root.findall('.//c:node',ns):
        if node.find('c:instance_geometry',ns) is not None:
            matrices=node.findall('c:matrix',ns)
            if (len(matrices)!=1 or list(map(float,matrices[0].text.split()))!=identity
                    or any(node.find('c:'+name,ns) is not None for name in ('scale','translate','rotate'))):
                raise ValueError('unsupported person geometry-node transform')
    vertices=[]
    for source in root.findall('.//c:source',ns):
        if not source.get('id','').endswith('-positions'): continue
        values=list(map(float,source.find('c:float_array',ns).text.split()))
        if len(values)%3 or any(not math.isfinite(v) or abs(v)>5 for v in values):
            raise ValueError('invalid or excessive person vertices')
        vertices.extend(zip(values[0::3],values[1::3],values[2::3]))
    if not vertices: raise ValueError('person asset has no supported position vertices')
    # The old world composes model yaw +pi/2 and visual yaw -pi/2, leaving
    # roll .04 and translation z=.02. Keep that same net visual orientation
    # on a model with zero rotation, which the static collision parser supports.
    co,si=math.cos(.04),math.sin(.04)
    transformed=[(x,co*y-si*z,.02+si*y+co*z) for x,y,z in vertices]
    lo=tuple(min(v[a] for v in transformed) for a in range(3))
    hi=tuple(max(v[a] for v in transformed) for a in range(3))
    collider_lo=tuple(c-s/2 for c,s in zip(COLLIDER_CENTER,COLLIDER_SIZE))
    collider_hi=tuple(c+s/2 for c,s in zip(COLLIDER_CENTER,COLLIDER_SIZE))
    if not all(a<b and l<a and b<h for a,b,l,h in zip(lo,hi,collider_lo,collider_hi)):
        raise ValueError('person visual vertices exceed the conservative collision box')
    textures=[]
    for image in root.findall('.//c:library_images/c:image',ns):
        relative=image.findtext('c:init_from',namespaces=ns)
        path=(asset.parent/relative).resolve()
        if asset.parent.parent not in path.parents or not path.is_file():
            raise ValueError('person texture is absent or outside its local asset')
        textures.append(dict(path=str(path),sha256=_sha(path)))
    return lo,hi,textures


def _add_box(parent,name,lower,upper,*,visual=True):
    model=ET.SubElement(parent,'model',name=name)
    ET.SubElement(model,'static').text='true'
    center=tuple((a+b)/2 for a,b in zip(lower,upper))
    ET.SubElement(model,'pose').text=_text((*center,0.,0.,0.))
    link=ET.SubElement(model,'link',name='body')
    for kind in ('collision','visual') if visual else ('collision',):
        element=ET.SubElement(link,kind,name=kind)
        box=ET.SubElement(ET.SubElement(element,'geometry'),'box')
        ET.SubElement(box,'size').text=_text(tuple(b-a for a,b in zip(lower,upper)))
        if kind=='visual':
            material=ET.SubElement(element,'material')
            ET.SubElement(material,'ambient').text='.25 .25 .25 1'
            ET.SubElement(material,'diffuse').text='.35 .35 .35 1'
    return model


def add_person_occlusion(world_path, *, square_block=False, green_walls=False):
    """Append the fixed static fixture and return provenance/geometry metadata.

    The existing vehicle and sensors remain in the same world. Mesh URIs are
    absolute file URIs; callers do not need to change a watchdog's environment.
    World replacement occurs only after the strict static SDF parser accepts
    the complete result. No planner/YOLO/model input receives target truth here.
    """
    from rea_super_eval.scene import parse_scene
    if type(square_block) is not bool:
        raise ValueError('square_block must be boolean')
    if type(green_walls) is not bool or green_walls and not square_block:
        raise ValueError('green_walls requires the square-block fixture')
    path=Path(world_path).resolve()
    try:
        original_hash=_sha(path); parse_scene(path)
        tree=ET.parse(path); world=tree.find('world')
        if world is None: raise ValueError('expected one supported SDF world')
        names=[m.get('name') for m in world.findall('model')]
        if names.count('provisional_hexarotor')!=1 or any(n in names for n in (WALL_NAME,PERSON_NAME)):
            raise ValueError('fixture requires one provisional vehicle and unused scene names')
        vehicle=world.find("model[@name='provisional_hexarotor']")
        vehicle_pose=tuple(map(float,vehicle.findtext('pose','0 0 0 0 0 0').split()))
        if len(vehicle_pose)!=6 or not all(math.isfinite(v) for v in vehicle_pose):
            raise ValueError('fixture visibility assumptions require a finite vehicle pose')
        if square_block:
            # One block occluder is the task obstacle. Remove the distant
            # doorway walls/red target rather than showing multiple black walls.
            for model in list(world.findall('model')):
                if model.get('name') in ('wall_left','wall_right','target'):
                    world.remove(model)
        arena=None
        if green_walls:
            from research_green_arena import add_green_arena
            arena=add_green_arena(world)
        camera=world.find("model[@name='provisional_hexarotor']/link[@name='base_link']/sensor[@name='front_camera']")
        if camera is None or tuple(map(float,camera.findtext('pose','0 0 0 0 0 0').split()))!=(*CAMERA_OFFSET,0.,0.,0.):
            raise ValueError('fixture visibility assumptions require the original front-camera mount')
        asset=ASSET_PATH.resolve(strict=True)
        local_lo,local_hi,textures=_asset_bounds(asset)
        source=ET.parse(SOURCE_WORLD)
        person_source=source.find("world/model[@name='person']")
        visual=deepcopy(person_source.find("link[@name='body']/visual[@name='person_visual']"))
        if visual is None: raise ValueError('canonical person visual is absent')
        wall_lower,wall_upper=(SQUARE_BLOCK_LOWER,SQUARE_BLOCK_UPPER) if square_block else (WALL_LOWER,WALL_UPPER)
        person_position=SQUARE_PERSON_POSITION if square_block else PERSON_POSITION
        block_model=_add_box(world,WALL_NAME,wall_lower,wall_upper)
        if square_block:
            material=block_model.find('./link/visual/material')
            material.find('ambient').text='.025 .025 .025 1'
            material.find('diffuse').text='.04 .04 .04 1'
        person=ET.SubElement(world,'model',name=PERSON_NAME)
        ET.SubElement(person,'static').text='true'
        ET.SubElement(person,'pose').text=_text((*person_position,0.,0.,0.))
        link=ET.SubElement(person,'link',name='body')
        collision=ET.SubElement(link,'collision',name='conservative_person_box')
        ET.SubElement(collision,'pose').text=_text((*COLLIDER_CENTER,0.,0.,0.))
        shape=ET.SubElement(ET.SubElement(collision,'geometry'),'box')
        ET.SubElement(shape,'size').text=_text(COLLIDER_SIZE)
        visual.find('pose').text='0 0 0.02 0.04 0 0'
        visual.find('geometry/mesh/uri').text=asset.as_uri()
        link.append(visual)
        world.append(ET.Comment('Standing-person visual: Marina Kollmitz, Open Robotics gazebo_models, '
                               'CC BY 3.0; see reference/gazebo_models_person/LICENSE.'))
        ET.indent(tree)
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.person_scene_',suffix='.sdf',delete=False) as output:
                temporary=Path(output.name)
                tree.write(output,encoding='utf-8',xml_declaration=True)
            scene=parse_scene(temporary)
            wall,person_box=scene.boxes[-2:]
            temporary.replace(path)
        finally:
            if temporary is not None: temporary.unlink(missing_ok=True)
        visual_lo=tuple(p+a for p,a in zip(person_position,local_lo))
        visual_hi=tuple(p+a for p,a in zip(person_position,local_hi))
        corners=tuple(product(*zip(visual_lo,visual_hi)))
        initial=(vehicle_pose[0]+CAMERA_OFFSET[0],vehicle_pose[1]+CAMERA_OFFSET[1],.9)
        revealed=(3.7,4.,.9) if square_block else (.35,.25,.9)
        initial_hidden=all(segment_intersects_box(initial,v,wall.lower,wall.upper) for v in corners)
        revealed_clear=all(not segment_intersects_box(revealed,v,wall.lower,wall.upper) for v in corners)
        # Every corner must clear the SAME upper-Y side at BOTH wall X faces.
        # This is stronger than merely observing that the eight rays miss.
        exposed=all(revealed[1]+(x-revealed[0])/(v[0]-revealed[0])*(v[1]-revealed[1])>wall.upper[1]
                    for v in corners for x in (wall.lower[0],wall.upper[0]))
        return dict(version=1,kind='static_person_square_block_fixture' if square_block else 'static_person_occlusion_fixture',
            square_block=square_block,obstacle_shape='rectangular_xy_block' if square_block else 'thin_wall',
            **(dict(arena_boundary=arena) if arena is not None else {}),
            footprint_xy_m=[wall.upper[a]-wall.lower[a] for a in (0,1)],
            footprint_scale_xy=[2.5,5.] if square_block else [1.,1.],
            original_world_sha256=original_hash,world_sha256=_sha(path),
            person_position=list(person_position),wall_box=dict(lower=list(wall.lower),upper=list(wall.upper)),
            person_collision_box=dict(lower=list(person_box.lower),upper=list(person_box.upper)),
            person_visual_bounds=dict(lower=list(visual_lo),upper=list(visual_hi)),
            asset=dict(path=str(asset),uri=asset.as_uri(),sha256=_sha(asset),textures=textures,
                       author='Marina Kollmitz',source_repository='Open Robotics gazebo_models',
                       source_commit=ASSET_COMMIT,license='CC BY 3.0',
                       license_path=str(PROJECT/'reference/gazebo_models_person/LICENSE'),
                       canonical_world=str(SOURCE_WORLD),canonical_world_sha256=_sha(SOURCE_WORLD),
                       visual_orientation='same net Rx(.04), yaw zero as canonical model+visual composition'),
            visibility_proxy=dict(initial_camera=list(initial),revealed_camera=list(revealed),
                body_viewpoints=[[vehicle_pose[0],vehicle_pose[1],.85,0.],
                    [revealed[0]-CAMERA_OFFSET[0],revealed[1],.85,0.]],
                initial_visual_box_corner_rays_occluded=initial_hidden,
                revealed_visual_box_corner_rays_clear=revealed_clear,
                revealed_visual_box_clears_upper_y_wall_side=exposed,
                scope='geometry proxy at assumed poses; no camera render, detection, visibility or identity guarantee'),
            detection_claim=False,command_authorized=False,
            assumptions=['Stationary rigid person mesh; no walking animation or motion plugin.',
                'Conservative axis-aligned person collider encloses the transformed local mesh vertices.',
                'Person/wall coordinates are fixture truth for independent supervision and evaluation only.',
                'Actual source-matched RGB and YOLO outputs must establish detection after measured movement.'])
    except (OSError,ET.ParseError,AttributeError,TypeError,IndexError) as exc:
        raise ValueError('cannot construct the supported local person fixture') from exc
