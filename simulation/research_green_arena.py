"""Static green perimeter geometry for the isolated drone research scene.

The returned boundaries describe physical walls. Neither drawing the arena nor
adding its collision boxes authorizes any movement or changes a controller.
"""
import xml.etree.ElementTree as ET


ARENA_BOUNDS=(-13.,17.,-15.,15.)
GREEN_ARENA_BOUNDS=ARENA_BOUNDS
WALL_HEIGHT=5.
WALL_THICKNESS=.25
GREEN_ARENA_WALL_NAMES=tuple('research_green_wall_'+side for side in ('west','east','south','north'))
GREEN_AMBIENT='.05 .45 .05 1'
GREEN_DIFFUSE='.1 .8 .1 1'


def add_green_arena(world):
    """Append four solid walls outside the clear interior, with sealed corners.

    Geometry is staged before appending, so an invalid world or name collision
    cannot leave a partial arena. Corner regions intentionally overlap by the
    wall thickness; there is no doorway or gap between adjacent wall boxes.
    """
    if not isinstance(world,ET.Element) or world.tag!='world':
        raise ValueError('green arena requires one SDF world element')
    occupied={model.get('name') for model in world.findall('model')}
    if occupied.intersection(GREEN_ARENA_WALL_NAMES):
        raise ValueError('green arena wall names must be unused')
    from hidden_person_shell_world import _add_box
    xmin,xmax,ymin,ymax=ARENA_BOUNDS
    t,h=WALL_THICKNESS,WALL_HEIGHT
    geometry=(
        ((xmin-t,ymin-t,0.),(xmin,ymax+t,h)),
        ((xmax,ymin-t,0.),(xmax+t,ymax+t,h)),
        ((xmin-t,ymin-t,0.),(xmax+t,ymin,h)),
        ((xmin-t,ymax,0.),(xmax+t,ymax+t,h)),
    )
    staged=ET.Element('world')
    walls=[]
    for name,(lower,upper) in zip(GREEN_ARENA_WALL_NAMES,geometry):
        model=_add_box(staged,name,lower,upper)
        material=model.find('./link/visual/material')
        material.find('ambient').text=GREEN_AMBIENT
        material.find('diffuse').text=GREEN_DIFFUSE
        walls.append(dict(name=name,lower=list(lower),upper=list(upper)))
    for model in list(staged):
        world.append(model)
    return dict(version=1,kind='static_green_perimeter_arena',wall_names=list(GREEN_ARENA_WALL_NAMES),
        walls=walls,interior_bounds=dict(xmin=xmin,xmax=xmax,ymin=ymin,ymax=ymax),
        height=WALL_HEIGHT,thickness=WALL_THICKNESS,command_authorized=False)
