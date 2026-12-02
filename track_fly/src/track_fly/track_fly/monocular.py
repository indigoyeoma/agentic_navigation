"""RGB-only person measurements from calibrated image rays.

Metric range is estimated from calibrated image rays, camera pose/height and
an explicit floor-plane assumption. No depth image, actor pose or simulator
geometry is used. A box does not prove a visible ground contact point;
practical shape/edge tests reject some partial silhouettes, while remaining
model error must be validated in the deployment environment.

The default configuration is the original feet-ray model: the midpoint of the
box bottom is intersected with the floor, and anything else (clipped feet, a
ray near the horizon, an odd box shape) is bearing-only.

``partial_view_ranging`` (opt-in) keeps that feet ray as the first choice and
adds range cues for the views where it fails, so a person whose feet are out
of the image is still located instead of dropped:

* ``head``   the ray through the top of the box meets the plane at an assumed
             person height above the floor (needs the camera well above or
             below head height);
* ``height`` the angle between the top and bottom of an unclipped box, for an
             assumed person height (no floor assumption);
* ``size``   the angular width of a box that is not cut by the image sides,
             for an assumed body width (weak: about 30 %);
* ``lidar``  a horizontal range measured by the LiDAR inside the box, given by
             the caller (``lidar_ranging.box_range``); it beats every image cue.

Cues are fused only when they agree within ``cue_consistency_sigma``. A feet
ray that disagrees with the width/head cues (typically a box whose bottom is
not the feet, e.g. legs hidden behind a car) is not trusted at all. Every cue
range is placed along the box-centre ray with a full covariance: tight across
the ray (the bearing is good), wide along it (the range is not). Assumed person
sizes are population priors, so these ranges are less certain than measured
ones and are reported as such (``range_source``).

``appearance_parts`` (opt-in) replaces the whole-box colour histogram with two
body-part histograms (upper body, lower body) over the central 60 % of the box,
so the descriptor no longer changes when the legs leave the image and contains
less background. See ``belief.appearance_distance`` for how parts compare.
"""
from dataclasses import dataclass
import math

import numpy as np

from .types import Camera,PersonMeasurement,RigidTransform,finite_vector,valid_frame,valid_ns

# A body-part descriptor is two 24-bin RGB histograms: upper body, lower body.
PART_BINS = 24
PART_DESCRIPTOR_LENGTH = 2*PART_BINS
# Rows of each part as fractions of the full body height, from the head top.
PART_ROWS = ((.10, .50), (.50, .90))


@dataclass(frozen=True)
class MonocularConfig:
    ground_z_m: float = 0.
    torso_height_m: float = 1.
    min_range_m: float = .75
    max_range_m: float = 12.
    pixel_std_px: float = 3.
    foot_pixel_std_px: float = 5.
    ground_height_std_m: float = .05
    camera_position_std_m: float = .03
    camera_angle_std_rad: float = .01
    torso_reference_std_m: float = .2
    min_downward_ray: float = .08
    clip_margin_px: float = 3.
    min_box_height_px: float = 40.
    min_box_width_px: float = 12.
    min_box_aspect: float = .18
    max_box_aspect: float = .9
    max_position_std_m: float = 1.5
    max_age_ns: int = 250_000_000
    allow_top_crop: bool = False
    # ---- partial views (opt-in; see the module docstring) ----------------------------
    partial_view_ranging: bool = False
    person_height_m: float = 1.70
    person_height_std_m: float = .15
    person_width_m: float = .50
    person_width_std_m: float = .15
    edge_pixel_std_px: float = 4.
    # The head-top ray must leave the head plane at least this steeply (tangent)
    # and the camera must be this far above or below that plane.
    min_head_ray_slope: float = .06
    min_head_plane_offset_m: float = .25
    cue_consistency_sigma: float = 3.
    max_partial_range_std_m: float = 1.8
    max_relative_range_std: float = .4
    # Extra sideways uncertainty when the box is cut by the image side: its
    # centre is then not the person's centre.
    side_clip_lateral_std_m: float = .25
    appearance_parts: bool = False

    def __post_init__(self):
        values=(self.ground_z_m,self.torso_height_m,self.min_range_m,self.max_range_m,
            self.pixel_std_px,self.foot_pixel_std_px,self.ground_height_std_m,
            self.camera_position_std_m,self.camera_angle_std_rad,self.torso_reference_std_m,
            self.min_downward_ray,self.clip_margin_px,self.min_box_height_px,self.min_box_width_px,
            self.min_box_aspect,self.max_box_aspect,self.max_position_std_m)
        partial=(self.person_height_m,self.person_height_std_m,self.person_width_m,self.person_width_std_m,
                 self.edge_pixel_std_px,self.min_head_ray_slope,self.min_head_plane_offset_m,
                 self.cue_consistency_sigma,self.max_partial_range_std_m,self.max_relative_range_std,
                 self.side_clip_lateral_std_m)
        if (any(type(v) not in (int,float) or not math.isfinite(v) for v in values+partial) or
                not -1000<=self.ground_z_m<=1000 or not .2<=self.torso_height_m<=2. or
                not 0<self.min_range_m<self.max_range_m<=20. or
                not 0<self.pixel_std_px<=30 or not 0<self.foot_pixel_std_px<=30 or
                not 0<self.ground_height_std_m<=1. or not 0<self.camera_position_std_m<=1. or
                not 0<self.camera_angle_std_rad<=.2 or not 0<self.torso_reference_std_m<=1. or
                not .01<=self.min_downward_ray<=.5 or not 0<=self.clip_margin_px<=32 or
                not 1<=self.min_box_height_px<=200 or not 1<=self.min_box_width_px<=100 or
                not 0<self.min_box_aspect<self.max_box_aspect<=2. or
                not 0<self.max_position_std_m<=3. or
                type(self.max_age_ns) is not int or not 0<self.max_age_ns<=500_000_000 or
                type(self.allow_top_crop) is not bool or
                type(self.partial_view_ranging) is not bool or type(self.appearance_parts) is not bool or
                not 1.<=self.person_height_m<=2.2 or not 0<self.person_height_std_m<=.5 or
                not .2<=self.person_width_m<=1.2 or not 0<self.person_width_std_m<=.5 or
                not 0<self.edge_pixel_std_px<=30 or not .01<=self.min_head_ray_slope<=.5 or
                not 0<self.min_head_plane_offset_m<=2. or not 1.<=self.cue_consistency_sigma<=10. or
                not 0<self.max_partial_range_std_m<=3. or not 0<self.max_relative_range_std<=1. or
                not 0<=self.side_clip_lateral_std_m<=1.):
            raise ValueError('invalid monocular ground-plane configuration')


@dataclass(frozen=True)
class LidarRange:
    """Horizontal distance from the camera to the person's axis, measured by the LiDAR."""
    range_m: float
    std_m: float
    points: int = 0

    def __post_init__(self):
        if (type(self.range_m) not in (int,float) or type(self.std_m) not in (int,float) or
                not math.isfinite(self.range_m) or not math.isfinite(self.std_m) or
                self.range_m<=0 or not 0<self.std_m<=5. or type(self.points) is not int or self.points<0):
            raise ValueError('invalid LiDAR range for a person box')


@dataclass(frozen=True)
class MonocularResult:
    measurement: PersonMeasurement
    geometry_status: str


def _rotation(q):
    x,y,z,w=q
    return np.array(((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)),
                     (2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)),
                     (2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y))))


def _whole_box_appearance(image,box):
    x0,y0,x1,y1=box
    crop=image[math.floor(y0):math.ceil(y1),math.floor(x0):math.ceil(x1)]
    histogram=np.concatenate([np.histogram(crop[...,i],bins=8,range=(0,256))[0]
                              for i in range(3)]).astype(float)
    return tuple(map(float,histogram/histogram.sum()))


def part_appearance(image,box,*,top_clipped,bottom_clipped,full_height_px):
    """Upper- and lower-body RGB histograms; ``()`` when no part is placeable.

    ``full_height_px`` is the person's whole height in the image. The parts are
    placed from the box top (the head) or, if the top is cut by the image, up
    from the box bottom (the feet). A part counts only when at least 60 % of
    its rows are inside the box. Present parts share the unit sum equally;
    a missing part is all zeros.
    """
    x0,y0,x1,y1=box
    height,width=image.shape[:2]
    if not math.isfinite(full_height_px) or full_height_px<=1.:
        return ()
    if not top_clipped:
        head=y0
    elif not bottom_clipped:
        head=y1-full_height_px
    else:
        return ()
    span=x1-x0
    c0,c1=max(0,math.floor(x0+.2*span)),min(width,math.ceil(x1-.2*span))
    if c1<=c0:
        return ()
    parts=[]
    for start,stop in PART_ROWS:
        top,bottom=head+start*full_height_px,head+stop*full_height_px
        seen_top,seen_bottom=max(top,y0),min(bottom,y1)
        if seen_bottom-seen_top<max(4.,.6*(bottom-top)):
            parts.append(None)
            continue
        r0,r1=max(0,math.floor(seen_top)),min(height,math.ceil(seen_bottom))
        region=image[r0:r1,c0:c1]
        if region.size==0:
            parts.append(None)
            continue
        histogram=np.concatenate([np.histogram(region[...,i],bins=8,range=(0,256))[0]
                                  for i in range(3)]).astype(float)
        total=histogram.sum()
        parts.append(histogram/total if total>0 else None)
    present=[part for part in parts if part is not None]
    if not present:
        return ()
    share=1./len(present)
    values=[]
    for part in parts:
        values.extend((part*share).tolist() if part is not None else [0.]*PART_BINS)
    total=sum(values)
    return tuple(v/total for v in values)


def _feet_ray(box,camera,rotation,origin,config,margin,top_cropped):
    """The original feet-ray model: ``(status, feet xyz, variance, planar covariance)``."""
    x0,y0,x1,y1=box
    width,height=x1-x0,y1-y0
    if (x0<margin or x1>camera.width-margin or y1>camera.height-margin or
            (top_cropped and not config.allow_top_crop)):
        return 'clipped_or_edge_box',None,None,None
    if width<config.min_box_width_px or height<config.min_box_height_px:
        return 'person_box_too_small',None,None,None
    if not config.min_box_aspect<=width/height<=config.max_box_aspect:
        return 'suspicious_partial_silhouette',None,None,None
    # Continuous bottom-center of the detected box is the hypothesized
    # ground contact. No assumed person height is used to derive range.
    ray=rotation@np.array((((x0+x1)/2-camera.cx)/camera.fx,(y1-camera.cy)/camera.fy,1.))
    normalized_z=ray[2]/np.linalg.norm(ray)
    if normalized_z>=-config.min_downward_ray or origin[2]-config.ground_z_m<=.2:
        return 'near_horizon_or_invalid_floor_intersection',None,None,None
    scale=(config.ground_z_m-origin[2])/ray[2]
    feet=origin+scale*ray
    distance=float(np.linalg.norm(feet[:2]-origin[:2]))
    if not config.min_range_m<=distance<=config.max_range_m:
        return 'range_outside_monocular_limits',None,None,None
    ez=np.array((0.,0.,1.))
    directional=scale*(np.eye(3)-np.outer(ray,ez)/ray[2])
    pixel=directional@rotation@np.array(((1/camera.fx,0.),(0.,1/camera.fy),(0.,0.)))
    skew=np.array(((0.,-ray[2],ray[1]),(ray[2],0.,-ray[0]),(-ray[1],ray[0],0.)))
    angle=directional@(-skew)
    translation=np.eye(3)-np.outer(ray,ez)/ray[2]
    floor=ray/ray[2]
    covariance=(pixel@np.diag((config.pixel_std_px**2,config.foot_pixel_std_px**2))@pixel.T+
        config.camera_angle_std_rad**2*(angle@angle.T)+
        config.camera_position_std_m**2*(translation@translation.T)+
        config.ground_height_std_m**2*np.outer(floor,floor))
    # Preserve a conservative planar uncertainty when the compact
    # measurement contract has no off-diagonal covariance field.
    planar=float(np.linalg.eigvalsh(covariance[:2,:2])[-1])
    vertical=config.ground_height_std_m**2+config.torso_reference_std_m**2
    variance=(max(planar,1e-4),max(planar,1e-4),max(vertical,1e-4))
    if (not np.isfinite(feet).all() or not all(math.isfinite(v) for v in variance) or
            max(variance)>config.max_position_std_m**2):
        return 'monocular_range_too_uncertain',None,None,None
    # Head visibility is not used to intersect the feet ray
    # with the assumed floor. This opt-in never relaxes the
    # visible-foot, side, silhouette or uncertainty checks.
    status='top_cropped_foot_ray' if top_cropped else 'flat_ground_foot_ray'
    return status,feet,variance,covariance[:2,:2]


def _slope(ray):
    """Tangent of a world ray's elevation (positive up)."""
    horizontal=math.hypot(ray[0],ray[1])
    return None if horizontal<1e-9 else float(ray[2]/horizontal)


def _consistent(cues,sigma):
    return all(abs(a[1]-b[1])<=sigma*math.hypot(a[2],b[2])
               for i,a in enumerate(cues) for b in cues[i+1:])


def _fuse(cues):
    weights=[1./(std*std) for _,_,std in cues]
    total=sum(weights)
    return (sum(w*r for w,(_,r,_) in zip(weights,cues))/total,math.sqrt(1./total))


def _size_cues(box,camera,rotation,origin,config,clips,center_ray):
    """``(name, horizontal range, std)`` of the head, height and width cues that apply."""
    x0,y0,x1,y1=box
    width,height=x1-x0,y1-y0
    xc,yc=(x0+x1)/2,(y0+y1)/2
    cues=[]
    angle_std=math.hypot(config.edge_pixel_std_px/camera.fy,config.camera_angle_std_rad)
    top_ray=rotation@np.array(((xc-camera.cx)/camera.fx,(y0-camera.cy)/camera.fy,1.))
    bottom_ray=rotation@np.array(((xc-camera.cx)/camera.fx,(y1-camera.cy)/camera.fy,1.))
    top_slope,bottom_slope=_slope(top_ray),_slope(bottom_ray)
    shape_ok=(width>=config.min_box_width_px and
              config.min_box_aspect<=width/height<=config.max_box_aspect)
    if (not clips['top'] and not clips['bottom'] and shape_ok and height>=config.min_box_height_px and
            top_slope is not None and bottom_slope is not None and top_slope>bottom_slope):
        # Angular height of the whole person; independent of the floor plane.
        spread=top_slope-bottom_slope
        distance=config.person_height_m/spread
        edge=config.edge_pixel_std_px/camera.fy
        spread_std=math.sqrt((edge*(1+top_slope**2))**2+(edge*(1+bottom_slope**2))**2+
                             (config.camera_angle_std_rad*abs(top_slope**2-bottom_slope**2))**2)
        std=math.hypot(config.person_height_std_m/spread,distance*spread_std/spread)
        cues.append(('height',distance,std))
    elif not clips['top'] and height>=.5*config.min_box_height_px and top_slope is not None:
        # The head top lies on the plane at the assumed person height.
        offset=config.ground_z_m+config.person_height_m-float(origin[2])
        if (abs(offset)>=config.min_head_plane_offset_m and offset*top_slope>0 and
                abs(top_slope)>=config.min_head_ray_slope):
            distance=offset/top_slope
            std=math.sqrt(config.person_height_std_m**2+config.camera_position_std_m**2+
                          (distance*angle_std*(1+top_slope**2))**2)/abs(top_slope)
            cues.append(('head',distance,std))
    if not clips['left'] and not clips['right'] and width>=config.min_box_width_px:
        # Angular width of the body at the box centre row, for an assumed width.
        left=np.array(((x0-camera.cx)/camera.fx,(yc-camera.cy)/camera.fy,1.))
        right=np.array(((x1-camera.cx)/camera.fx,(yc-camera.cy)/camera.fy,1.))
        cosine=float(left@right/(np.linalg.norm(left)*np.linalg.norm(right)))
        angle=math.acos(max(-1.,min(1.,cosine)))
        if angle>1e-6:
            slant=config.person_width_m/(2*math.tan(angle/2))
            horizontal=math.hypot(center_ray[0],center_ray[1])/float(np.linalg.norm(center_ray))
            distance=slant*horizontal
            relative=math.hypot(config.person_width_std_m/config.person_width_m,
                                math.sqrt(2.)*config.edge_pixel_std_px/max(width,1e-9))
            cues.append(('size',distance,distance*relative))
    return [cue for cue in cues if math.isfinite(cue[1]) and math.isfinite(cue[2]) and cue[1]>0 and cue[2]>0]


def _full_height_px(camera,rotation,origin,center_ray,distance,config):
    """Image height of a whole person standing ``distance`` m away on the centre ray."""
    horizontal=np.array((center_ray[0],center_ray[1],0.))
    norm=float(np.linalg.norm(horizontal))
    if distance is None or norm<1e-9:
        return None
    base=origin+distance*horizontal/norm
    rows=[]
    for z in (config.ground_z_m,config.ground_z_m+config.person_height_m):
        point=rotation.T@(np.array((base[0],base[1],z))-origin)
        if point[2]<=.1:
            return None
        rows.append(camera.cy+camera.fy*point[1]/point[2])
    return abs(rows[0]-rows[1])


def monocular_measurement(box,camera,world_from_camera,*,stamp_ns,now_ns,transform_stamp_ns,
                          image,confidence=1.,detector_id='',frame='world',
                          calibration_validated=False,flat_ground_assumed=False,
                          config=MonocularConfig(),lidar_range=None):
    if (not isinstance(camera,Camera) or not isinstance(world_from_camera,RigidTransform) or
            not isinstance(config,MonocularConfig) or calibration_validated is not True or
            flat_ground_assumed is not True or not valid_frame(frame) or
            not all(valid_ns(v) for v in (stamp_ns,now_ns,transform_stamp_ns)) or
            stamp_ns!=transform_stamp_ns or not 0<=now_ns-stamp_ns<=config.max_age_ns):
        raise ValueError('monocular observations require fresh calibrated source-time pose and explicit flat ground')
    if (not finite_vector(box,4) or not 0<=box[0]<box[2]<=camera.width or
            not 0<=box[1]<box[3]<=camera.height or not isinstance(image,np.ndarray) or
            image.dtype!=np.uint8 or image.shape!=(camera.height,camera.width,3)):
        raise ValueError('monocular box or exact RGB dimensions are invalid')
    if lidar_range is not None and not isinstance(lidar_range,LidarRange):
        raise ValueError('a LiDAR range must be a LidarRange')
    x0,y0,x1,y1=box
    rotation=_rotation(world_from_camera.rotation)
    center_ray=rotation@np.array((((x0+x1)/2-camera.cx)/camera.fx,
                                 ((y0+y1)/2-camera.cy)/camera.fy,1.))
    center_ray/=np.linalg.norm(center_ray)
    origin=np.asarray(world_from_camera.translation)
    margin=config.clip_margin_px
    top_cropped=y0<margin
    status,feet,variance,planar=_feet_ray(box,camera,rotation,origin,config,margin,top_cropped)
    position=None
    covariance=None
    source=''
    if feet is not None:
        position=(float(feet[0]),float(feet[1]),float(config.ground_z_m+config.torso_height_m))
        source='feet'
    else:
        variance=(config.max_position_std_m**2,)*3
    if config.partial_view_ranging or lidar_range is not None:
        clips={'left':x0<margin,'right':x1>camera.width-margin,'top':top_cropped,
               'bottom':y1>camera.height-margin}
        status,position,variance,covariance,source=_partial_view(
            box,camera,rotation,origin,config,clips,center_ray,lidar_range,
            status,feet,variance,planar)
    if config.appearance_parts:
        distance=(None if position is None else
                  math.hypot(position[0]-float(origin[0]),position[1]-float(origin[1])))
        full_height=None
        if not top_cropped and not y1>camera.height-margin:
            full_height=y1-y0
        elif distance is not None:
            full_height=_full_height_px(camera,rotation,origin,center_ray,distance,config)
        if full_height is None:
            full_height=(x1-x0)*config.person_height_m/config.person_width_m
        appearance=part_appearance(image,box,top_clipped=top_cropped,bottom_clipped=y1>camera.height-margin,
                                   full_height_px=float(full_height))
    else:
        appearance=_whole_box_appearance(image,box)
    measurement=PersonMeasurement(stamp_ns,frame,position,variance,appearance,confidence,tuple(box),
        detector_id,tuple(map(float,origin)),tuple(map(float,center_ray)),
        position_covariance=covariance,range_source=source)
    return MonocularResult(measurement,status)


def _partial_view(box,camera,rotation,origin,config,clips,center_ray,lidar_range,
                  feet_status,feet,feet_variance,feet_planar):
    """``(status, position, variance, covariance, range_source)`` with every cue considered."""
    sigma=config.cue_consistency_sigma
    vertical=max(config.ground_height_std_m**2+config.torso_reference_std_m**2,1e-4)
    bearing_only=(config.max_position_std_m**2,)*3
    feet_cue=None
    if feet is not None:
        direction=feet[:2]-origin[:2]
        distance=float(np.linalg.norm(direction))
        unit=direction/distance
        feet_cue=('feet',distance,math.sqrt(max(float(unit@feet_planar@unit),1e-8)))
    size=_size_cues(box,camera,rotation,origin,config,clips,center_ray)
    independent=[cue for cue in size if cue[0] in ('head','size')]
    lidar=None
    if lidar_range is not None and config.min_range_m<=lidar_range.range_m<=config.max_range_m:
        lidar=('lidar',float(lidar_range.range_m),float(lidar_range.std_m))
    if lidar is not None:
        if feet_cue is not None and _consistent([lidar,feet_cue],sigma):
            cues,name,status=[lidar,feet_cue],'lidar+feet','lidar_and_foot_ray'
        else:
            cues,name,status=[lidar],'lidar','lidar_range'
    elif feet_cue is not None:
        if independent and _consistent(independent,sigma) and not _consistent(
                [feet_cue,('fused',*_fuse(independent))],sigma):
            # The box bottom is probably not the feet (legs hidden behind
            # something): the width/head cues place the person elsewhere.
            return 'inconsistent_range_cues',None,bearing_only,None,''
        # The original feet estimate, unchanged, with its full covariance.
        covariance=np.zeros((3,3))
        covariance[:2,:2]=feet_planar
        covariance[2,2]=vertical
        covariance[:2,:2]=(covariance[:2,:2]+covariance[:2,:2].T)/2
        position=(float(feet[0]),float(feet[1]),float(config.ground_z_m+config.torso_height_m))
        return feet_status,position,feet_variance,tuple(map(float,covariance.reshape(-1))),'feet'
    else:
        if not size:
            return feet_status,None,bearing_only,None,''
        if not _consistent(size,sigma):
            return 'inconsistent_range_cues',None,bearing_only,None,''
        cues=size
        name='+'.join(cue[0] for cue in cues)
        status='partial_view_'+name.replace('+','_')
    distance,std=_fuse(cues)
    if not config.min_range_m<=distance<=config.max_range_m:
        return 'range_outside_monocular_limits',None,bearing_only,None,''
    limit=(config.max_position_std_m if name in ('lidar','lidar+feet') else
           min(config.max_partial_range_std_m,config.max_relative_range_std*distance))
    if std>limit:
        return 'monocular_range_too_uncertain',None,bearing_only,None,''
    horizontal=np.array((center_ray[0],center_ray[1]))
    norm=float(np.linalg.norm(horizontal))
    if norm<1e-6:
        return 'near_horizon_or_invalid_floor_intersection',None,bearing_only,None,''
    unit=horizontal/norm
    normal=np.array((-unit[1],unit[0]))
    angular=math.hypot(config.pixel_std_px/camera.fx,config.camera_angle_std_rad)
    lateral=math.hypot(distance*angular,config.side_clip_lateral_std_m if clips['left'] or clips['right'] else 0.)
    planar=(std*std*np.outer(unit,unit)+lateral*lateral*np.outer(normal,normal)+
            config.camera_position_std_m**2*np.eye(2))
    planar=(planar+planar.T)/2
    largest=max(float(np.linalg.eigvalsh(planar)[-1]),1e-4)
    covariance=np.zeros((3,3))
    covariance[:2,:2]=planar
    covariance[2,2]=vertical
    point=origin[:2]+distance*unit
    position=(float(point[0]),float(point[1]),float(config.ground_z_m+config.torso_height_m))
    if not all(math.isfinite(v) for v in position):
        return 'monocular_range_too_uncertain',None,bearing_only,None,''
    return status,position,(largest,largest,vertical),tuple(map(float,covariance.reshape(-1))),name
