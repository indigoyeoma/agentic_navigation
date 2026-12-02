"""Calibrated RGB feet-ray range estimates; synthetic geometry, no sensor depth."""
from dataclasses import replace
import inspect
import math

import numpy as np
import pytest

from track_fly.monocular import MonocularConfig,monocular_measurement
from track_fly.types import Camera,RigidTransform


def fixture(distance=2.4,height=1.7,yaw=0.):
    pitch=math.radians(16.)
    focal=320/math.tan(1.211/2)
    camera=Camera(640,480,focal,focal,320.,240.)
    c,s=math.cos(pitch/2),math.sin(pitch/2)
    a=np.array((-.5*(c+s),.5*(c+s),.5*(s-c),.5*(c-s)))
    b=np.array((0.,0.,math.sin(yaw/2),math.cos(yaw/2)))
    q=np.r_[b[3]*a[:3]+a[3]*b[:3]+np.cross(b[:3],a[:3]),b[3]*a[3]-b[:3]@a[:3]]
    pose=RigidTransform((1.+.22*math.cos(yaw),2.+.22*math.sin(yaw),height),tuple(map(float,q)))
    # Build an illustrative image box independently from the actual ground and
    # head rays. The estimator itself receives no person height or feet truth.
    def v(z):
        down=height-z
        return 240+focal*(down*math.cos(pitch)-(distance-.22)*math.sin(pitch))/(
            (distance-.22)*math.cos(pitch)+down*math.sin(pitch))
    bottom,top=v(0.),v(1.9)
    width=(bottom-top)*.3
    box=(320-width/2,top,320+width/2,bottom)
    return camera,pose,box,np.full((480,640,3),(40,120,220),np.uint8)


def estimate(camera,pose,box,image,**changes):
    args=dict(stamp_ns=10**9,now_ns=1_100_000_000,transform_stamp_ns=10**9,image=image,
              confidence=.9,frame='world',calibration_validated=True,flat_ground_assumed=True)
    args.update(changes)
    return monocular_measurement(box,camera,pose,**args)


@pytest.mark.parametrize('height',[1.5,1.7,2.0])
@pytest.mark.parametrize('yaw',[0.,math.pi/2])
def test_feet_projection_recovers_world_xy_and_reference_z_without_person_height_range(height,yaw):
    camera,pose,box,image=fixture(height=height,yaw=yaw)
    result=estimate(camera,pose,box,image)
    assert result.geometry_status=='flat_ground_foot_ray'
    assert result.measurement.position==pytest.approx((1.+2.4*math.cos(yaw),2.+2.4*math.sin(yaw),1.))
    assert max(result.measurement.position_variance)<.25
    assert sum(result.measurement.appearance)==pytest.approx(1.)
    # Changing only the apparent head does not change inferred metric range.
    shorter=(box[0],box[1]+60.,box[2],box[3])
    assert estimate(camera,pose,shorter,image).measurement.position==pytest.approx(result.measurement.position)


def test_range_uncertainty_grows_honestly_and_far_reacquisition_is_not_overconfident():
    deviations=[]
    for distance in (2.4,6.,8.):
        result=estimate(*fixture(distance=distance))
        assert result.measurement.position is not None
        deviations.append(math.sqrt(max(result.measurement.position_variance[:2])))
    assert deviations[0]<deviations[1]<.5<deviations[2]


@pytest.mark.parametrize('height',[1.,1.2,1.4])
def test_opt_in_top_crop_uses_visible_feet_at_lower_camera_heights(height):
    camera,pose,box,image=fixture(height=height)
    assert box[1]<0. and 3.<box[3]<camera.height-3.
    clipped=(box[0],0.,box[2],box[3])
    legacy=estimate(camera,pose,clipped,image)
    assert legacy.geometry_status=='clipped_or_edge_box' and legacy.measurement.position is None
    result=estimate(camera,pose,clipped,image,config=MonocularConfig(allow_top_crop=True))
    assert result.geometry_status=='top_cropped_foot_ray'
    assert result.measurement.position==pytest.approx((3.4,2.,1.))
    assert max(result.measurement.position_variance)<.25
    assert result.measurement.stamp_ns==10**9 and result.measurement.box==clipped


@pytest.mark.parametrize('failure,reason',[
    ('bottom','clipped_or_edge_box'),('left','clipped_or_edge_box'),
    ('right','clipped_or_edge_box'),('thin','suspicious_partial_silhouette'),
    ('small','person_box_too_small'),
    ('uncertain','monocular_range_too_uncertain')])
def test_top_crop_opt_in_keeps_remaining_rejection_checks(failure,reason):
    camera,pose,box,image=fixture(height=1.2)
    box=(box[0],0.,box[2],box[3])
    config=MonocularConfig(allow_top_crop=True)
    if failure=='bottom':box=(*box[:3],480.)
    if failure=='left':box=(0.,box[1],box[2],box[3])
    if failure=='right':box=(box[0],box[1],640.,box[3])
    if failure=='thin':box=(310.,box[1],330.,box[3])
    if failure=='small':box=(315.,box[1],325.,box[3])
    if failure=='uncertain':config=MonocularConfig(allow_top_crop=True,ground_height_std_m=1.,max_position_std_m=.5)
    result=estimate(camera,pose,box,image,config=config)
    assert result.geometry_status==reason
    assert result.measurement.position is None


def test_top_crop_opt_in_retains_full_box_status_and_clipped_feet_rejection():
    result=estimate(*fixture(),config=MonocularConfig(allow_top_crop=True))
    assert result.geometry_status=='flat_ground_foot_ray'
    camera,pose,box,image=fixture(height=3.)
    assert box[3]>camera.height
    result=estimate(camera,pose,(*box[:3],480.),image,config=MonocularConfig(allow_top_crop=True))
    assert result.geometry_status=='clipped_or_edge_box' and result.measurement.position is None


@pytest.mark.parametrize('failure,reason',[
    ('bottom','clipped_or_edge_box'),('left','clipped_or_edge_box'),
    ('top','clipped_or_edge_box'),('thin','suspicious_partial_silhouette'),
    ('horizon','near_horizon_or_invalid_floor_intersection'),
    ('far','range_outside_monocular_limits'),('uncertain','monocular_range_too_uncertain')])
def test_bad_range_hypotheses_remain_bearing_only(failure,reason):
    camera,pose,box,image=fixture(distance=15. if failure=='far' else 2.4)
    kwargs={}
    if failure=='bottom':box=(*box[:3],480.)
    if failure=='left':box=(0.,box[1],box[2],box[3])
    if failure=='top':box=(box[0],0.,box[2],box[3])
    if failure=='thin':box=(310.,box[1],330.,box[3])
    if failure=='horizon':box=(300.,10.,340.,100.)
    if failure=='uncertain':kwargs['config']=MonocularConfig(ground_height_std_m=1.,max_position_std_m=.5)
    result=estimate(camera,pose,box,image,**kwargs)
    assert result.geometry_status==reason
    assert result.measurement.position is None
    assert sum(v*v for v in result.measurement.bearing_direction)==pytest.approx(1.)


def test_exact_pose_and_freshness_attestations_are_required_and_no_depth_argument_exists():
    args=fixture()
    for changes in ({'flat_ground_assumed':False},{'calibration_validated':False},
                    {'transform_stamp_ns':10**9+1},{'now_ns':1_300_000_000}):
        with pytest.raises(ValueError):estimate(*args,**changes)
    assert not any('depth' in name for name in inspect.signature(monocular_measurement).parameters)
    for changes in ({'ground_z_m':float('nan')},{'camera_angle_std_rad':0.},
                    {'max_range_m':100.},{'max_age_ns':True},{'allow_top_crop':1}):
        with pytest.raises(ValueError):replace(MonocularConfig(),**changes)
