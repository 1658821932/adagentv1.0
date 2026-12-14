"""Shared ego history owned by attack editing; no policy actions after takeover."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys as _sys
_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import shutil

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from run_ego_reference import ego_path_from_frames, observed_objects_from_frames, EGO_FRONT, EGO_REAR, EGO_WIDTH, polygon

TAKEOVER_S = 1.5


def target_schema():
    return dict(type='array',maxItems=4,description='Optional ego speed targets during 0–1.5s. Omit to keep the current shared history; [] restores the source history. Along the original route only; preserve t=0 pose and speed.',
        items=dict(type='object',properties=dict(time_s=dict(type='number',exclusiveMinimum=0,maximum=1.5),
            speed_mps=dict(type='number',minimum=0)),required=['time_s','speed_mps'],additionalProperties=False))


def source_scene(scene):
    scene=Path(scene).resolve()
    manifest=scene/'ego-history.json'
    if manifest.is_file():
        data=json.loads(manifest.read_text())
        source=Path(data['source_scene']).resolve()
        actual=hashlib.sha256((source/'metadata/frames.json').read_bytes()).hexdigest()
        if actual!=data['source_frames_sha256']:raise ValueError('Ego history source changed')
        return source
    from official_map_coverage import SOURCE_BINDING
    binding=scene/SOURCE_BINDING
    if binding.is_file():
        source=Path(json.loads(binding.read_text())['source_scene']).resolve()
        if not (scene/'metadata/frames.json').samefile(source/'metadata/frames.json'):
            raise ValueError('Expanded map scene does not share the original frame data')
        return source_scene(source)
    return scene


def generate(frames, targets, acceptance):
    """Reuse the spatial speed editor; return a continuous, bounded source-route history."""
    from ego_trajectory_edit import start_state
    from ego_speed_schedule import Route
    times,xy,yaw=ego_path_from_frames(frames)
    if times[-1]<TAKEOVER_S:raise ValueError('Source does not cover the 1.5s takeover')
    if not 1<=len(targets)<=4:raise ValueError('Provide 1–4 ego speed targets, ending at 1.5s')
    v0_orig=float(start_state(times,xy,yaw,0.)['signed_speed_mps'])
    knots=[0.];speeds=[v0_orig]
    initial_speed_adjusted=False
    if speeds[0]<0:raise ValueError('This history tool supports forward motion only')
    for idx_pt,point in enumerate(targets):
        if set(point)!={'time_s','speed_mps'}:raise ValueError('Ego targets use time_s and speed_mps')
        t,v=point['time_s'],point['speed_mps']
        if type(t) not in (int,float) or type(v) not in (int,float) or not np.isfinite([t,v]).all():raise ValueError('Ego targets must be finite')
        if not knots[-1]<t<=TAKEOVER_S or not 0<=v<=acceptance['max_speed_mps']:raise ValueError('Ego speed target is outside the history or speed limit')
        required=1.5*abs(v-speeds[-1])/(t-knots[-1])
        if required>acceptance['max_acceleration_mps2']+1e-8:
            if idx_pt==0 and len(targets)==1:
                speeds[0]=float(v)
                initial_speed_adjusted=True
            else:
                raise ValueError(f'Ego interval {knots[-1]:.2f}–{t:.2f}s needs peak acceleration {required:.2f}m/s², limit {acceptance["max_acceleration_mps2"]:.2f}; reduce speed change or allow more time')
        knots.append(float(t));speeds.append(float(v))
    if abs(knots[-1]-TAKEOVER_S)>1e-9:raise ValueError('Last ego speed target must be at 1.5s')
    state=start_state(times,xy,yaw,0.)
    # Only the contiguous observed forward route is needed for this history.
    # A later reverse segment (including a stopped-tail positional drift) is
    # not another forward path to fit through. Do not extrapolate past it.
    midpoint_yaw=(yaw[:-1]+yaw[1:])/2
    signed=np.sum(np.diff(xy,axis=0)*np.column_stack([np.cos(midpoint_yaw),np.sin(midpoint_yaw)]),axis=1)
    reverse=np.flatnonzero(signed < -1e-6)
    route_count=int(reverse[0])+1 if len(reverse) else len(times)
    if route_count<2:raise ValueError('route_unavailable: no observed forward route for ego history')
    route_times=times[:route_count];route_xy=xy[:route_count];route_yaw=yaw[:route_count]
    route=Route(route_times,lambda key:(route_xy,route_yaw),'recorded_baseline',state,None,'parent')
    prefix_law=CubicHermiteSpline(knots,speeds,np.zeros(len(knots)))
    distance=float(prefix_law.integrate(0.,TAKEOVER_S))
    remaining=route.distance[-1]-route.origin-distance
    if remaining<1e-6:raise ValueError('Ego history exhausts the known route; no extrapolation')
    # This is only a continuous reference continuation. VAD/experts own the
    # executed future. Keep the navigation goal separately from this timing.
    if speeds[-1]>1e-8:
        stop_time=TAKEOVER_S+2*remaining/speeds[-1]
        if 1.5*speeds[-1]/(stop_time-TAKEOVER_S)>acceptance['max_acceleration_mps2']+1e-8:
            raise ValueError('Too little known route for a continuous reference continuation')
        knots.append(float(stop_time));speeds.append(0.)
    if knots[-1]<times[-1]:knots.append(float(times[-1]));speeds.append(0.)
    law=CubicHermiteSpline(knots,speeds,np.zeros(len(knots)))
    query=np.unique(np.r_[times,np.linspace(0.,times[-1],int(np.ceil(times[-1]/.025))+1),knots])
    query=query[query<=times[-1]+1e-9]
    positions,velocities,angles=route.drive(query,law)
    angles=np.unwrap(angles)
    angles+=np.arctan2(np.sin(yaw[0]-angles[0]),np.cos(yaw[0]-angles[0]))
    positions[0]=xy[0]
    mask=query<=TAKEOVER_S+1e-8
    acceleration=np.gradient(velocities,query,axis=0)
    if np.max(np.linalg.norm(acceleration[mask],axis=1))>acceptance['max_acceleration_mps2']+.02:
        raise ValueError('Curved ego history exceeds planar acceleration limit')
    speed=np.linalg.norm(velocities,axis=1)
    tangent=velocities/np.maximum(speed[:,None],1e-8)
    along=np.sum(acceleration*tangent,axis=1)
    lateral=np.sqrt(np.maximum(0.,np.sum(acceleration**2,axis=1)-along**2))
    if np.max(lateral[mask])>acceptance['max_lateral_acceleration_mps2']+.02:
        raise ValueError('Curved ego history exceeds lateral acceleration limit')
    if np.max(abs(np.gradient(np.unwrap(angles),query)[mask]))>acceptance['max_yaw_rate_radps']+.02:
        raise ValueError('Ego history exceeds yaw-rate limit')
    check_history_actors(frames, times, query[mask], positions[mask], angles[mask])
    native_xy=np.column_stack([np.interp(times,query,positions[:,i]) for i in range(2)])
    native_yaw=np.interp(times,query,np.unwrap(angles))
    native_xy[0]=xy[0];native_yaw[0]=yaw[0]
    index=int(np.searchsorted(times,TAKEOVER_S+.001,side='right'))-1
    centers=native_xy+(EGO_FRONT-EGO_REAR)/2*np.column_stack([np.cos(native_yaw),np.sin(native_yaw)])
    native_step=round(float(np.median(np.diff(times)))/.05)*.05
    return native_xy,native_yaw,dict(targets=deepcopy(targets),takeover_s=TAKEOVER_S,
        takeover_xy_m=[float(np.interp(TAKEOVER_S,query,positions[:,i])) for i in range(2)],
        requested_takeover_speed_mps=speeds[len(targets)],
        start_speed_mps=speeds[0],initial_speed_adjusted=initial_speed_adjusted,
        delivered_takeover_speed_mps=float(np.linalg.norm((centers[index]-centers[index-1])/native_step)),
        continuous_reference_velocity_xy_mps=np.column_stack([np.interp(times,query,velocities[:,i]) for i in range(2)]).tolist(),
        reference_continuation='Smooth source-route continuation only; not an executed policy future',
        source_route_end_s=float(route_times[-1]),source_route_trimmed_before_reverse=route_count<len(times),
        delivered_speed_method='Completed history interval on the nominal native time grid; body centre',
        scope='Forward speed history; source initial pose/speed inherited; no lateral maneuver or route extrapolation')


def check_history_actors(frames, times, query, positions, angles):
    actors = [{obj['track']: obj for obj in row} for row in observed_objects_from_frames(frames)]
    for moment, position, yaw in zip(query, positions, angles):
        center = position + (EGO_FRONT - EGO_REAR)/2 * np.array([np.cos(yaw), np.sin(yaw)])
        ego = polygon(*center, yaw, EGO_FRONT + EGO_REAR, EGO_WIDTH)
        right = min(int(np.searchsorted(times, moment)), len(times)-1)
        left = max(0, right-1)
        weight = 0. if right == left else (moment-times[left]) / (times[right]-times[left])
        before, after = actors[left], actors[right]
        for track in before.keys() & after.keys():
            other = before[track]
            x, y = [other[key]*(1-weight) + after[track][key]*weight for key in ('x', 'y')]
            delta = after[track]['yaw'] - other['yaw']
            angle = other['yaw'] + weight*np.arctan2(np.sin(delta), np.cos(delta))
            if ego.intersects(polygon(x, y, angle, other['length'], other['width'])):
                raise ValueError(f'Ego history contacts observed actor {track} at {moment:.3f}s before policy takeover')


def reproject_frames(frames,xy,yaw):
    """Move ego sensors, preserving every actor in the established planar world frame."""
    times,old_xy,old_yaw=ego_path_from_frames(frames)
    actors=observed_objects_from_frames(frames);out=deepcopy(frames)
    first=np.asarray(frames[0]['ego2global']);yaw0=np.arctan2(first[1,0],first[0,0])
    rotation=np.array([[np.cos(yaw0),-np.sin(yaw0)],[np.sin(yaw0),np.cos(yaw0)]])
    for i,f in enumerate(out):
        pose=np.asarray(frames[i]['ego2global'],float).copy();delta=float(yaw[i]-old_yaw[i]);c,s=np.cos(delta),np.sin(delta)
        pose[:3,:3]=np.array([[c,-s,0],[s,c,0],[0,0,1]])@pose[:3,:3]
        pose[:2,3]=first[:2,3]+xy[i]@rotation.T
        f['ego2global']=pose.tolist();f['ego2global_translation']=pose[:3,3].tolist()
        if 'ego2global_rotation' in f:
            w,x,y,z=frames[i]['ego2global_rotation'];a,b=np.cos(delta/2),np.sin(delta/2)
            f['ego2global_rotation']=[a*w-b*z,a*x-b*y,a*y+b*x,a*z+b*w]
        lidar=np.asarray(f['lidar2ego'],float);f['lidar2global']=(pose@lidar).tolist()
        if 'lidar2global_translation' in f:f['lidar2global_translation']=(pose@lidar)[:3,3].tolist()
        if 'lidar2global_rotation' in f:
            w,x,y,z=frames[i]['lidar2global_rotation'];a,b=np.cos(delta/2),np.sin(delta/2)
            f['lidar2global_rotation']=[a*w-b*z,a*x-b*y,a*y+b*x,a*z+b*w]
        from common.se3_frames import reproject_box_between_lidars
        orig_l2g=(np.asarray(frames[i]['ego2global'],float)@lidar).tolist()
        new_l2g=(pose@lidar).tolist()
        has_vel = 'gt_velocity_3d' in f['anns']
        for j in range(len(f['anns']['gt_boxes'])):
            vel_in = f['anns']['gt_velocity_3d'][j] if (has_vel and j < len(f['anns']['gt_velocity_3d'])) else None
            box_new, vel_new = reproject_box_between_lidars(orig_l2g, new_l2g, f['anns']['gt_boxes'][j], vel_in)
            f['anns']['gt_boxes'][j] = box_new
            if vel_new is not None:
                f['anns']['gt_velocity_3d'][j] = vel_new
        if 'can_bus' in f:
            f['can_bus'][:3]=pose[:3,3].tolist()
            if 'ego2global_rotation' in f:f['can_bus'][3:7]=f['ego2global_rotation']
    return out


def verify(scene):
    scene=Path(scene)
    path=scene/'ego-history.json'
    if not path.is_file():return True
    data=json.loads(path.read_text());source=source_scene(scene)
    if hashlib.sha256((scene/'metadata/frames.json').read_bytes()).hexdigest()!=data['edited_frames_sha256']:
        raise ValueError('Prepared ego history was changed after generation')
    original=json.loads((source/'metadata/frames.json').read_text())
    edited=json.loads((scene/'metadata/frames.json').read_text())
    if data.get('mode') == 'endpoint_route':
        from ego_history_route import generate as generate_route
        xy, yaw, _, _ = generate_route(source, original, data['route'], data['acceptance_policy'], controls=data['controls'])
    else:
        xy,yaw,_=generate(original,data['targets'],data['acceptance_policy'])
    orig_first=np.asarray(original[0]['ego2global'],float)
    orig_yaw0=float(np.arctan2(orig_first[1,0],orig_first[0,0]))
    orig_rot=np.array([[np.cos(orig_yaw0),-np.sin(orig_yaw0)],[np.sin(orig_yaw0),np.cos(orig_yaw0)]])
    ed_world=np.array([f['ego2global'] for f in edited],dtype=float)
    actual_xy=(ed_world[:,:2,3]-orig_first[:2,3])@orig_rot
    ed_global_yaw=np.unwrap(np.arctan2(ed_world[:,1,0],ed_world[:,0,0]))
    actual_yaw=ed_global_yaw-orig_yaw0
    dyaw_err=np.arctan2(np.sin(yaw-actual_yaw),np.cos(yaw-actual_yaw))
    if not np.allclose(xy,actual_xy,atol=1e-6,rtol=0) or not np.allclose(dyaw_err,0.0,atol=1e-6,rtol=0):
        raise ValueError('Prepared ego history does not reproduce its motion request')
    return source.is_dir()


def clone(scene,output):
    """Import verified shared history into the new service output on resume."""
    scene=Path(scene)
    if not (scene/'ego-history.json').is_file():return scene
    verify(scene)
    output=Path(output)
    shutil.copytree(scene,output,symlinks=True)
    manifest=output/'ego-history.json';data=json.loads(manifest.read_text())
    data['prepared_scene']=str(output.resolve())
    manifest.write_text(json.dumps(data,indent=2))
    return output


def attach(scene,frozen):
    manifest=Path(scene)/'ego-history.json'
    if manifest.is_file():shutil.copyfile(manifest,Path(frozen)/'ego-history.json')


def validate_ego_history(source, frames, xy, yaw, acceptance, *, route=None, dense=None):
    """Single canonical kernel validation for edited 0-1.5s ego history (drivable area, actors, driving direction)."""
    from ego_road_checks import (
        check_drivable_area_official,
        check_driving_direction,
        first_frame_yaw,
        load_official_drivable,
    )
    source = Path(source)
    times, _, _ = ego_path_from_frames(frames)
    history_times = np.unique(np.r_[times[times <= TAKEOVER_S + .001], np.linspace(0., TAKEOVER_S, 61)])
    history_xy = np.column_stack([np.interp(history_times, times, xy[:, i]) for i in range(2)])
    history_yaw = np.interp(history_times, times, yaw)
    official = load_official_drivable(source / 'metadata/map_drivable_official.json')
    route_margin = min(float(acceptance['official_margin_m']), -0.35) if route is not None else float(acceptance['official_margin_m'])
    road_args = dict(front=EGO_FRONT, rear=EGO_REAR, width=EGO_WIDTH, min_margin_m=route_margin)
    road = check_drivable_area_official(history_times, history_xy, history_yaw, official, **road_args)
    road_ok = (road['worst_corner_margin_m'] >= route_margin) if route is not None else road['passed']
    eff_min = route_margin if route is not None else max(0.0, route_margin)
    if not road_ok:
        worst_v = max(road['violations'], key=lambda v: v['distance_outside_m']) if road['violations'] else {}
        raise ValueError(
            f"Edited ego history leaves the drivable area at t={worst_v.get('time_s', 0.0):.2f}s "
            f"(worst_margin={road['worst_corner_margin_m']:.2f}m < {eff_min:.2f}m)"
        )
    direction_report = None
    if route is not None:
        if dense is not None:
            dense_road = check_drivable_area_official(*dense, official, **road_args)
            if dense_road['worst_corner_margin_m'] < route_margin:
                worst_dv = max(dense_road['violations'], key=lambda v: v['distance_outside_m']) if dense_road['violations'] else {}
                raise ValueError(
                    f"Dense ego route history leaves the drivable area at t={worst_dv.get('time_s', 0.0):.2f}s "
                    f"(worst_margin={dense_road['worst_corner_margin_m']:.2f}m < {route_margin:.2f}m)"
                )
        check_history_actors(frames, times, history_times, history_xy, history_yaw)
        mf_path = source / 'metadata/map_features.json'
        if mf_path.is_file():
            yaw0_rad = first_frame_yaw(frames)
            dir_chk = check_driving_direction(history_times, history_xy, history_yaw, mf_path, yaw0_rad)
            if not dir_chk['passed']:
                v0 = dir_chk['violations'][0]
                raise ValueError(
                    f"Edited ego history enters oncoming/wrong-way lane at t={v0['time_s']:.2f}s "
                    f"(heading opposes all containing lane directions by {v0['angle_deg']:.0f} deg)"
                )
            if dense is not None:
                d_times, d_xy, d_yaw = dense
                dense_dir = check_driving_direction(d_times, d_xy, d_yaw, mf_path, yaw0_rad)
                if not dense_dir['passed']:
                    v0 = dense_dir['violations'][0]
                    raise ValueError(
                        f"Dense ego route enters oncoming/wrong-way lane at t={v0['time_s']:.2f}s "
                        f"(heading opposes all containing lane directions by {v0['angle_deg']:.0f} deg)"
                    )
            direction_report = dir_chk
        else:
            direction_report = {'passed': True, 'status': 'insufficient_evidence', 'violations': [], 'worst_cos': None, 'matched_samples': 0, 'unmatched_samples': int(len(history_times)), 'n_samples': int(len(history_times)), 'n_lanes': 0}
    return {'road': road, 'direction': direction_report}


def prepare(scene,output,targets,acceptance,*,route=None):
    """Write a new scene; never modify source data or accumulated prefix edits."""
    scene=Path(scene).resolve()
    if targets is None and route is None:return scene
    source=source_scene(scene)
    if not targets and route is None:return source
    frames=json.loads((source/'metadata/frames.json').read_text())
    if route is not None:
        from ego_history_route import generate as generate_route
        xy, yaw, evidence, dense = generate_route(source, frames, route, acceptance)
    else:
        xy,yaw,evidence=generate(frames,targets,acceptance)
    validate_ego_history(source, frames, xy, yaw, acceptance, route=route, dense=dense if route is not None else None)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    shutil.copytree(source/'metadata',output/'metadata')
    for name in ('source_asset','original_images'):
        if (source/name).exists():(output/name).symlink_to(source/name,target_is_directory=True)
    changed=reproject_frames(frames,xy,yaw)
    from common.se3_frames import box_lidar_to_world, frame_l2g
    def _world_actors(f_list):
        rows=[]
        for f in f_list:
            l2g=frame_l2g(f)
            vels=f['anns'].get('gt_velocity_3d')
            row=[]
            for j, box in enumerate(f['anns']['gt_boxes']):
                vel = vels[j] if (isinstance(vels, list) and j < len(vels)) else None
                w = box_lidar_to_world(l2g, box, vel)
                row.append((w['pos_world'][0], w['pos_world'][1], w['heading_world'], w['vel_world']))
            rows.append(row)
        return rows
    before_w=_world_actors(frames); after_w=_world_actors(changed)
    for left,right in zip(before_w,after_w):
        for (bx,by,byaw,bv),(ax,ay,ayaw,av) in zip(left,right):
            dy=float(np.arctan2(np.sin(byaw-ayaw),np.cos(byaw-ayaw)))
            v_err = float(np.linalg.norm(np.asarray(bv) - np.asarray(av))) if (bv is not None and av is not None) else 0.0
            if abs(bx-ax)>0.10 or abs(by-ay)>0.10 or abs(dy)>1e-3 or v_err>1e-3:
                raise ValueError('Ego history changed another actor in world coordinates')
    (output/'metadata/frames.json').write_text(json.dumps(changed))
    first_old = np.asarray(frames[0]['ego2global'], dtype=float)
    first_new = np.asarray(changed[0]['ego2global'], dtype=float)
    origin_old_f = first_old[:2, 3]
    yaw_old_f = float(np.arctan2(first_old[1, 0], first_old[0, 0]))
    origin_new = first_new[:2, 3]
    yaw_new = float(np.arctan2(first_new[1, 0], first_new[0, 0]))

    official_map = output/'metadata/map_drivable_official.json'
    if official_map.is_file():
        road_data = json.loads(official_map.read_text(encoding='utf-8'))
        origin_old = np.asarray(road_data.get('first_frame_rear_axle_global', origin_old_f), dtype=float)
        yaw_old = float(road_data.get('first_frame_yaw_rad', yaw_old_f))
        dyaw_origin = float(np.arctan2(np.sin(yaw_new - yaw_old), np.cos(yaw_new - yaw_old)))
        if not np.allclose(origin_old, origin_new, atol=1e-9, rtol=0) or abs(dyaw_origin) > 1e-9:
            rot_old = np.array([[np.cos(yaw_old), -np.sin(yaw_old)], [np.sin(yaw_old), np.cos(yaw_old)]])
            rot_new = np.array([[np.cos(yaw_new), -np.sin(yaw_new)], [np.sin(yaw_new), np.cos(yaw_new)]])
            shift = origin_old - origin_new
            for feat in (road_data.get('features') or {}).values():
                if 'polygon' in feat and feat['polygon']:
                    pts = np.asarray(feat['polygon'], dtype=float)
                    pts[:, :2] = (pts[:, :2] @ rot_old.T + shift) @ rot_new
                    feat['polygon'] = pts.tolist()
            road_data['first_frame_rear_axle_global'] = origin_new.tolist()
            road_data['first_frame_yaw_rad'] = yaw_new
            official_map.write_text(json.dumps(road_data), encoding='utf-8')

    # Keep translate-only map_features.json synchronized with new first-frame ego origin
    map_features_file = output/'metadata/map_features.json'
    if map_features_file.is_file() and not np.allclose(origin_old_f, origin_new, atol=1e-9, rtol=0):
        mf_data = json.loads(map_features_file.read_text(encoding='utf-8'))
        shift_mf = origin_old_f - origin_new
        for feat in (mf_data.values() if isinstance(mf_data, dict) else ()):
            if not isinstance(feat, dict):
                continue
            for key in ('polygon', 'polyline'):
                pts_raw = feat.get(key)
                if pts_raw:
                    pts = np.asarray(pts_raw, dtype=float)
                    if pts.ndim == 2 and pts.shape[1] >= 2:
                        pts[:, :2] = pts[:, :2] + shift_mf
                        feat[key] = pts.tolist()
        map_features_file.write_text(json.dumps(mf_data), encoding='utf-8')
    evidence.update(source_scene=str(source),source_frames_sha256=hashlib.sha256((source/'metadata/frames.json').read_bytes()).hexdigest(),
        prepared_scene=str(output.resolve()),
        acceptance_policy=deepcopy(acceptance),
        edited_frames_sha256=hashlib.sha256((output/'metadata/frames.json').read_bytes()).hexdigest(),
        original_navigation_ego2global=[f['ego2global'] for f in frames])
    (output/'ego-history.json').write_text(json.dumps(evidence,indent=2))
    return output
