"""Run from adagent root with environments/simengine/bin/python. Preview unless --generate."""
import sys
import argparse, hashlib, json, os, pickle, random, shutil, subprocess, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcp_servers.worldengine.adapter.evaluation_horizon import DEFAULT_NATIVE_HISTORY, DEFAULT_NATIVE_FRAMES

POOL = Path('outputs/experiments/restore632_20261212/train632.jsonl')
CACHE = POOL.parent / 'original_train_h4_f12'
FUTURE = DEFAULT_NATIVE_FRAMES - DEFAULT_NATIVE_HISTORY
WINDOW = dict(NUM_HISTORY=str(DEFAULT_NATIVE_HISTORY), NUM_FUTURE=str(FUTURE),
              MAX_FRAME_PER_SCENE=str(DEFAULT_NATIVE_FRAMES), SAMPLING_POSES=str(FUTURE))


def validate(stage, name):
    import numpy as np
    out = stage / 'WE_output/openscene_format'
    frames = pickle.loads((out / 'meta_datas' / (name+'.pkl')).read_bytes())
    if [x['frame_idx'] for x in frames] != list(range(16)):
        raise ValueError('Expected exactly frames 0..15')
    for row in frames:
        if row['log_name'] != name or len(row['cams']) != 8 or row.get('invalid'):
            raise ValueError('Invalid scene or sensor data')
        for cam in row['cams'].values():
            if not (out/'sensor_blobs'/cam['data_path']).stat().st_size:
                raise ValueError('Empty camera frame')
    for step in range(3,16):
        r = pickle.loads((out/'pdms_pkl'/f'{name}_step_{step}_scores.pkl').read_bytes())
        for field in 'score ego_progress comfort no_at_fault_collisions drivable_area_compliance time_to_collision_within_bound'.split():
            if np.shape(r[field]) != (8192,) or not np.isfinite(r[field]).all():
                raise ValueError((name,step,field))
    return str(out.resolve())


def generate(token, name):
    CACHE.mkdir(exist_ok=True)
    dest = CACHE/token
    src = Path('data/navtrain_ep_per1/samples')/token
    scenario = src/'scenario/all_scenarios.pkl'
    asset = (src/'runtime_asset').resolve(strict=True)
    spec = dict(scene=name, window=WINDOW, asset=str(asset), scenario=hashlib.sha256(scenario.read_bytes()).hexdigest())
    if dest.exists():
        if json.loads((dest/'source.json').read_text()) != spec:
            raise ValueError('Cache source mismatch: '+token)
        return validate(dest,name)
    stage = Path(tempfile.mkdtemp(prefix=token+'_', dir=CACHE)).resolve()
    shutil.copy2(scenario, stage/'all_scenarios.pkl')
    (stage/'assets').mkdir()
    (stage/'assets'/asset.name).symlink_to(asset)
    root = Path('mcp_servers/worldengine/core').resolve()
    env = dict(os.environ, **WINDOW, WORLDENGINE_ROOT=str(root), WORLDENGINE_TEST_PATH=str(stage),
               SCENARIO_DATA_FOLDER_PATH=str(stage), SCENARIO_ASSET_FOLDER_PATH=str(stage/'assets'),
               WITH_DENSE_REWARD_MANAGER='true', ADAGENT_DENSE_REWARD_ONLY_ON_FAILURE='false', PYTHONPATH=str(Path.cwd()))
    cmd = ['environments/algengine/bin/python','-m','mcp_servers.worldengine.adapter.launch',
           str(root/'projects/AlgEngine/configs/worldengine/e2e_vadv2_50pct.py'),
           str(root/'data/alg_engine/ckpts/e2e_vadv2_50pct_ep8.pth'),'vadv2','navtrain_ep_per1','R','navtrain_ep_per1','rlft']
    with (stage/'rollout.log').open('w') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    validate(stage,name)
    (stage/'source.json').write_text(json.dumps(spec,indent=2))
    stage.rename(dest)
    return str((dest/'WE_output/openscene_format').resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('count',type=int)
    ap.add_argument('--generate',action='store_true')
    args = ap.parse_args()
    pool = {r['anchor_token']:r['scene_id'] for r in map(json.loads,POOL.open())}
    if len(pool)!=632 or not 0<args.count<=632:
        ap.error('Expected 632 scenes and a count in 1..632')
    keys = sorted(pool)
    random.Random(0).shuffle(keys)
    selected = keys[:args.count]
    plan = dict(seed=0, selected=selected, window=WINDOW, pool_sha256=hashlib.sha256(POOL.read_bytes()).hexdigest())
    print(json.dumps(plan),flush=True)
    if args.generate:
        CACHE.mkdir(exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix='selection_',dir=CACHE))
        (run/'plan.json').write_text(json.dumps(plan,indent=2))
        outputs = {k:generate(k,pool[k]) for k in selected}
        (run/'ready.json').write_text(json.dumps(outputs,indent=2))
        print(run/'ready.json')

if __name__ == '__main__':
    main()
