"""Budgeted control optimization followed by full reference/behavior acceptance."""
import json
import multiprocessing
import os
import time

import numpy as np

from attack_objective import goal_cost
from experiment_runtime import atomic_json
from attack_budget import constructor_budget_path
from vehicle_control_search import ControlSearch


MIN_STRICT_FINALISTS=6
MAX_STRICT_FINALISTS = int(os.getenv("ADAGENT_MAX_STRICT_FINALISTS", "24"))
MAX_STRICT_SCREEN_SECONDS = float(os.getenv("ADAGENT_MAX_STRICT_SCREEN_SECONDS", "90.0"))
STRICT_SCREEN_WORKERS = max(1, int(os.getenv("ADAGENT_STRICT_SCREEN_WORKERS", "6")))

_FORK_EDITOR = None


def _init_fork_worker():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _screen_controls_worker(op):
    return _FORK_EDITOR.construct_controls(op, persist=False)


def finalist_order(ranked):
    ordered=[]
    seen=set()
    def add(item):
        identifier=item[2]['attempt_id']
        if identifier not in seen:
            seen.add(identifier);ordered.append(item)
    initial=next(item for item in ranked if item[2]['attempt_id']=='attempt_001')
    add(initial)
    feasible=[item for item in ranked if item[2].get('search_metrics',{}).get('geometry_motion_guidance_feasible')]
    for item in sorted(feasible, key=lambda item:item[0])[:MIN_STRICT_FINALISTS]:
        add(item)
    contact=[item for item in ranked if item[2].get('search_metrics',{}).get('window_reference_contact')]
    if contact:add(min(contact,key=lambda item:item[0]))
    timely=[item for item in ranked if not item[2].get('search_metrics',{}).get('late_contact_seconds',0.)]
    if timely:
        add(min(timely,key=lambda item:(
            item[2].get('search_metrics',{}).get('motion_guidance_violation_count',0),
            max(0.,item[2].get('search_metrics',{}).get('window_min_signed_gap_m',0.)),item[0])))
    for item in ranked:add(item)
    return ordered


def construct_pool(editor, arguments, connector_plan=None):
    from attack_editor import MAX_INTERNAL_PER_CALL, MAX_INTERNAL_PER_RUN
    if editor.constraints.get('behavior_contract'):
        raise ValueError('This archived run has a legacy behavior contract; use a new run for structured objectives')
    contract = editor.constraints.get('objective_contract')
    if contract is not None and arguments['objective'] != contract:
        raise ValueError('Cannot alter the configured objective contract')
    event = editor.constraints.get('event_window_s')
    window = arguments['objective']['interaction_window_s']
    if event is not None and (window[0] < event[0] or window[1] > event[1]):
        raise ValueError('Interaction window must stay inside configured event window')
    search = ControlSearch(editor, arguments)
    path = constructor_budget_path(editor.run_dir)
    budget = json.loads(path.read_text()) if path.exists() else dict(evaluations=0, calls=0)
    remaining = min(MAX_INTERNAL_PER_CALL, MAX_INTERNAL_PER_RUN-budget['evaluations'])
    if remaining <= 0:
        raise ValueError('Active constructor run evaluation budget exhausted')
    before = budget['evaluations']
    budget['calls'] += 1
    pool_id = f"pool_{budget['calls']:03d}"
    folder = editor.run_dir / 'construction_pools' / pool_id
    folder.mkdir(parents=True, exist_ok=False)
    atomic_json(folder / 'input.json', arguments)
    if connector_plan is not None:
        atomic_json(folder / 'connector-route.json', connector_plan)
    atomic_json(path, budget)
    selected, verified = [], []
    completed = False
    strict_stop_reason='not_started'

    def reserve(controls):
        budget['evaluations'] += 1
        atomic_json(path, budget)
        atomic_json(folder/'pending-evaluation.json', dict(
            attempt_id=f"attempt_{budget['evaluations']-before:03d}", controls=controls,
            initial_pose_adjustment=search.active_pose))

    def evaluate(controls, arrays, state, cost):
        record = dict(attempt_id=f"attempt_{budget['evaluations']-before:03d}",
            status='optimization_evaluated', model='bicycle.controls.v1', guidance_cost=cost,
            controls=controls, strict_screen_performed=False,
            search_metrics=dict(search.last_metrics), search_phase=search.search_phase,
            initial_pose_adjustment=search.active_pose,
            scope='Continuous objective/road/obstacle guidance; not final acceptance')
        if search.continuation_source is not None:
            record['continuation_source'] = search.continuation_source
        with (folder / 'attempts.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False)+'\n')
        (folder/'pending-evaluation.json').unlink()
        return record

    try:
        ranked = search.optimize(evaluate, remaining, reserve=reserve)
        paths = []
        records={record['attempt_id']:record for _,_,record in ranked}
        def operation(record):
            return dict(parent_candidate_id=arguments['parent_candidate_id'],
                controls=record['controls'], construction_goal=arguments, reason=arguments['reason'],
                initial_pose_adjustment=record.get('initial_pose_adjustment'))
        initial_record = records['attempt_001']
        proposals = [initial_record] + [record for _, _, record in finalist_order(ranked) if record is not initial_record]
        strict_stop_reason='all_optimization_records_screened'
        strict_started = time.monotonic()
        max_finalists = max(MIN_STRICT_FINALISTS, MAX_STRICT_FINALISTS)

        screen_queue = []
        for record in proposals:
            arrays, _ = search.simulate(record['controls'], record.get('initial_pose_adjustment'))
            xy = arrays[0]
            if any(np.sqrt(np.mean(np.sum((xy - previous) ** 2, axis=1))) < .10 for previous in paths):
                continue
            paths.append(xy)
            screen_queue.append(record)
            if len(screen_queue) >= max_finalists:
                break

        def _record_screened(record, candidate):
            nonlocal strict_stop_reason
            candidate['candidate_id'] = None
            category = ('goal_candidate' if candidate['reference_screen_passed'] and candidate['construction_goal']['goal_met']
                        else 'fallback' if candidate['reference_screen_passed'] else 'repair_material')
            verified.append(dict(category=category, attempt_id=record['attempt_id'], guidance_cost=record['guidance_cost'],
                search_metrics=record.get('search_metrics', {}), search_phase=record.get('search_phase'),
                continuation_source=record.get('continuation_source'), **candidate))
            if len(verified) >= MIN_STRICT_FINALISTS and any(item.get('pdm_probe_eligible') for item in verified):
                strict_stop_reason = 'qualified_candidate_found_after_minimum'
                return True
            if len(verified) >= max_finalists:
                strict_stop_reason = 'max_strict_finalists_reached'
                return True
            if len(verified) >= MIN_STRICT_FINALISTS and (time.monotonic() - strict_started) >= MAX_STRICT_SCREEN_SECONDS:
                strict_stop_reason = 'strict_screen_time_budget_reached'
                return True
            return False

        stopped = False
        if screen_queue:
            first_record = screen_queue[0]
            stopped = _record_screened(first_record, editor.construct_controls(operation(first_record), persist=False))
            remaining_queue = screen_queue[1:]
            if not stopped and remaining_queue:
                workers = max(1, int(STRICT_SCREEN_WORKERS))
                use_fork = workers > 1 and len(remaining_queue) > 1
                next_idx = 0
                if use_fork:
                    global _FORK_EDITOR
                    try:
                        ctx = multiprocessing.get_context("fork")
                        pool_size = min(workers, len(remaining_queue))
                        _FORK_EDITOR = editor
                        with ctx.Pool(processes=pool_size, initializer=_init_fork_worker) as pool:
                            while next_idx < len(remaining_queue) and not stopped:
                                if len(verified) < MIN_STRICT_FINALISTS:
                                    wave_size = max(1, min(len(remaining_queue) - next_idx, MIN_STRICT_FINALISTS - len(verified)))
                                else:
                                    wave_size = min(workers, len(remaining_queue) - next_idx)
                                batch = remaining_queue[next_idx:next_idx + wave_size]
                                candidates = pool.map(_screen_controls_worker, [operation(record) for record in batch])
                                next_idx += wave_size
                                for record, candidate in zip(batch, candidates):
                                    if _record_screened(record, candidate):
                                        stopped = True
                                        break
                    except (OSError, ValueError, RuntimeError):
                        use_fork = False
                    finally:
                        _FORK_EDITOR = None
                if not use_fork:
                    for record in remaining_queue[next_idx:]:
                        candidate = editor.construct_controls(operation(record), persist=False)
                        if _record_screened(record, candidate):
                            break
        if not any(item.get('pdm_probe_eligible') for item in verified):
            try:
                from post_contact_continuation import is_post_contact_repairable, repair_post_contact_controls
                repair_candidates = [
                    item for item in sorted(
                        verified,
                        key=lambda c: (len(c['failed_checks']), goal_cost(c['construction_goal']['dense']), c['guidance_cost']),
                    )
                    if is_post_contact_repairable(item, editor, arguments)
                ]
                repair_deadline = time.monotonic() + float(os.getenv('ADAGENT_POST_CONTACT_REPAIR_BUDGET_S', '8.0'))
                for item in repair_candidates[:3]:
                    rem_budget = repair_deadline - time.monotonic()
                    if rem_budget <= 0.3:
                        break
                    src_rec = records.get(item['attempt_id'])
                    if src_rec is None:
                        continue
                    repaired = repair_post_contact_controls(
                        editor,
                        src_rec['controls'],
                        parent_candidate_id=arguments['parent_candidate_id'],
                        initial_pose_adjustment=src_rec.get('initial_pose_adjustment'),
                        first_contact_time_s=float(item['first_contact_time_s']),
                        arguments=arguments,
                        time_budget_s=min(4.0, rem_budget),
                    )
                    if repaired is None:
                        continue
                    new_controls, new_cand, cont_tag = repaired
                    new_aid = f"{item['attempt_id']}_cont"
                    new_rec = dict(src_rec, attempt_id=new_aid, controls=new_controls, continuation_source=cont_tag)
                    records[new_aid] = new_rec
                    new_cand['candidate_id'] = None
                    new_cat = (
                        'goal_candidate' if new_cand['reference_screen_passed'] and new_cand['construction_goal']['goal_met']
                        else 'fallback' if new_cand['reference_screen_passed'] else 'repair_material'
                    )
                    verified.append(dict(
                        category=new_cat,
                        attempt_id=new_aid,
                        guidance_cost=src_rec['guidance_cost'],
                        search_metrics=src_rec.get('search_metrics', {}),
                        search_phase=src_rec.get('search_phase'),
                        continuation_source=cont_tag,
                        **new_cand,
                    ))
                    if new_cat == 'goal_candidate':
                        strict_stop_reason = 'post_contact_continuation_repaired'
                        break
            except Exception:
                pass
        if not any(item.get('pdm_probe_eligible') for item in verified):
            try:
                from post_contact_continuation import resolve_blocking_background_vehicles
                bg_resolved = resolve_blocking_background_vehicles(editor, verified, records, operation, arguments)
                if bg_resolved is not None:
                    new_aid, new_rec, new_cand, bg_tag = bg_resolved
                    new_cat = (
                        'goal_candidate' if new_cand['reference_screen_passed'] and new_cand['construction_goal']['goal_met']
                        else 'fallback' if new_cand['reference_screen_passed'] else 'repair_material'
                    )
                    verified.append(dict(
                        category=new_cat,
                        attempt_id=new_aid,
                        guidance_cost=new_rec['guidance_cost'],
                        search_metrics=new_rec.get('search_metrics', {}),
                        search_phase=new_rec.get('search_phase'),
                        continuation_source=bg_tag,
                        **new_cand,
                    ))
                    if new_cat in ('goal_candidate', 'fallback'):
                        strict_stop_reason = bg_tag
            except Exception:
                pass
        verified.sort(key=lambda candidate: (
            0 if candidate['category']=='goal_candidate' else 1 if candidate['category']=='fallback' else 2,
            len(candidate['failed_checks']), goal_cost(candidate['construction_goal']['dense']), candidate['guidance_cost']))
        for entry in verified[:arguments['max_candidates']]:
            record=records[entry['attempt_id']]
            candidate=editor.construct_controls(operation(record),persist=True)
            category=('goal_candidate' if candidate['reference_screen_passed'] and candidate['construction_goal']['goal_met']
                else 'fallback' if candidate['reference_screen_passed'] else 'repair_material')
            persisted=dict(entry,**candidate);persisted['category']=category
            selected.append(persisted)
            entry['selected_candidate_id']=candidate['candidate_id']
            atomic_json(editor.run_dir/'candidates'/candidate['candidate_id']/'construction-source.json',
                dict(pool_id=pool_id, attempt_id=record['attempt_id']))
        completed = True
    finally:
        output = dict(pool_id=pool_id,
            status='interrupted' if not completed else 'constructed' if any(c['category']=='goal_candidate' for c in selected)
            else 'fallback' if any(c['category']=='fallback' for c in selected) else 'no_feasible_goal',
            candidates=selected, evaluations_spent=budget['evaluations']-before,
            rejected_initial_poses=search.rejected_initial_poses,
            run_evaluations_spent=budget['evaluations'], strict_finalist_count=len(verified),
            strict_stop_reason=strict_stop_reason,minimum_strict_finalists=MIN_STRICT_FINALISTS,
            stop_reason='interrupted' if not completed else 'run_budget_exhausted' if budget['evaluations']>=MAX_INTERNAL_PER_RUN
            else 'call_budget_exhausted' if budget['evaluations']-before>=MAX_INTERNAL_PER_CALL else 'optimizer_converged',
            limits=dict(per_call=MAX_INTERNAL_PER_CALL, per_run=MAX_INTERNAL_PER_RUN),
            scope='Parent control sequence, continuous guidance and adaptive strict screening; only selected results become formal candidates')
        if connector_plan is not None:
            from connector_route import connector_passage
            output['connector_route'] = {key: connector_plan[key] for key in ('connector_id', 'entry_lane', 'exit_lane')}
            for candidate in selected:
                node = editor.nodes[candidate['candidate_id']]
                candidate['connector_passage'] = connector_passage(editor.scene, connector_plan, editor.times, node['xy'])
        atomic_json(folder/'strict-finalists.json', verified)
        atomic_json(folder/'output.json', output)
    return output
