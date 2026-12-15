"""Cheap action preflight and structured invalid-result feedback."""


def prevalidate_action(name, arguments, editor=None):
    if name == 'construct_attack_candidates':
        kfs = (arguments.get('objective') or {}).get('keyframes', [])
        if isinstance(kfs, list):
            for frame in kfs:
                if not isinstance(frame, dict):
                    raise ValueError('Each objective keyframe must be an object with time_window_s and hold_duration_s')
                win = frame.get('time_window_s')
                if not isinstance(win, (list, tuple)) or len(win) != 2 or not all(isinstance(v, (int, float)) for v in win):
                    raise ValueError('Each objective keyframe requires numeric time_window_s=[start, end]')
                duration = frame.get('hold_duration_s')
                if not isinstance(duration, (int, float)):
                    raise ValueError('Each objective keyframe requires numeric hold_duration_s')
                start, end = float(win[0]), float(win[1])
                if duration < .1 or duration > end - start + 1e-6:
                    raise ValueError('hold_duration_s must be >=0.1s and fit the keyframe window')
    if name in {'edit_speed_profile', 'edit_route'} and editor is not None:
        parent = arguments.get('parent_candidate_id')
        if parent == 'seed_000' and not getattr(editor,'constraints',{}).get('agent_decides_interaction') and not editor.nodes[parent]['result'].get('construction_goal_input'):
            raise ValueError('Choose a parent with a declared objective from construct_attack_candidates; seed_000 has no objective to inherit')


def invalid_action_result(name, arguments, error):
    message = str(error)
    hints = []
    if name == 'construct_attack_candidates':
        kfs = (arguments.get('objective') or {}).get('keyframes', [])
        if isinstance(kfs, list):
            for frame in kfs:
                if not isinstance(frame, dict):
                    continue
                win = frame.get('time_window_s')
                if isinstance(win, (list, tuple)) and len(win) == 2 and all(isinstance(v, (int, float)) for v in win):
                    start, end = float(win[0]), float(win[1])
                    hints.append(dict(time_window_s=[start, end], maximum_hold_duration_s=end-start,
                        requested_hold_duration_s=frame.get('hold_duration_s')))
                else:
                    hints.append(dict(required_fields=['time_window_s', 'hold_duration_s'],
                        note='Every keyframe must provide time_window_s=[start_s, end_s] and hold_duration_s.'))
    if 'heading_difference_rad' in message:
        hints.append(dict(
            field='heading_difference_rad',
            allowed_range_rad=[-3.14159, 3.14159],
            note='Wrap relative heading into [-pi, pi] radians; for opposite-heading traffic use e.g. [2.5, 3.14] or [-3.14, -2.5].',
        ))
    if name in {'edit_speed_profile', 'edit_route'} and 'declared objective' in message:
        hints.append('Construct an objective-bearing parent before editing its speed or route')
    return dict(status='invalid', error=message,
        decision_summary=dict(schema_version='agent_decision.v1', outcome='invalid_request', tool=name,
            parent_candidate_id=arguments.get('parent_candidate_id'),
            primary_failure=dict(check='invalid_request', message=message),
            next_step=('The inherited object state is unsupported by this generator. Consider request_object_reselection to choose another actor or added placement within the existing task and budgets; do not repeat equivalent controls.'
                if 'unsupported_initial_state' in message else 'Correct only the stated parameters and retry the same objective; no candidate search is required for this correction.'),
            parameter_hints=hints))
