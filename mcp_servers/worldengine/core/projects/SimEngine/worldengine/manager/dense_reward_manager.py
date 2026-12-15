import os
import pickle
import pandas as pd
import numpy as np
import torch
import time
from multiprocessing import Pool
from functools import partial
from typing import Any, Dict, List, Tuple

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.state_representation import TimePoint, StateSE2, StateVector2D
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, SemanticMapLayer
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

from worldengine.manager.base_manager import BaseManager
from worldengine.scenario.scenarios.scenario_description import ScenarioDescription as SD
from worldengine.components.agents.policy.pdm_planner.pdm_closed_planner import PDMClosedPlanner
from worldengine.components.agents.policy.pdm_planner.proposal.batch_idm_policy import BatchIDMPolicy
from worldengine.components.agents.policy.pdm_planner.utils.WE2pdm_utils import WE2NuPlanConverter
from worldengine.components.agents.policy.pdm_planner.utils.pdm_path import PDMPath
from worldengine.components.agents.policy.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
from worldengine.components.agents.policy.pdm_planner.observation.pdm_observation import PDMObservation
from worldengine.components.agents.policy.pdm_planner.observation.pdm_occupancy_map import PDMDrivableMap
from worldengine.components.agents.policy.pdm_planner.scoring.pdm_scorer import PDMScorer
from worldengine.components.agents.policy.pdm_planner.simulation.pdm_simulator import PDMSimulator
from worldengine.components.agents.policy.pdm_planner.simulation.torch_simulator import TorchSimulator


import logging
logger = logging.getLogger(__name__)
WE_root = os.environ.get("WORLDENGINE_ROOT")

def wrap_to_pi(theta):
    return (theta+np.pi) % (2*np.pi) - np.pi


def _effective_cpu_count() -> int:
    """Return effective CPU count honoring Linux cgroup v2/v1 CPU quotas and affinity."""
    try:
        count = len(os.sched_getaffinity(0))
    except Exception:
        count = os.cpu_count() or 8
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8") as fh:
            parts = fh.read().strip().split()
        if len(parts) >= 2 and parts[0] != "max":
            quota = int(parts[0])
            period = int(parts[1])
            if quota > 0 and period > 0:
                count = min(count, max(1, quota // period))
    except Exception:
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="utf-8") as fq:
            quota = int(fq.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="utf-8") as fp:
            period = int(fp.read().strip())
        if quota > 0 and period > 0:
            count = min(count, max(1, quota // period))
    except Exception:
        pass
    return max(1, int(count))


def _init_scoring_worker() -> None:
    """Keep per-worker BLAS/OpenMP single-threaded so Pool workers match container CPU quota."""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_key] = "1"

class DenseRewardManager(BaseManager):
    """Manager for evaluating autonomous driving system performance metrics"""
    
    # Run after MetricManager (PRIORITY=20) so closed-loop scene PDM score is available at the final step.
    PRIORITY = 25

    def __init__(self):
        super(DenseRewardManager, self).__init__()

        default_workers = min(16, max(4, _effective_cpu_count()))
        raw_workers = (os.getenv("ADAGENT_DENSE_REWARD_WORKERS") or "").strip()
        try:
            self._num_scoring_workers = max(1, min(64, int(raw_workers))) if raw_workers else default_workers
        except ValueError:
            self._num_scoring_workers = default_workers
        self._scoring_pool = Pool(
            processes=self._num_scoring_workers,
            initializer=_init_scoring_worker,
        )
        self._nuplan_map_root = None
        self._map_location = None

        self._future_sampling = TrajectorySampling(num_poses=self.engine.global_config['reward_sampling_poses'] * 5 + 1, interval_length=0.1)
        self._proposal_sampling = TrajectorySampling(num_poses=self.engine.global_config['reward_sampling_poses'] * 5, interval_length=0.1)
        self._map_radius = 100
        self._pdm_closed = PDMClosedPlanner(
            trajectory_sampling=self._future_sampling,
            proposal_sampling=self._proposal_sampling,
            idm_policies=BatchIDMPolicy(
                    speed_limit_fraction=[0.15, 0.25, 0.5, 0.75, 1.0],
                    fallback_target_velocity=30.0,
                    min_gap_to_lead_agent=10.0,
                    headway_time=1.5,
                    accel_max=4.5,
                    decel_max=3.0,
                ),
                lateral_offsets=[-3.5, 3.5],
                map_radius=self._map_radius,
        ) # register planner

        self._ttc_threshold = 4.0  # TTC threshold in seconds
        self._collision_distance_threshold = 0.3  # Collision distance threshold in meters
        self.num_history = self.engine.global_config['num_history'] # history frames
        self.num_future = self.engine.global_config['num_future'] # future frames
        
        self.current_scene = None
        self.converter = None
        self.ego_states_list = []
        self.observations_list = []
        self.detection_tracks_list = []
        self.traffic_light_data_list = []
        self.openloop_pdm_scores_list = []
        self.all_scene_averages = []


        self._cached_roadblock_ids = []
        self.buffer_size = self.engine.global_config['reward_buffer_size']

        self.route_roadblock_dict = {}
        gt_array = np.load(os.path.join(WE_root, 'data/alg_engine/test_8192_kmeans.npy'))
        self.gt_array = gt_array[:,:self.engine.global_config['reward_sampling_poses'] * 5,:]
        self.pkl_paths_df = pd.DataFrame(columns=["token", "step", "pkl_path"])
        # check cuda availability
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # IL_plan_idx related
        self.raw_human_traj = np.load(
            os.path.join(
                WE_root,
                "data/alg_engine/test_8192_kmeans.npy"
            )
        )
        self.rear_axle_to_center = 1.461
        self._only_on_failure = os.getenv("ADAGENT_DENSE_REWARD_ONLY_ON_FAILURE", "true").strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
        try:
            self._failure_threshold = float(os.getenv("ADAGENT_PDM_FAILURE_THRESHOLD", "0.5"))
        except ValueError:
            self._failure_threshold = 0.5
        self._deferred_steps: List[Dict[str, Any]] = []

    def before_reset(self):
        """Reset all metrics"""
        reset_info = super().before_reset()
        self.agent = None
        return reset_info

    def reset(self):
        """Reset the planner"""
        self.current_step = self.engine.episode_step
        self.current_scene = self.engine.managers['scenario_manager'].current_scene
        self.agent = self.engine.managers['agent_manager'].ego_agent
        self._traj_info = self.agent.object_track
        self.converter = WE2NuPlanConverter(self.current_scene, self.agent, self.engine)
        nuplan_map_root = self.engine.global_config['nuplan_map_root']
        map_location = self.current_scene.get("map")
        self._nuplan_map_root = nuplan_map_root
        self._map_location = map_location
        self.map_api = get_maps_api(nuplan_map_root, "nuplan-maps-v1.0", map_location)
        self.ego_states_list = []
        self.observations_list = []
        self.detection_tracks_list = []
        self.traffic_light_data_list = []
        self._cached_roadblock_ids = []
        self.route_roadblock_dict = {}  
        self._deferred_steps = []


    def after_reset(self):
        """Get ego vehicle reference after reset"""
        reset_info = super().after_reset()
        return reset_info
    
    def before_step(self):
        self.current_step = self.engine.episode_step
        if self.current_scene is None:
            logger.error("No scene available for PDM policy.")
            return None
        elif self.current_step == 0:
            current_ego_state = self.converter.convert_to_current_ego_state(self.current_step)
            self.ego_states_list.append(current_ego_state)
            obs_len = self.engine.global_config['num_history'] + self.engine.global_config['num_future'] + self.engine.global_config['reward_sampling_poses']
            for i in range(obs_len): # TODO: NR or R
                observation = self.converter.convert_to_detections_tracks_from_scene(i)
                self.observations_list.append(observation)
                traffic_light_data = []
                self.traffic_light_data_list.append(traffic_light_data)
    
    def step(self):
        """Update all metrics"""
        self.current_step = self.engine.episode_step
        score_row: Dict[str, Any] = {"token": self.current_scene["token"], "step": self.current_step}
        
        if self.current_scene is None:
            logger.error("No scene available for PDM policy.")
            return None
        else:
            current_ego_state = self.converter.convert_to_current_ego_state(self.current_step)
            self.ego_states_list.append(current_ego_state)
        
        # init and run PDM-Closed
        if self.current_step >= self.num_history - 1: 
            self.planner_input, planner_initialization = self._get_planner_inputs(self.current_scene)
            self._pdm_closed.initialize(planner_initialization) 
            self._map_api = planner_initialization["map_api"]
            pdm_closed_trajectory = self._pdm_closed.compute_planner_trajectory(self.planner_input)
            if self.current_step == self.num_history - 1:
                self.openloop_pdm_closed_trajectory = pdm_closed_trajectory
            
        if self.num_history - 1 <= self.current_step < self.num_history + self.buffer_size - 1:
            # update roadblock ids when coming to current frame
            current_roadblock_ids = self.get_current_roadblock_ids() 
            for current_roadblock_id in current_roadblock_ids:
                current_roadblock = self._map_api.get_map_object(current_roadblock_id, SemanticMapLayer.ROADBLOCK)
                if not current_roadblock:
                    current_roadblock = self._map_api.get_map_object(current_roadblock_id, SemanticMapLayer.ROADBLOCK_CONNECTOR)
                if current_roadblock_id not in self._cached_roadblock_ids:
                    self._cached_roadblock_ids.append(current_roadblock_id)
                    self.route_roadblock_dict[current_roadblock_id] = current_roadblock
            
        if self.current_step >= self.num_history - 1:
            # update detection tracks and traffic light data
            detection_tracks = self.converter.convert_to_detections_tracks_from_agent_input(self.current_step)
            self.detection_tracks_list.append(detection_tracks)
        
        if self.current_step >= self.num_history - 1:
            if not self._only_on_failure:
                self._compute_and_save_step(
                    step_idx=self.current_step,
                    pdm_closed_trajectory=pdm_closed_trajectory,
                    planner_input=self.planner_input,
                    planner_initialization=planner_initialization,
                    cached_roadblock_ids=list(self._cached_roadblock_ids),
                    ego_position=np.array(self.agent.current_position, copy=True),
                    rear_position=np.array(self.agent.rear_vehicle.current_position, copy=True),
                    current_heading=float(self.agent.current_heading),
                )
            else:
                self._deferred_steps.append({
                    "step": self.current_step,
                    "pdm_closed_trajectory": pdm_closed_trajectory,
                    "planner_input": self.planner_input,
                    "planner_initialization": planner_initialization,
                    "cached_roadblock_ids": list(self._cached_roadblock_ids),
                    "ego_position": np.array(self.agent.current_position, copy=True),
                    "rear_position": np.array(self.agent.rear_vehicle.current_position, copy=True),
                    "current_heading": float(self.agent.current_heading),
                })
                if self.current_step == self.num_history + self.num_future - 1:
                    scene_score = self._current_scene_pdm_score()
                    scene_id = self.current_scene.get("id") or self.current_scene.get("token")
                    if scene_score is None or scene_score < self._failure_threshold:
                        logger.info(
                            f"Scene {scene_id} failed (PDM={scene_score}); computing deferred 8192-vocab dense rewards "
                            f"for {len(self._deferred_steps)} steps."
                        )
                        self._compute_and_save_deferred_batch(self._deferred_steps)
                    else:
                        logger.info(
                            f"Skipping deferred 8192-vocab dense rewards for non-failure scene {scene_id} "
                            f"(PDM={scene_score:.4f} >= {self._failure_threshold:.2f})."
                        )
                    self._deferred_steps = []

            # # IL_plan_idx
            # self._convert_trajectory()
            # target_traj = self._traj_info[SD.POSITION][self.current_step + 1, :2]
            # all_traj_points = self.center_traj[:, ::5, :2]
            # all_traj_points = all_traj_points[:,1,:2]
            # losses = np.sum((all_traj_points - target_traj) ** 2, axis=1)  # shape: [8192]
            # best_idx = np.argmin(losses)
            # score_row.update({
            #     'IL_plan_idx': best_idx
            # })
            # self.openloop_pdm_scores_list.append(score_row)
            # self.save_openloop_pdm_scores()


    def _prepare_step_scoring_payload(self, pdm_closed_trajectory):
        """Prepare lightweight, zero-map-api-pickle scoring payload for current_step."""
        initial_ego_state = self.ego_states_list[self.current_step]
        initial_observation = self.observations_list[self.current_step]

        # 1. Build PDM observation
        self._pdm_closed._load_route_dicts(self._cached_roadblock_ids)
        self._pdm_closed._observation.update(
            initial_ego_state,
            initial_observation,
            self.planner_input.traffic_light_data,
            self._pdm_closed._route_lane_dict,
        )
        self._pdm_closed._drivable_area_map = PDMDrivableMap.from_simulation(
            self._map_api, initial_ego_state, self._map_radius
        )

        # Interpolate observations and traffic light data
        interpolated_observations = self._interpolate_observations(
            self.observations_list[self.current_step:self.current_step + self.buffer_size]
        )
        interpolated_traffic_light_data = [[] for _ in range(len(interpolated_observations))]

        self._pdm_closed._observation.update_detections_tracks(
            interpolated_observations,
            interpolated_traffic_light_data,
            self._pdm_closed._route_lane_dict,
            compute_traffic_light_data=True,
        )

        # 2. Centerline extraction
        current_lane = self._pdm_closed._get_starting_lane(initial_ego_state)
        centerline_discrete_path = self._pdm_closed._get_discrete_centerline(current_lane)
        self._centerline = PDMPath(centerline_discrete_path)

        # 3. Set Trajectory
        n = self.gt_array.shape[0]
        curr = np.zeros((n, 1, 3))
        curr[:, 0, :2] = initial_ego_state.rear_axle.array
        curr[:, 0, 2] = initial_ego_state.rear_axle.heading
        pred_trajectory = self.batched_global_transform(
            self.gt_array, initial_ego_state.rear_axle.array, initial_ego_state.rear_axle.heading
        )
        pred_states = np.concatenate([curr, pred_trajectory], axis=1)

        if self.use_cuda:
            torch_pred_states = torch.from_numpy(pred_states).double()
            torch_pred_states = torch_pred_states.unsqueeze(0)
            simulator = TorchSimulator(
                proposal_sampling=TrajectorySampling(
                    num_poses=self.engine.global_config['reward_sampling_poses'] * 5,
                    interval_length=0.1,
                )
            )
            new_trajectory_states = simulator.simulate_proposals(
                torch_pred_states, initial_ego_state, batch_sim=True
            )
            new_trajectory_states = new_trajectory_states.squeeze(0)
            new_trajectory_states = new_trajectory_states.cpu().numpy()
        else:
            simulator = PDMSimulator(
                proposal_sampling=TrajectorySampling(
                    num_poses=self.engine.global_config['reward_sampling_poses'] * 5,
                    interval_length=0.1,
                )
            )
            new_trajectory_states = simulator.simulate_proposals(
                pred_states, initial_ego_state, batch_sim=True
            )

        return {
            "pdm_closed_trajectory": pdm_closed_trajectory,
            "simulate_states": new_trajectory_states,
            "initial_ego_state": initial_ego_state,
            "observation": _SlimObservation.from_observation(self._pdm_closed._observation),
            "centerline": self._centerline,
            "route_lane_keys": dict.fromkeys(self._pdm_closed._route_lane_dict.keys()),
            "drivable_area_map": self._pdm_closed._drivable_area_map,
            "map_spec": (self._nuplan_map_root, self._map_location),
            "proposal_sampling_spec": (
                self._proposal_sampling.num_poses,
                self._proposal_sampling.interval_length,
            ),
        }

    @staticmethod
    def _merge_chunk_metrics(results: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        return {
            'no_at_fault_collisions': np.concatenate([r['no_at_fault_collisions'] for r in results]),
            'drivable_area_compliance': np.concatenate([r['drivable_area_compliance'] for r in results]),
            'lane_keeping': np.concatenate([r['lane_keeping'] for r in results]),
            'ego_progress': np.concatenate([r['ego_progress'] for r in results]),
            'time_to_collision_within_bound': np.concatenate([r['time_to_collision_within_bound'] for r in results]),
            'comfort': np.concatenate([r['comfort'] for r in results]),
            'driving_direction_compliance': np.concatenate([r['driving_direction_compliance'] for r in results]),
            'score': np.concatenate([r['score'] for r in results]),
        }

    def compute_pdm_scores(self, pdm_closed_trajectory):
        """Compute PDM scores for current_step using zero-map-pickle worker IPC."""
        payload = self._prepare_step_scoring_payload(pdm_closed_trajectory)
        time_start = time.time()
        simulate_states_chunks = np.array_split(payload["simulate_states"], self._num_scoring_workers)
        tasks = [
            (
                np.concatenate([[payload["pdm_closed_trajectory"]], chunk], axis=0),
                payload["initial_ego_state"],
                payload["observation"],
                payload["centerline"],
                payload["route_lane_keys"],
                payload["drivable_area_map"],
                payload["map_spec"],
                payload["proposal_sampling_spec"],
            )
            for chunk in simulate_states_chunks
            if len(chunk) > 0
        ]
        results = self._scoring_pool.map(_score_proposals_task, tasks)
        merged_metrics = self._merge_chunk_metrics(results)
        time_end = time.time()
        logger.info(f"Time taken: {time_end - time_start:.3f} seconds")
        return merged_metrics
    
    def save_openloop_pdm_scores(self):
        """Save PDM scores to CSV file"""
        if not self.openloop_pdm_scores_list:
            logger.warning("No PDM scores to save.")
            return
        
        averages_df = pd.DataFrame(self.openloop_pdm_scores_list)
        # overall_averages = averages_df.drop('token', axis=1).mean()
        # overall_averages_dict = overall_averages.to_dict()
        # overall_averages_dict['token'] = 'overall_average'
        # averages_df = pd.concat([averages_df, pd.DataFrame([overall_averages_dict])], ignore_index=True)
        averages_csv_path = os.path.join(self.engine.global_config['data_output_dir'], 
                                        'IL_plan_idx.csv')
        averages_df.to_csv(averages_csv_path, index=False)
        logger.info(f"Saved IL_plan_idx for {len(self.openloop_pdm_scores_list)} idx")
    
    def _build_pdm_observation(
        self,
        interpolated_detection_tracks: List[DetectionsTracks],
        interpolated_traffic_light_data: List[List[TrafficLightStatusData]],
        route_lane_dict,
    ):
        # convert to pdm observation
        pdm_observation = PDMObservation(
            self._proposal_sampling,
            self._proposal_sampling,
            self._map_radius,
            observation_sample_res=1,
        )
        pdm_observation.update_detections_tracks(
            interpolated_detection_tracks,
            interpolated_traffic_light_data,
            route_lane_dict,
            compute_traffic_light_data=True,
        )
        return pdm_observation
    
    
    def _get_planner_inputs(self, scene) -> Tuple[PlannerInput, PlannerInitialization]:
        """
        Creates planner input arguments from scenario object.
        :param scenario: scenario object of WE
        :return: tuple of planner input and initialization objects
        """
        # observation = self.converter.convert_to_detections_tracks_from_scene(self.current_step) 
        base_timestamp = scene.get("base_timestamp", 0.0)
        time_stamp = base_timestamp + self.current_step * scene["sample_rate"] * 0.05 * 1e6
        
        route_roadblocks_ids = self.get_route_roadblocks_ids()
        
        # Initialize Planner
        planner_initialization = {
            "route_roadblock_dict_ids": route_roadblocks_ids,
            "map_api": self.map_api
        }   

        if self.current_step < 3: # history buffer size
            buffer_size = self.current_step
        else:
            buffer_size = 4

        history = SimulationHistoryBuffer.initialize_from_list(
            buffer_size=buffer_size,
            ego_states=self.ego_states_list, 
            observations=self.observations_list,
            sample_interval=0.5
        )

        traffic_light_data = self.converter.convert_to_traffic_lights(self.current_step)
        planner_input = PlannerInput(
            iteration = SimulationIteration(index=self.current_step, time_point=TimePoint(time_stamp)),
            history = history,
            traffic_light_data = traffic_light_data,
        )

        return planner_input, planner_initialization
    
    def get_route_roadblocks_ids(self):
        route = self.agent.navigation.checkpoint_lanes
        route_roadblocks_ids = []
        for lane in route:
            roadblock_id = lane.roadblock_id
            if roadblock_id:
                route_roadblocks_ids.append(roadblock_id)
        return route_roadblocks_ids

    def get_current_roadblock_ids(self):
        """Get current roadblock id"""
        route_roadblock_ids = self.get_route_roadblocks_ids()
        return route_roadblock_ids

    def get_pred_states(self):
        """Get pred states"""
        pred_ego_states_list = self.ego_states_list[self.num_history - 1:self.num_history + self.buffer_size - 1]
        pred_states = []
        for ego_state in pred_ego_states_list:
            state = np.zeros(11, dtype=np.float64)

            state[0] = ego_state.rear_axle.x
            state[1] = ego_state.rear_axle.y
            state[2] = ego_state.rear_axle.heading
            
            pred_states.append(state)

        return np.array(pred_states)
    
    def batched_global_transform(self, input_array, origin_xy, theta):
        '''
        batched global transform:
        input_array [N, T, 3] (x, y, theta)
        origin_xy: [2], theta []
        '''
        x, y = input_array[:, :, 0], input_array[:, :, 1]
        curr_x, curr_y = np.array(origin_xy[0]).reshape(1, 1), np.array(origin_xy[1]).reshape(1, 1)
        curr_angle = np.array(-theta).reshape(1, 1)
        cos, sin = np.cos(curr_angle), np.sin(curr_angle)
        
        new_x = cos * x + sin * y + curr_x
        new_y = -sin * x + cos * y + curr_y 
        new_theta = wrap_to_pi(input_array[:, :, 2] - curr_angle)

        return np.stack([new_x, new_y, new_theta], axis=2)
    
    def save_pkl_paths(self):
        """ Save 8192 traj PDM scores info to CSV file """
        if not hasattr(self, 'pkl_paths_list') or not self.pkl_paths_list:
            logger.info("No 8192 trsj PDM scores to save.")
            return

        data = {
        "token": self.current_scene["token"],
        "step": self.current_step,
        "pkl_path": self.pkl_paths_list[-1]
        }
        new_df = pd.DataFrame(data, index=[0])
        self.pkl_paths_df = pd.concat([self.pkl_paths_df, new_df], ignore_index=True)

        if self.engine.global_config['agent_policy'] == 'idm_policy':
            pkl_paths_csv_path = os.path.join(self.engine.global_config['data_output_dir'], 
                                         "all_scenes_pdm_pkl_paths_R.csv")
        else:
            pkl_paths_csv_path = os.path.join(self.engine.global_config['data_output_dir'], 
                                         "all_scenes_pdm_pkl_paths_NR.csv")
    
        self.pkl_paths_df.to_csv(pkl_paths_csv_path, index=False)
    
    def _interpolate_observations(self, observations_list):
        """Interpolate observations from 0.5s interval to 0.1s interval
        
        Args:
            observations_list: original 0.5s interval observations list
            
        Returns:
            interpolated_observations: interpolated observations list with 0.1s interval
        """
        if not observations_list:
            return []
            
        # calculate the number of points to interpolate
        num_original = len(observations_list)
        num_interpolated = (num_original - 1) * 5 + 1  # insert 4 points between each interval
        
        interpolated_observations = []
        
        for i in range(num_original - 1):
            # add original points
            interpolated_observations.append(observations_list[i])
            
            # interpolate between adjacent points
            for j in range(1, 5):
                # linear interpolation
                alpha = j / 5.0
                interpolated_observation = self._interpolate_single_observation(
                    observations_list[i], 
                    observations_list[i + 1], 
                    alpha
                )
                interpolated_observations.append(interpolated_observation)
                
        # add the last point
        interpolated_observations.append(observations_list[-1])
        
        return interpolated_observations
        
    def _interpolate_single_observation(self, obs1, obs2, alpha):
        """Interpolate a single observation
        
        Args:
            obs1: first observation (DetectionsTracks)
            obs2: second observation (DetectionsTracks)
            alpha: interpolation coefficient (0-1)
            
        Returns:
            interpolated_obs: interpolated observation (DetectionsTracks)
        """
        # Create new TrackedObjects list
        interpolated_tracked_objects = []
        
        # Get tracked_objects from two observations
        tracked_objects1 = obs1.tracked_objects.tracked_objects
        tracked_objects2 = obs2.tracked_objects.tracked_objects
        
        # Create tracked_objects mapping
        tracked_objects2_dict = {obj.track_token: obj for obj in tracked_objects2}
        
        for obj1 in tracked_objects1:
            obj2 = tracked_objects2_dict.get(obj1.track_token)
            if obj2 is None:
                # If object does not exist in second observation, use first observation
                interpolated_tracked_objects.append(obj1)
                continue
            
            # Interpolate position
            pos1 = obj1.center.array
            pos2 = obj2.center.array
            interpolated_pos = pos1 + alpha * (pos2 - pos1)
            
            # Interpolate heading (using angle interpolation)
            heading1 = obj1.center.heading
            heading2 = obj2.center.heading
            # Handle angle crossing 2π
            heading_diff = (heading2 - heading1 + np.pi) % (2 * np.pi) - np.pi
            interpolated_heading = heading1 + alpha * heading_diff
            
            # Update center and box
            interpolated_obj_center = StateSE2(
                x=interpolated_pos[0],
                y=interpolated_pos[1],
                heading=interpolated_heading
            )
            interpolated_obj_box = OrientedBox(
                center=interpolated_obj_center,
                length=obj1.box.length,
                width=obj1.box.width,
                height=obj1.box.height
            )
            
            # If dynamic object (Agent), also interpolate velocity
            if hasattr(obj1, 'velocity'):
                vel1 = obj1.velocity.array
                vel2 = obj2.velocity.array
                interpolated_vel = vel1 + alpha * (vel2 - vel1)
                interpolated_obj_velocity = StateVector2D(
                    x=interpolated_vel[0],
                    y=interpolated_vel[1]
                )
            timestamp = obj1.metadata.timestamp_us + alpha * 5.0 * 0.1 * 1e6
            # Create new TrackedObject
            if isinstance(obj1, Agent):
                interpolated_obj = Agent(
                    tracked_object_type=obj1.tracked_object_type,
                    oriented_box=interpolated_obj_box,
                    velocity=interpolated_obj_velocity,
                    metadata=SceneObjectMetadata(
                        timestamp_us = timestamp,
                        token = obj1.metadata.token,
                        track_id = obj1.metadata.track_id,
                        track_token = obj1.metadata.track_token
                    )
                )
            else:
                interpolated_obj = StaticObject(
                    tracked_object_type=obj1.tracked_object_type,
                    oriented_box=interpolated_obj_box,
                    metadata=SceneObjectMetadata(
                        timestamp_us = timestamp,
                        token = obj1.metadata.token,
                        track_id = obj1.metadata.track_id,
                        track_token = obj1.metadata.track_token
                    )
                )
            # Append to the tracked objects list
            interpolated_tracked_objects.append(interpolated_obj)
        
        # Wrap in TrackedObjects
        interpolated_tracked_objects_container = TrackedObjects(tracked_objects=interpolated_tracked_objects)
        
        # Wrap in DetectionsTracks
        interpolated_obs = DetectionsTracks(tracked_objects=interpolated_tracked_objects_container)
        
        return interpolated_obs

    def _current_scene_pdm_score(self):
        """Read current scene's closed-loop PDM score computed earlier by MetricManager."""
        metric_mgr = self.engine.managers.get("metric_manager")
        if metric_mgr is None:
            return None
        rows = getattr(metric_mgr, "pdm_scores_list", None) or []
        if not rows:
            return None
        cur_tok = (self.current_scene or {}).get("token")
        matched = None
        if cur_tok is not None:
            for row in reversed(rows):
                if row.get("token") == cur_tok:
                    matched = row
                    break
        if matched is None:
            matched = rows[-1]
        raw_score = matched.get("score")
        if raw_score is None:
            return None
        try:
            val = float(raw_score)
            return val if np.isfinite(val) else None
        except (TypeError, ValueError):
            return None

    def _save_step_result(
        self,
        *,
        step_idx: int,
        pdm_results: Dict[str, Any],
        ego_position,
        rear_position,
        current_heading: float,
    ) -> None:
        pkl_filename = f"{self.current_scene['id']}_step_{step_idx}_scores.pkl"
        pkl_path = os.path.join(self.engine.global_config['data_output_dir'], "pdms_pkl", pkl_filename)
        os.makedirs(os.path.dirname(pkl_path), exist_ok=True)

        self._convert_trajectory(rear_position=rear_position, current_heading=current_heading)
        target_traj = self._traj_info[SD.POSITION][
            step_idx + 1 : step_idx + self.engine.global_config['reward_sampling_poses'] + 1, :2
        ]
        target_traj = target_traj - ego_position
        target_point = self._traj_info[SD.POSITION][step_idx + 1, :2]
        all_traj_points = self.center_traj[:, ::5, :2]
        all_traj_points = all_traj_points[:, 1, :2]
        losses = np.sum((all_traj_points - target_point) ** 2, axis=1)  # shape: [8192]
        best_idx = np.argmin(losses)
        pdm_results.update({
            'IL_plan_idx': best_idx,
            'target_traj': target_traj,
        })

        with open(pkl_path, 'wb') as f:
            pickle.dump(pdm_results, f)

        if not hasattr(self, 'pkl_paths_list'):
            self.pkl_paths_list = []
        self.pkl_paths_list.append(pkl_path)
        prev_step = self.current_step
        try:
            self.current_step = step_idx
            self.save_pkl_paths()
        finally:
            self.current_step = prev_step

    def _compute_and_save_deferred_batch(self, deferred_steps: List[Dict[str, Any]]) -> None:
        """Prepare all deferred rollout steps and score them across workers in one parallel batch."""
        if not deferred_steps:
            return
        t_batch_start = time.time()
        prev_step = self.current_step
        prev_input = self.planner_input
        prev_roadblocks = self._cached_roadblock_ids
        prepared: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        try:
            for snap in deferred_steps:
                self.current_step = snap["step"]
                self.planner_input = snap["planner_input"]
                self._cached_roadblock_ids = snap["cached_roadblock_ids"]
                self._pdm_closed.initialize(snap["planner_initialization"])
                self._map_api = snap["planner_initialization"]["map_api"]
                payload = self._prepare_step_scoring_payload(snap["pdm_closed_trajectory"])
                prepared.append((snap, payload))
        finally:
            self.current_step = prev_step
            self.planner_input = prev_input
            self._cached_roadblock_ids = prev_roadblocks

        t_prep_done = time.time()
        n_steps = len(prepared)
        if n_steps >= 2:
            target_tasks = max(n_steps, self._num_scoring_workers * 3)
            chunks_per_step = max(1, min(4, (target_tasks + n_steps - 1) // n_steps))
        else:
            chunks_per_step = self._num_scoring_workers

        tasks = []
        step_chunk_ranges: List[Tuple[int, int]] = []
        for _snap, payload in prepared:
            start_idx = len(tasks)
            state_chunks = np.array_split(payload["simulate_states"], chunks_per_step)
            for chunk in state_chunks:
                if len(chunk) == 0:
                    continue
                tasks.append(
                    (
                        np.concatenate([[payload["pdm_closed_trajectory"]], chunk], axis=0),
                        payload["initial_ego_state"],
                        payload["observation"],
                        payload["centerline"],
                        payload["route_lane_keys"],
                        payload["drivable_area_map"],
                        payload["map_spec"],
                        payload["proposal_sampling_spec"],
                    )
                )
            step_chunk_ranges.append((start_idx, len(tasks)))

        chunk_results = self._scoring_pool.map(_score_proposals_task, tasks, chunksize=1)
        t_score_done = time.time()

        for (snap, _payload), (s_idx, e_idx) in zip(prepared, step_chunk_ranges):
            merged_metrics = self._merge_chunk_metrics(chunk_results[s_idx:e_idx])
            self._save_step_result(
                step_idx=snap["step"],
                pdm_results=merged_metrics,
                ego_position=snap["ego_position"],
                rear_position=snap["rear_position"],
                current_heading=snap["current_heading"],
            )
        t_batch_end = time.time()
        logger.info(
            f"Deferred 8192-vocab batch ({n_steps} steps, {len(tasks)} tasks, {self._num_scoring_workers} workers): "
            f"prep={t_prep_done - t_batch_start:.2f}s, score={t_score_done - t_prep_done:.2f}s, "
            f"save={t_batch_end - t_score_done:.2f}s, total={t_batch_end - t_batch_start:.2f}s"
        )

    def _compute_and_save_step(
        self,
        *,
        step_idx: int,
        pdm_closed_trajectory,
        planner_input,
        planner_initialization,
        cached_roadblock_ids,
        ego_position,
        rear_position,
        current_heading: float,
    ) -> None:
        """Compute and serialize 8192-vocab PDM scores for one rollout step."""
        prev_step = self.current_step
        prev_input = self.planner_input
        prev_roadblocks = self._cached_roadblock_ids
        try:
            self.current_step = step_idx
            self.planner_input = planner_input
            self._cached_roadblock_ids = cached_roadblock_ids
            self._pdm_closed.initialize(planner_initialization)
            self._map_api = planner_initialization["map_api"]

            pdm_results = self.compute_pdm_scores(pdm_closed_trajectory)
            self._save_step_result(
                step_idx=step_idx,
                pdm_results=pdm_results,
                ego_position=ego_position,
                rear_position=rear_position,
                current_heading=current_heading,
            )
        finally:
            self.current_step = prev_step
            self.planner_input = prev_input
            self._cached_roadblock_ids = prev_roadblocks

    def _convert_trajectory(self, rear_position=None, current_heading=None):
        """
        Convert 8192 raw trajectories to waypoints format using PyTorch
        """
        dtype = torch.float64
        human_traj = torch.cat([
            torch.zeros((8192, 1, 3), device=self.device, dtype=dtype),
            torch.from_numpy(self.raw_human_traj).to(self.device).to(dtype)
        ], dim=1)
        
        human_heading = human_traj[:, :, 2]
        human_xy = human_traj[:, :, :2]
        
        rear_pos = self.agent.rear_vehicle.current_position if rear_position is None else rear_position
        heading_val = self.agent.current_heading if current_heading is None else float(current_heading)
        ego2local_translation = torch.tensor(rear_pos, device=self.device, dtype=dtype)
        ego2local_rotation = torch.tensor([
            [np.cos(heading_val), -np.sin(heading_val)],
            [np.sin(heading_val), np.cos(heading_val)]
        ], device=self.device, dtype=dtype)
        
        local_traj = torch.matmul(human_xy, ego2local_rotation.T) + ego2local_translation
        self.local_heading = human_heading + heading_val

        rear_2_center_translation = torch.stack([
            self.rear_axle_to_center * torch.cos(self.local_heading),
            self.rear_axle_to_center * torch.sin(self.local_heading)
        ], dim=-1)  # shape: [8192, 41, 2]
        self.center_traj = (local_traj + rear_2_center_translation).cpu().numpy()  # shape: [8192, 41, 2]

_WORKER_MAP_API_CACHE: Dict[Tuple[str, str], Any] = {}
_WORKER_SCORER_CACHE: Dict[Tuple[int, float], PDMScorer] = {}


class _SlimObservation:
    """Minimal picklable view of PDMObservation exposing only fields read by PDMScorer."""

    __slots__ = (
        "_occupancy_maps",
        "_global_to_local_idcs",
        "collided_track_ids",
        "red_light_token",
        "unique_objects",
    )

    def __init__(
        self,
        occupancy_maps,
        global_to_local_idcs,
        collided_track_ids,
        red_light_token,
        unique_objects,
    ):
        self._occupancy_maps = occupancy_maps
        self._global_to_local_idcs = global_to_local_idcs
        self.collided_track_ids = collided_track_ids
        self.red_light_token = red_light_token
        self.unique_objects = unique_objects

    @classmethod
    def from_observation(cls, obs: PDMObservation) -> "_SlimObservation":
        return cls(
            occupancy_maps=list(obs._occupancy_maps),
            global_to_local_idcs=list(obs._global_to_local_idcs),
            collided_track_ids=list(obs.collided_track_ids),
            red_light_token=obs.red_light_token,
            unique_objects=dict(obs.unique_objects),
        )

    def __getitem__(self, time_idx):
        return self._occupancy_maps[self._global_to_local_idcs[time_idx]]


def _get_worker_map_api(nuplan_map_root: str, map_location: str):
    key = (str(nuplan_map_root), str(map_location))
    cached = _WORKER_MAP_API_CACHE.get(key)
    if cached is None:
        cached = get_maps_api(nuplan_map_root, "nuplan-maps-v1.0", map_location)
        _WORKER_MAP_API_CACHE[key] = cached
    return cached


def _get_worker_scorer(num_poses: int, interval_length: float) -> PDMScorer:
    key = (int(num_poses), float(interval_length))
    cached = _WORKER_SCORER_CACHE.get(key)
    if cached is None:
        cached = PDMScorer(TrajectorySampling(num_poses=int(num_poses), interval_length=float(interval_length)))
        _WORKER_SCORER_CACHE[key] = cached
    return cached


def _score_proposals_task(task) -> Dict[str, np.ndarray]:
    (
        simulate_states_chunk,
        initial_ego_state,
        observation,
        centerline,
        route_lane_keys,
        drivable_area_map,
        map_spec,
        proposal_sampling_spec,
    ) = task
    map_api = _get_worker_map_api(map_spec[0], map_spec[1])
    scorer = _get_worker_scorer(proposal_sampling_spec[0], proposal_sampling_spec[1])
    return _score_proposals_impl(
        simulate_states_chunk=simulate_states_chunk,
        initial_ego_state=initial_ego_state,
        observation=observation,
        centerline=centerline,
        route_lane_dict=route_lane_keys,
        drivable_area_map=drivable_area_map,
        map_api=map_api,
        scorer=scorer,
    )


def _score_proposals_impl(
    simulate_states_chunk,
    initial_ego_state,
    observation,
    centerline,
    route_lane_dict,
    drivable_area_map,
    map_api,
    scorer,
) -> Dict:

    scores = scorer.score_proposals(
        simulate_states_chunk,
        initial_ego_state,
        observation,
        centerline,
        route_lane_dict,
        drivable_area_map,
        map_api,
        batch=True
    )
    
    pred_idx = 1
    metrics = {
        'no_at_fault_collisions': scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, pred_idx:].astype(bool),
        'drivable_area_compliance': scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, pred_idx:].astype(bool),
        'lane_keeping': scorer._weighted_metrics[WeightedMetricIndex.LANE_KEEPING, pred_idx:],
        'ego_progress': scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, pred_idx:],
        'time_to_collision_within_bound': scorer._weighted_metrics[WeightedMetricIndex.TTC, pred_idx:],
        'comfort': scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, pred_idx:],
        'driving_direction_compliance': scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION, pred_idx:],
        'score': scores[pred_idx:]
    }
    return metrics
