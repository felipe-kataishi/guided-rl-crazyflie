import numpy as np

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType
from gym_pybullet_drones.envs.expert.PIDController import PIDControl
from gym_pybullet_drones.envs.expert.LQRController import LQRControl
from gym_pybullet_drones.RL.TrajectoryGenerator.TrainTrajectoryGenerator import TrainTrajectoryGenerator
from gym_pybullet_drones.RL.TrajectoryGenerator.EvalTrajectoryGenerator import EvalTrajectoryGenerator

class WaypointTrackingAviary(BaseRLAviary):
    """Single agent RL problem: Waypoint Tracking based on desired thrust and torque."""

    ################################################################################
    
    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics=Physics.PYB_GND,#Physics.PYB_GND_DRAG_DW,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 60,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN_V2,
                 act: ActionType=ActionType.DYN,
                 output_folder = 'results',
                 training = True
                 ):
        """Initialization of a single agent RL environment.

        Using the generic single agent RL superclass.

        Parameters
        ----------
        drone_model : DroneModel, optional
            The desired drone type (detailed in an .urdf file in folder `assets`).
        initial_xyzs: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial XYZ position of the drones.
        initial_rpys: ndarray | None, optional
            (NUM_DRONES, 3)-shaped array containing the initial orientations of the drones (in radians).
        physics : Physics, optional
            The desired implementation of PyBullet physics/custom dynamics.
        pyb_freq : int, optional
            The frequency at which PyBullet steps (a multiple of ctrl_freq).
        ctrl_freq : int, optional
            The frequency at which the environment steps.
        gui : bool, optional
            Whether to use PyBullet's GUI.
        record : bool, optional
            Whether to save a video of the simulation.
        obs : ObservationType, optional
            The type of observation space (kinematic information or vision)
        act : ActionType, optional
            The type of action space (1 or 3D; RPMS, thurst and torques, or waypoint with PID control)
        """
        super().__init__(drone_model=drone_model,
                         num_drones=1,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act,
                         output_folder=output_folder,
                         training=training
                         )
        #### Initialize the target trajectory ######################
        
        
        # self.CTRL_FREQ 
        # self.PYB_FREQ = int(self.PYB_FREQ / self.CTRL_FREQ)
        # self.PYB_STEPS_PER_CTRL
        # self.CTRL_TIMESTEP = 1. / self.CTRL_FREQ
        # self.PYB_TIMESTEP = 1. / self.PYB_FREQ
        # self.step_counter = self.step_counter + (1 * self.PYB_STEPS_PER_CTRL)

        # self.step_counter/self.PYB_FREQ > self.EPISODE_LEN_SEC

        # self.TRAJ_STEPS = int((self.SIM_FREQ * self.EPISODE_LEN_SEC) / self.AGGR_PHY_STEPS)

        self.EPISODE_LEN_SEC = 16

        self.MAX_LIN_VEL = 3
        self.MAX_ANG_VEL = 500/180*np.pi # 500 degrees/s max (500 * np.pi / 180) 

        self.MAX_XY = 10 #MAX_LIN_VEL_XY*self.EPISODE_LEN_SEC
        self.MAX_Z = 10 #MAX_LIN_VEL_Z*self.EPISODE_LEN_SEC

        self.MAX_PITCH_ROLL = 85/180*np.pi # 85 degrees max (85 * np.pi / 180) 


        self.last_action = np.zeros(self.action_space.shape)

        if(training):
            self.SET_TARGET_POSITION, self.SET_TARGET_VELOCITY, self.SET_TARGET_ACCELERATION = TrainTrajectoryGenerator(self)
        else:
            self.SET_TARGET_POSITION, self.SET_TARGET_VELOCITY, self.SET_TARGET_ACCELERATION = EvalTrajectoryGenerator(self)

        self.expert = None
        #self.expert = PIDControl(self) # PIDControl
        self.expert = LQRControl(self) # LQRControl

        #i = min(int(self.step_counter / self.), self.TRAJ_STEPS - 1)
        
        # MAX_POS=np.amax(TARGET_POSITION, axis=1)


    ################################################################################
    
    def _computeReward(self,action):
        """Computes the current reward value.

        Returns
        -------
        float
            The reward.

        """
        state = self._getDroneStateVector(0)

        # Position cost
        cost_position = np.linalg.norm(self.TARGET_POSITION[min(self.step_counter,self.TARGET_POSITION.shape[0]-1),:]-state[0:3])**2

        # Yaw cost
        cost_yaw = np.linalg.norm(state[9]-0)**2

        # Velocity cost
        cost_velocity = np.linalg.norm(self.TARGET_VELOCITY[min(self.step_counter,self.TARGET_VELOCITY.shape[0]-1),:]-state[10:13])**2

        # Angular Velocity cost
        cost_ang_velocity = np.linalg.norm(state[13:16])**2

        # Action cost
        cost_action = np.linalg.norm(action-self.last_action)**2
        # Truncate cost

        #reward = max(0, 4 - 1*cost_position - 0.05*cost_yaw - 0.1*cost_action - 0*cost_velocity)
        #reward = max(0, 4 - 1*cost_position - 0*cost_yaw - 0.25*cost_action - 0*cost_velocity)
        reward = max(0, 4 - 1*cost_position - 0.25*cost_yaw - 0.1*cost_action - 0.1*cost_velocity) ## Work well!
        #reward = max(0, 4 - 1*cost_position - 0.25*cost_yaw - 0.1*cost_action - 0.0*cost_velocity) ## RL + Guide test (28/03/2025)
        #reward = max(0, 4 - (1*cost_position + 0.25*cost_yaw + 0.1*cost_action + 0.2*cost_velocity + 0.1*cost_ang_velocity))
        self.last_action = action

        return reward

    ################################################################################
    
    def _computeTerminated(self):
        """Computes the current done value.

        Returns
        -------
        bool
            Whether the current episode is done.

        """ 
        state = self._getDroneStateVector(0)
        if np.linalg.norm(self.TARGET_POSITION[min(self.step_counter,self.TARGET_POSITION.shape[0]-1)]-state[0:3]) < .000001:
            return True
        else:
            return False
        
    ################################################################################
    
    def _computeTruncated(self):
        """Computes the current truncated value.

        Returns
        -------
        bool
            Whether the current episode timed out.

        """
        state = self._getDroneStateVector(0)
        if (abs(state[0]) > 10.0 or abs(state[1]) > 10.0 or state[2] > 10.0 # Truncate when the drone is too far away
             or abs(state[7]) > np.pi/2 or abs(state[8]) > np.pi/2 # Truncate when the drone is too tilted
        ):
            return True
        if self.step_counter/self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return True
        else:
            return False

    ################################################################################
    
    def _computeInfo(self):
        """Computes the current info dict(s).

        Unused.

        Returns
        -------
        dict[str, int]
            Dummy value.

        """
        return {"answer": 42} #### Calculated by the Deep Thought supercomputer in 7.5M years

################################################################################

    def _clipAndNormalizeState(self,
                               state
                               ):
        """Normalizes a drone's state to the [-1,1] range.

        Parameters
        ----------
        state : ndarray
            (20,)-shaped array of floats containing the non-normalized state of a single drone.
        state = np.hstack([self.pos[nth_drone, :], self.quat[nth_drone, :], self.rpy[nth_drone, :],
                           self.vel[nth_drone, :], self.ang_v[nth_drone, :], self.last_clipped_action[nth_drone, :]])            
        Returns
        -------
        ndarray
            (12,)-shaped array of floats containing the normalized state of a single drone.

        """
        # MAX_XY = 4 #MAX_LIN_VEL_XY*self.EPISODE_LEN_SEC
        # MAX_Z = 4 #MAX_LIN_VEL_Z*self.EPISODE_LEN_SEC

        # MAX_PITCH_ROLL = np.pi # Full range

        # i = min(int(self.step_counter / self.), self.TRAJ_STEPS - 1)
        
        # # MAX_POS=np.amax(TARGET_POSITION, axis=1)
        # MAX_POS=2


        # clipped_pos_xy = np.clip(state[0:2], -MAX_XY, MAX_XY)
        # clipped_pos_z = np.clip(state[2], 0, MAX_Z)
        # clipped_rp = np.clip(state[7:9], -MAX_PITCH_ROLL, MAX_PITCH_ROLL)
        # clipped_vel_xy = np.clip(state[10:12], -MAX_LIN_VEL_XY, MAX_LIN_VEL_XY)
        # clipped_vel_z = np.clip(state[12], -MAX_LIN_VEL_Z, MAX_LIN_VEL_Z)
        
        clipped_pos_xy  = np.clip(self.TARGET_POSITION[min(self.step_counter,self.TARGET_POSITION.shape[0]-1),0:2]-state[0:2], -self.MAX_XY, self.MAX_XY)
        clipped_pos_z   = np.clip(self.TARGET_POSITION[min(self.step_counter,self.TARGET_POSITION.shape[0]-1),2]-state[2], -self.MAX_Z, self.MAX_Z) # /!\ I need to change that !
        #clipped_pos_z  = np.clip(TARGET_POSITION[2]-state[2], MAX_POS-MAX_Z, MAX_POS) # /!\ I need to change that !
        clipped_rp      = np.clip(state[7:9], -self.MAX_PITCH_ROLL, self.MAX_PITCH_ROLL)
        clipped_vel_xy  = np.clip(state[10:12], -self.MAX_LIN_VEL, self.MAX_LIN_VEL)
        clipped_vel_z   = np.clip(state[12], -self.MAX_LIN_VEL, self.MAX_LIN_VEL)
        clipped_ang_vel = np.clip(state[13:16],-self.MAX_ANG_VEL,self.MAX_ANG_VEL)

        normalized_pos_xy  = clipped_pos_xy / self.MAX_XY
        normalized_pos_z   = clipped_pos_z / self.MAX_Z
        #normalized_pos_z = 2*(clipped_pos_z + MAX_Z)/MAX_POS - 3
        normalized_rp      = clipped_rp / self.MAX_PITCH_ROLL
        normalized_y       = state[9] / np.pi # No reason to clip
        normalized_vel_xy  = clipped_vel_xy / self.MAX_LIN_VEL
        normalized_vel_z   = clipped_vel_z / self.MAX_LIN_VEL
        normalized_ang_vel = clipped_ang_vel/self.MAX_ANG_VEL

        #normalized_ang_vel = state[13:16]/np.linalg.norm(state[13:16]) if np.linalg.norm(state[13:16]) != 0 else state[13:16]

        #normalized_rpm = 2*state[16:20]/self.MAX_RPM - 1

        norm_and_clipped = np.hstack([normalized_pos_xy,
                                      normalized_pos_z,
                                      normalized_rp,
                                      normalized_y,
                                      normalized_vel_xy,
                                      normalized_vel_z,
                                      normalized_ang_vel,
                                      ]).reshape(12,)
        
        return norm_and_clipped
