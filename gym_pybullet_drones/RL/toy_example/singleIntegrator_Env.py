import numpy as np

import gymnasium as gym
from gymnasium import spaces
from gym_pybullet_drones.RL.toy_example.Expert_PIController import ExpertPIController


class SingleIntegratorEnv(gym.Env):
    """
       ### Description
    
    This is a simple environment based on the following transfer function: 1/(s+1)

    ### Action Space

    The action is a `ndarray` with shape `(3,)` representing the torque

    | Num | Action | Min  | Max  |
    |-----|--------|------|------|
    | 0   | u      | -1   | 1    |

    ### Observation Space

    The observation is a `ndarray` with shape `(1,)` representing the x coordinate

    | Num |    Observation     | Min   | Max  |
    |-----|--------------------|-------|------|
    | 0   |        x           | -1    | 1  |

    ### Rewards

    The reward function is defined as:

    # Position cost
    error_position = 4 - sqrt((next_state[0] - goal_state[0])**2

    ### Starting State

    The starting state is a random 

    ### Episode Truncation

    The episode truncates at 300 time steps.

    """

    def __init__(self,training=True):

        self.training=training

        self.goal_state=np.array([1.0])
        self.goal_range = 0.01

        self.counter = 0
        self.episode_counter = 0

        self.EPISODE_LEN_SEC = 5

        self.dt = 0.01
        self.CTRL_FREQ = int(1/self.dt)
        
        self.EPISODE_STEPS = int(self.EPISODE_LEN_SEC/self.dt)

        self.max_X = 10
        self.max_action = 2

        # Action are: [u]
        self.action_space = spaces.Box(low=np.array([-1]),
                                       high=np.array([1]), dtype=np.float32)

        # States are: [x]
        #Observation are: [x, x_goal]
        self.observation_space = spaces.Box(low=np.array([-1,-1]),
                                            high=np.array([1, 1]), dtype=np.float32)

        self.reward_range = (-float("inf"), float("inf"))

        #self.expert = None
        self.expert = ExpertPIController(self)


        self.state = []
        self.observation = []
        self.counter = 0
        self.reset()


    def step(self, action):
        x = self.state[0]

        #action = self.expert.get_action(self._get_obs())
        
        u = action[0]*self.max_action

        reward = self._computeReward()

        xdot = u - x 

        newx = x + xdot * self.dt

        self.state = np.array([newx])

        self.counter += 1

        truncated = self._getTruncated()
        terminated = self._getTerminated()

        return self._get_obs(), reward, terminated, truncated, {}

    def _computeReward(self):

        x = self.state[0]

        reward = 4 - np.sqrt((x-self.goal_state[0])**2)

        return reward

    def reset(self,seed={}):

        if self.training:
            self.state = np.array([self.np_random.uniform(low=-2, high=2)])
        else:
            self.state = np.array([0])

        if self.expert is not None: 
           self.expert.reset()

        self.counter = 0

        return self._get_obs(), {}

    def _getTruncated(self):
        if(self.counter>=self.EPISODE_STEPS):
            return True
        else:
            return False

    def _getTerminated(self):
        return False

    def _getState(self):
        return self.state

    def _get_obs(self):
        x = self.state[0]
        x_normalized = x/self.max_X
        x_goal_normalized = self.goal_state[0]/self.max_X
        obs = np.array([x_normalized,x_goal_normalized])
        return obs

    def render(self):
        return None

    def close(self):
        return None
