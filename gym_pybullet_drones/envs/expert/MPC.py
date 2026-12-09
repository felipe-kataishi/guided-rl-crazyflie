import numpy as np
import cvxpy as cp

class MPCController:
    def __init__(self, drone_model, horizon=10, dt=0.1):
        """Initialize the MPC controller."""
        self.horizon = horizon  # Prediction horizon
        self.dt = dt  # Time step

        # Load drone parameters from the model
        self.m = drone_model.M
        self.g = 9.81
        self.J = drone_model.J
        self.inv_J = drone_model.J_INV
        self.kf = drone_model.KF
        self.km = drone_model.KM

    def flatness_to_input(self, desired_pos, desired_vel, desired_acc, desired_jerk, desired_yaw, desired_yaw_rate):
        """Compute thrust and torques using flatness-based inverse dynamics."""

        # Compute collective thrust
        collective_thrust = self.m * (self.g + desired_acc[2])

        # Desired rotation matrix based on yaw and position
        z_body = np.array(desired_acc) / np.linalg.norm(desired_acc)
        x_world = np.array([np.cos(desired_yaw), np.sin(desired_yaw), 0])
        y_body = np.cross(z_body, x_world)
        y_body /= np.linalg.norm(y_body)
        x_body = np.cross(y_body, z_body)

        R = np.vstack([x_body, y_body, z_body]).T

        # Compute desired angular velocity and angular acceleration
        omega = np.array([0, 0, desired_yaw_rate])
        alpha = np.zeros(3)  # Assume constant yaw rate for simplicity

        # Compute torques
        torques = self.J @ alpha + np.cross(omega, self.J @ omega)

        return collective_thrust, torques

    def solve_mpc(self, current_state, desired_trajectory):
        """Solve the MPC optimization problem."""
        # Define optimization variables
        u = cp.Variable((self.horizon, 4))  # Thrust + torques
        x = cp.Variable((self.horizon, len(current_state)))  # State trajectory

        # Cost function and constraints
        cost = 0
        constraints = []

        for t in range(self.horizon):
            # Stage cost (deviation from desired trajectory)
            cost += cp.sum_squares(x[t, :3] - desired_trajectory[t, :3])
            cost += cp.sum_squares(u[t, :])  # Penalize control effort

            # Dynamics constraints
            if t == 0:
                constraints += [x[t] == current_state]
            else:
                constraints += [x[t] == x[t - 1] + self.dt * self.dynamics(x[t - 1], u[t - 1])]

            # Input constraints
            constraints += [u[t, 0] >= 0]  # Thrust >= 0

        # Solve optimization problem
        prob = cp.Problem(cp.Minimize(cost), constraints)
        prob.solve()

        return u.value[0]  # Return the first control input

    def dynamics(self, state, control_input):
        """Drone dynamics for the MPC."""
        thrust = control_input[0]
        torques = control_input[1:]

        # Simplified dynamics (linearized)
        acc = np.array([0, 0, -self.g]) + thrust / self.m * np.array([0, 0, 1])
        ang_acc = self.inv_J @ (torques - np.cross(state[10:13], self.J @ state[10:13]))

        # Return state derivative
        return np.hstack([state[3:6], acc, state[10:13], ang_acc])

# Usage example (to integrate with your environment):
# mpc = MPCController(drone_model)
# thrust, torques = mpc.flatness_to_input(desired_pos, desired_vel, desired_acc, desired_jerk, desired_yaw, desired_yaw_rate)
# action = np.hstack([thrust, torques])
