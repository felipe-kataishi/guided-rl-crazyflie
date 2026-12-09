/**
 * pag_obs.h - builds the 24-dimensional KIN_V2 observation.
 *
 * Mirrors BaseRLAviary._computeObs() + WaypointTrackingAviary._clipAndNormalizeState().
 * Deliberately takes plain float arrays rather than the firmware's state_t so
 * that the exact same translation unit can be compiled on the host and diffed
 * against the Python environment (see tools/verify_c_vs_python.py).
 */
#ifndef PAG_OBS_H
#define PAG_OBS_H

#include "pag_config.h"

typedef struct {
  /* Ring of past *normalised* position errors.  hist[0] is the oldest, which
   * reproduces the semantics of the environment's deque(maxlen=2). */
  float hist[PAG_ERR_HISTORY][PAG_PAST_ERR_DIM];
} pag_obs_t;

void pagObsReset(pag_obs_t *s);

/**
 * Assemble one observation and push the current error into the history.
 *
 * Must be called exactly once per policy tick (60 Hz), never at the stabilizer
 * rate, otherwise the "position error 1 and 2 steps ago" entries would be
 * spaced by 1 ms instead of the ~16.7 ms the agents were trained with.
 *
 * @param pos         estimated position, world frame [m]
 * @param vel         estimated velocity, world frame [m/s]
 * @param rpy         roll, pitch, yaw [rad], right-handed maths convention
 * @param omega       angular velocity [rad/s]
 * @param target_pos  setpoint position, world frame [m]
 * @param target_vel  setpoint velocity, world frame [m/s]
 * @param obs         output, PAG_OBS_DIM entries
 */
void pagObsBuild(pag_obs_t *s,
                 const float pos[3], const float vel[3],
                 const float rpy[3], const float omega[3],
                 const float target_pos[3], const float target_vel[3],
                 float obs[PAG_OBS_DIM]);

#endif /* PAG_OBS_H */
