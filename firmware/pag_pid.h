/**
 * pag_pid.h - C port of gym_pybullet_drones/envs/expert/PIDController.py
 *
 * This is the *guide* of the PAG architecture, and on its own it is the
 * "PID alone" condition of the benchmark.  Like the Python original it reads
 * the normalised observation vector (not the raw state) and returns four
 * normalised single-rotor thrusts in [-1, 1].
 */
#ifndef PAG_PID_H
#define PAG_PID_H

#include "pag_config.h"

typedef struct {
  float integral_pos_e[3];
  float integral_rpy_e[3];
  float last_rpy[3];
  int   primed;       /* 0 until last_rpy has been seeded, see pagPidAction() */
  int   rate_source;  /* PAG_RATE_FROM_ATTITUDE or PAG_RATE_FROM_GYRO */
} pag_pid_t;

#if PAG_NEEDS_GUIDE

void pagPidReset(pag_pid_t *s);

/**
 * One guide step.
 *
 * @param obs     normalised observation, PAG_OBS_DIM entries
 * @param action  output, 4 normalised rotor thrusts in [-1, 1]
 */
void pagPidAction(pag_pid_t *s, const float obs[PAG_OBS_DIM],
                  float action[PAG_ACT_DIM]);

#else /* guide compiled out (TD3-only or stock-PID-only image) */

static inline void pagPidReset(pag_pid_t *s) { (void)s; }

static inline void pagPidAction(pag_pid_t *s, const float obs[PAG_OBS_DIM],
                                float action[PAG_ACT_DIM])
{
  (void)s;
  (void)obs;
  for (int i = 0; i < PAG_ACT_DIM; i++) {
    action[i] = 0.0f;
  }
}

#endif

#endif /* PAG_PID_H */
