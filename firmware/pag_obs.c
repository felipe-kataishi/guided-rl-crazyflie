#include <math.h>
#include <string.h>

#include "pag_obs.h"

static float clipf(float v, float lo, float hi)
{
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

void pagObsReset(pag_obs_t *s)
{
  memset(s->hist, 0, sizeof(s->hist));
}

void pagObsBuild(pag_obs_t *s,
                 const float pos[3], const float vel[3],
                 const float rpy[3], const float omega[3],
                 const float target_pos[3], const float target_vel[3],
                 float obs[PAG_OBS_DIM])
{
  float err[PAG_PAST_ERR_DIM];

  /* 0..2 - normalised position error.  MAX_Z equals MAX_XY in the environment,
   * so the z axis uses the same scale as x and y. */
  err[0] = clipf(target_pos[0] - pos[0], -PAG_MAX_XY, PAG_MAX_XY) / PAG_MAX_XY;
  err[1] = clipf(target_pos[1] - pos[1], -PAG_MAX_XY, PAG_MAX_XY) / PAG_MAX_XY;
  err[2] = clipf(target_pos[2] - pos[2], -PAG_MAX_Z, PAG_MAX_Z) / PAG_MAX_Z;
  obs[0] = err[0];
  obs[1] = err[1];
  obs[2] = err[2];

  /* 3..5 - attitude.  Yaw is divided by pi without clipping, as in the env. */
  obs[3] = clipf(rpy[0], -PAG_MAX_PITCH_ROLL, PAG_MAX_PITCH_ROLL) / PAG_MAX_PITCH_ROLL;
  obs[4] = clipf(rpy[1], -PAG_MAX_PITCH_ROLL, PAG_MAX_PITCH_ROLL) / PAG_MAX_PITCH_ROLL;
  obs[5] = rpy[2] / (float)M_PI;

  /* 6..8 - linear velocity */
  obs[6] = clipf(vel[0], -PAG_MAX_LIN_VEL, PAG_MAX_LIN_VEL) / PAG_MAX_LIN_VEL;
  obs[7] = clipf(vel[1], -PAG_MAX_LIN_VEL, PAG_MAX_LIN_VEL) / PAG_MAX_LIN_VEL;
  obs[8] = clipf(vel[2], -PAG_MAX_LIN_VEL, PAG_MAX_LIN_VEL) / PAG_MAX_LIN_VEL;

  /* 9..11 - angular velocity */
  obs[9]  = clipf(omega[0], -PAG_MAX_ANG_VEL, PAG_MAX_ANG_VEL) / PAG_MAX_ANG_VEL;
  obs[10] = clipf(omega[1], -PAG_MAX_ANG_VEL, PAG_MAX_ANG_VEL) / PAG_MAX_ANG_VEL;
  obs[11] = clipf(omega[2], -PAG_MAX_ANG_VEL, PAG_MAX_ANG_VEL) / PAG_MAX_ANG_VEL;

  /* 12..17 - the two previous errors, oldest first.  Read before the push, so
   * that this step's error only shows up in the next observation. */
  for (int k = 0; k < PAG_ERR_HISTORY; k++) {
    for (int i = 0; i < PAG_PAST_ERR_DIM; i++) {
      obs[12 + k * PAG_PAST_ERR_DIM + i] = s->hist[k][i];
    }
  }
  for (int k = 0; k < PAG_ERR_HISTORY - 1; k++) {
    memcpy(s->hist[k], s->hist[k + 1], sizeof(s->hist[k]));
  }
  memcpy(s->hist[PAG_ERR_HISTORY - 1], err, sizeof(err));

  /* 18..23 - target position and velocity.  The environment clips these to
   * ±MAX_XY / ±MAX_LIN_VEL *after* dividing by the same constant, which is a
   * no-op for any reachable setpoint, so no clip is applied here either. */
  obs[18] = target_pos[0] / PAG_MAX_XY;
  obs[19] = target_pos[1] / PAG_MAX_XY;
  obs[20] = target_pos[2] / PAG_MAX_XY;
  obs[21] = target_vel[0] / PAG_MAX_LIN_VEL;
  obs[22] = target_vel[1] / PAG_MAX_LIN_VEL;
  obs[23] = target_vel[2] / PAG_MAX_LIN_VEL;
}
