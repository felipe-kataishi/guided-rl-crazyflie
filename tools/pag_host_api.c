/**
 * pag_host_api.c - thin ctypes-friendly wrapper around pag_policy.
 *
 * Compiled into a host shared library by verify_c_vs_python.py so that the
 * *same* translation units that run on the Crazyflie can be driven from Python
 * and diffed against the training code.  Nothing in here is flashed.
 */
#include <string.h>

#include "pag_policy.h"

static pag_policy_t P;

int pag_host_obs_dim(void) { return PAG_OBS_DIM; }
int pag_host_act_dim(void) { return PAG_ACT_DIM; }

int pag_host_reset(int variant)
{
  return pagPolicyReset(&P, (unsigned char)variant);
}

/**
 * Match the Python guide's initial condition.  PIDControl.reset_replay() zeroes
 * last_rpy, whereas the firmware seeds it with the current attitude to avoid a
 * derivative spike when switching controller in mid-air.  Calling this with
 * zeros makes the two start from the same state.
 */
void pag_host_set_last_rpy(const float rpy[3])
{
  memcpy(P.pid.last_rpy, rpy, 3 * sizeof(float));
  P.pid.primed = 1;
}

/** PAG_RATE_FROM_ATTITUDE (what the training code does) or PAG_RATE_FROM_GYRO. */
void pag_host_set_rate_source(int source)
{
  pagPolicySetRateSource(&P, source);
}

int pag_host_step(const float pos[3], const float vel[3],
                  const float rpy[3], const float omega[3],
                  const float tpos[3], const float tvel[3],
                  float *obs_out, float *guide_out,
                  float *corr_out, float *act_out)
{
  const int rc = pagPolicyStep(&P, pos, vel, rpy, omega, tpos, tvel);

  if (obs_out)   memcpy(obs_out, P.obs, sizeof(P.obs));
  if (guide_out) memcpy(guide_out, P.guide, sizeof(P.guide));
  if (corr_out)  memcpy(corr_out, P.correction, sizeof(P.correction));
  if (act_out)   memcpy(act_out, P.action, sizeof(P.action));
  return rc;
}

/** Run only the network on a caller-supplied input vector. */
int pag_host_infer(int variant, const float *in, float *out)
{
  if (variant < 0 || variant >= PAG_GEN_N_VARIANTS || pag_models[variant] == NULL) {
    return -1;
  }
  pagNnInfer(pag_models[variant], in, out);
  return 0;
}

int pag_host_model_shape(int variant, int shape[4])
{
  if (variant < 0 || variant >= PAG_GEN_N_VARIANTS || pag_models[variant] == NULL) {
    return -1;
  }
  const pag_model_t *m = pag_models[variant];
  shape[0] = m->n_in;
  shape[1] = m->n_h1;
  shape[2] = m->n_h2;
  shape[3] = m->n_out;
  return 0;
}
