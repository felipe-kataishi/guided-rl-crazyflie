#include <math.h>
#include <string.h>

#include "pag_policy.h"

static float clipf(float v, float lo, float hi)
{
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

int pagPolicyAvailable(uint8_t variant)
{
  if (variant >= PAG_GEN_N_VARIANTS) {
    return 0;
  }
  if (variant == PAG_VAR_CF_PID) {
    return 1;  /* always available: it is the firmware's own controller */
  }
  if (variant == PAG_VAR_SIM_PID) {
    return PAG_MODEL_ENABLED(PAG_VAR_SIM_PID);
  }
  return pag_models[variant] != NULL;
}

int pagPolicyReset(pag_policy_t *p, uint8_t variant)
{
  if (!pagPolicyAvailable(variant)) {
    return -1;
  }
  memset(p, 0, sizeof(*p));
  p->variant = variant;
  p->model = (variant < PAG_GEN_N_VARIANTS) ? pag_models[variant] : NULL;
  pagObsReset(&p->obs_state);
  pagPidReset(&p->pid);
  p->pid.rate_source = PAG_RATE_SOURCE_DEFAULT;
  p->phi_scale = 1.0f;
  return 0;
}

void pagPolicySetRateSource(pag_policy_t *p, int source)
{
  p->pid.rate_source = source;
}

void pagPolicySetPhiScale(pag_policy_t *p, float scale)
{
  p->phi_scale = scale;
}

void pagPolicyObserve(pag_policy_t *p,
                      const float pos[3], const float vel[3],
                      const float rpy[3], const float omega[3],
                      const float target_pos[3], const float target_vel[3])
{
  pagObsBuild(&p->obs_state, pos, vel, rpy, omega, target_pos, target_vel, p->obs);
}

void pagPolicyGuide(pag_policy_t *p)
{
  /* A plain TD3 actor has no guide; leave the term at zero so that the timing
   * of this stage reflects what that controller actually costs. */
  if (p->model != NULL && p->model->kind == PAG_KIND_TD3) {
    memset(p->guide, 0, sizeof(p->guide));
    return;
  }
  pagPidAction(&p->pid, p->obs, p->guide);
}

void pagPolicyNetwork(pag_policy_t *p)
{
  const pag_model_t *m = p->model;

  if (m == NULL) {
    memset(p->correction, 0, sizeof(p->correction));
    return;
  }

#if PAG_NEEDS_NETWORK
  memcpy(p->nn_in, p->obs, sizeof(p->obs));
  if (m->kind == PAG_KIND_PAG) {
    /* The centered actor is conditioned on the guide action: concat([obs, a]) */
    memcpy(p->nn_in + PAG_OBS_DIM, p->guide, sizeof(p->guide));
  }
  pagNnInfer(m, p->nn_in, p->correction);
#else
  memset(p->correction, 0, sizeof(p->correction));
#endif
}

void pagPolicyCombine(pag_policy_t *p)
{
  const pag_model_t *m = p->model;

  if (m == NULL) {
    /* sim_pid: the guide *is* the action */
    memcpy(p->action, p->guide, sizeof(p->guide));
    return;
  }
  if (m->kind == PAG_KIND_TD3) {
    memcpy(p->action, p->correction, sizeof(p->correction));
    return;
  }
  const float phi = p->phi_scale * m->phi;
  for (int i = 0; i < PAG_ACT_DIM; i++) {
    p->action[i] = clipf(p->guide[i] + phi * p->correction[i], -1.0f, 1.0f);
  }
}

int pagPolicyStep(pag_policy_t *p,
                  const float pos[3], const float vel[3],
                  const float rpy[3], const float omega[3],
                  const float target_pos[3], const float target_vel[3])
{
  pagPolicyObserve(p, pos, vel, rpy, omega, target_pos, target_vel);
  pagPolicyGuide(p);
  pagPolicyNetwork(p);
  pagPolicyCombine(p);

  for (int i = 0; i < PAG_ACT_DIM; i++) {
    if (!isfinite(p->action[i])) {
      return -1;
    }
  }
  return 0;
}

void pagActionToThrust(const float action[PAG_ACT_DIM], float thrust_n[PAG_ACT_DIM])
{
  /* BaseRLAviary._preprocessAction, ActionType.SRT */
  for (int i = 0; i < PAG_ACT_DIM; i++) {
    thrust_n[i] = (action[i] + 1.0f) * 0.5f * (PAG_MAX_THRUST / 4.0f);
  }
}
