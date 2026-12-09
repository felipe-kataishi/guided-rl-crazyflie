/**
 * pag_bench.c - app-layer entry point and the bench-top inference benchmark.
 *
 * In flight, pag_controller.c already times every policy tick, but those
 * samples are taken inside the 1 kHz stabilizer loop and are therefore exposed
 * to whatever else the scheduler is doing.  This file adds a second, cleaner
 * measurement: with the motors locked out, each inference runs inside a
 * critical section so nothing can preempt it, and a few thousand samples are
 * reduced to min / mean / max.
 *
 * Use the two together: the bench figure is the cost of the algorithm, the
 * in-flight figure is what it costs in the real control loop.
 */
#include <math.h>
#include <stdbool.h>
#include <string.h>

#include "FreeRTOS.h"
#include "task.h"

#include "app.h"
#include "log.h"
#include "param.h"
#include "supervisor.h"

#define DEBUG_MODULE "PAGBENCH"
#include "debug.h"

#include "pag_config.h"
#include "pag_controller.h"
#include "pag_policy.h"

/* ------------------------------------------------------------------------ */
/* Parameters / logs                                                         */
/* ------------------------------------------------------------------------ */
static uint8_t benchRequest = 0;    /* variant id + 1; 0 means idle          */
static uint16_t benchIters = 2000;
static uint8_t benchVariant = 0;
static uint16_t benchProgress = 0;  /* last iteration started, survives a reboot
                                     * only in the host's log -- but that is
                                     * exactly when you want to know it */
static uint8_t benchDone = 0;
static uint8_t benchError = 0;      /* see PAGB_ERR_* below                  */

#define PAGB_ERR_NONE        0
#define PAGB_ERR_FLYING      1  /* the drone is in the air                   */
#define PAGB_ERR_NOT_BUILT   2  /* variant not compiled into this image      */
#define PAGB_ERR_POLICY_LIVE 3  /* a policy is selected, set pag.ctrl = 0    */
#define PAGB_ERR_NO_TIMER    4  /* DWT cycle counter is not counting         */

/*
 * Why this loop is so careful.
 *
 * Two independent mechanisms will reboot a Crazyflie whose stabilizer task is
 * not getting its share of the CPU, and an inference benchmark in the app task
 * trips both if written naively:
 *
 *  1. rateSupervisorTask() in stabilizer.c calls ASSERT(false) -- deliberately,
 *     "for safety, to ensure motor shutdown" -- if the stabilizer loop fails to
 *     signal it within 2 s.  Masking interrupts around each inference
 *     (taskENTER_CRITICAL) blocks the sensor interrupt the loop waits on, so
 *     that is exactly what happens.  Hence: no critical section here.  The
 *     minimum over a few thousand samples is the uncontended cost anyway; the
 *     mean simply includes whatever preempted it.
 *
 *  2. The independent watchdog times out after 100-353 ms and is reloaded from
 *     exactly one place: vApplicationIdleHook() in system.c, i.e. the idle task
 *     at priority 0.  The app task runs above it, so the loop has to block --
 *     vTaskDelay, not taskYIELD -- often enough for idle to be scheduled.
 *
 * The yield is triggered by an iteration count *or* a cycle budget, whichever
 * comes first.  The count alone would not bound the time for a slow model; the
 * budget alone would never fire if the cycle counter were dead, which is the
 * kind of single point of failure that produces a mystery reboot.
 */
#define PAGB_YIELD_ITERS  8                    /* ... or this many iterations */
#define PAGB_YIELD_CYCLES (PAG_CPU_HZ / 200u)  /* 5 ms of compute ...         */
#define PAGB_YIELD_MS     5                    /* ... then step aside for 5 ms */
static uint32_t benchCount = 0;
static float benchUsMin, benchUsMean, benchUsMax;
static float benchUsObs, benchUsGuide, benchUsNn;

static pag_policy_t benchPolicy;

/* ------------------------------------------------------------------------ */
/* Synthetic hover-like observation                                          */
/* ------------------------------------------------------------------------ */
/*
 * The inputs are jittered every iteration.  tanhf() is not constant time -- it
 * branches on the magnitude of its argument -- so feeding a single frozen
 * vector would measure one specific path through libm rather than the mix a
 * flight actually produces.
 */
static uint32_t rngState = 0x2545F491u;

static float frand(void)
{
  rngState = rngState * 1664525u + 1013904223u;
  return (float)((rngState >> 8) & 0xFFFFu) / 32768.0f - 1.0f;  /* [-1, 1) */
}

static void benchSample(float pos[3], float vel[3], float rpy[3], float omega[3],
                        float tpos[3], float tvel[3])
{
  tpos[0] = 0.0f; tpos[1] = 0.0f; tpos[2] = 1.0f;   /* 1 m hover */
  tvel[0] = tvel[1] = tvel[2] = 0.0f;

  pos[0] = 0.05f * frand();
  pos[1] = 0.05f * frand();
  pos[2] = 1.0f + 0.05f * frand();
  vel[0] = 0.10f * frand();
  vel[1] = 0.10f * frand();
  vel[2] = 0.10f * frand();
  rpy[0] = 0.05f * frand();
  rpy[1] = 0.05f * frand();
  rpy[2] = 0.10f * frand();
  omega[0] = 0.20f * frand();
  omega[1] = 0.20f * frand();
  omega[2] = 0.20f * frand();
}

/* ------------------------------------------------------------------------ */
/* Benchmark                                                                 */
/* ------------------------------------------------------------------------ */
static void runBench(uint8_t variant, uint16_t iters)
{
  benchDone = 0;
  benchError = PAGB_ERR_NONE;

  /* The only state that actually matters is "in the air": each iteration masks
   * interrupts, which is fine while the drone is on the table but not while it
   * is flying.  Do NOT test supervisorAreMotorsAllowedToRun() here -- it is
   * already true in supervisorStateReadyToFly, i.e. for a perfectly idle drone
   * sitting on the bench, and with auto-arming supervisorIsArmed() is no help
   * either. */
  if (supervisorIsFlying()) {
    benchError = PAGB_ERR_FLYING;
    DEBUG_PRINT("refused: the drone is flying\n");
    return;
  }
  if (!pagControllerIsStockPid()) {
    benchError = PAGB_ERR_POLICY_LIVE;
    DEBUG_PRINT("refused: set pag.ctrl = 0 first\n");
    return;
  }
  if (pagPolicyReset(&benchPolicy, variant) != 0) {
    benchError = PAGB_ERR_NOT_BUILT;
    DEBUG_PRINT("variant %u is not in this build\n", variant);
    return;
  }

  /* The whole loop is driven by the cycle counter; if it is not running there
   * is nothing to measure, and the cycle-based yield would never fire. */
  const uint32_t probe0 = pagCycles();
  vTaskDelay(M2T(2));
  if (pagCycles() == probe0) {
    benchError = PAGB_ERR_NO_TIMER;
    DEBUG_PRINT("DWT cycle counter is not running\n");
    return;
  }

  uint32_t cmin = 0xFFFFFFFFu, cmax = 0;
  uint64_t csum = 0, csumObs = 0, csumGuide = 0, csumNn = 0;
  uint32_t n = 0;
  uint32_t cyclesSinceYield = 0;
  uint16_t itersSinceYield = 0;

  for (uint16_t i = 0; i < iters; i++) {
    float pos[3], vel[3], rpy[3], omega[3], tpos[3], tvel[3];
    benchSample(pos, vel, rpy, omega, tpos, tvel);
    benchProgress = i;

    const uint32_t t0 = pagCycles();
    pagPolicyObserve(&benchPolicy, pos, vel, rpy, omega, tpos, tvel);
    const uint32_t t1 = pagCycles();
    pagPolicyGuide(&benchPolicy);
    const uint32_t t2 = pagCycles();
    pagPolicyNetwork(&benchPolicy);
    const uint32_t t3 = pagCycles();
    pagPolicyCombine(&benchPolicy);
    const uint32_t t4 = pagCycles();

    const uint32_t total = t4 - t0;
    if (total < cmin) cmin = total;
    if (total > cmax) cmax = total;
    csum += total;
    csumObs += (t1 - t0);
    csumGuide += (t2 - t1);
    csumNn += (t3 - t2);
    n++;

    cyclesSinceYield += total;
    itersSinceYield++;
    if (cyclesSinceYield >= PAGB_YIELD_CYCLES ||
        itersSinceYield >= PAGB_YIELD_ITERS) {
      cyclesSinceYield = 0;
      itersSinceYield = 0;
      vTaskDelay(M2T(PAGB_YIELD_MS));  /* let the idle task feed the watchdog */
    }
  }

  const float usPerCycle = 1e6f / (float)PAG_CPU_HZ;
  benchCount = n;
  benchVariant = variant;
  benchUsMin = (float)cmin * usPerCycle;
  benchUsMax = (float)cmax * usPerCycle;
  benchUsMean = (float)((double)csum / (double)n) * usPerCycle;
  benchUsObs = (float)((double)csumObs / (double)n) * usPerCycle;
  benchUsGuide = (float)((double)csumGuide / (double)n) * usPerCycle;
  benchUsNn = (float)((double)csumNn / (double)n) * usPerCycle;
  benchDone = 1;

  /* Integers only: the firmware links newlib-nano without -u _printf_float,
   * so %f prints nothing useful and costs a lot of stack in a task with a
   * 1.6 kB one.  The microsecond figures are published as log variables, which
   * is how the host reads them anyway. */
  DEBUG_PRINT("v%u n=%u cycles min=%u avg=%u max=%u\n",
              (unsigned)variant, (unsigned)n, (unsigned)cmin,
              (unsigned)(csum / n), (unsigned)cmax);
}

void appMain(void)
{
  DEBUG_PRINT("PAG benchmark app ready (build variant %d)\n", PAG_VARIANT);

  while (1) {
    vTaskDelay(M2T(100));
    if (benchRequest != 0) {
      const uint8_t variant = benchRequest - 1;
      benchRequest = 0;
      runBench(variant, benchIters);
    }
  }
}

PARAM_GROUP_START(pagb)
/** @brief Write variant_id+1 to benchmark it on the bench (motors must be off) */
PARAM_ADD(PARAM_UINT8, run, &benchRequest)
/** @brief Iterations per benchmark run */
PARAM_ADD(PARAM_UINT16, iters, &benchIters)
PARAM_GROUP_STOP(pagb)

LOG_GROUP_START(pagb)
/** @brief 1 when the last run finished */
LOG_ADD(LOG_UINT8, done, &benchDone)
/** @brief 0 ok, 1 flying, 2 variant not in build, 3 pag.ctrl != 0, 4 no timer */
LOG_ADD(LOG_UINT8, err, &benchError)
/** @brief Variant of the last run */
LOG_ADD(LOG_UINT8, var, &benchVariant)
/** @brief Iteration currently being run -- tells you where a reboot happened */
LOG_ADD(LOG_UINT16, prog, &benchProgress)
/** @brief Samples in the last run */
LOG_ADD(LOG_UINT32, n, &benchCount)
/** @brief Fastest inference [us] - the uncontended cost */
LOG_ADD(LOG_FLOAT, usMin, &benchUsMin)
/** @brief Mean inference [us] */
LOG_ADD(LOG_FLOAT, usMean, &benchUsMean)
/** @brief Slowest inference [us] */
LOG_ADD(LOG_FLOAT, usMax, &benchUsMax)
/** @brief Mean time in the observation builder [us] */
LOG_ADD(LOG_FLOAT, usObs, &benchUsObs)
/** @brief Mean time in the PID guide [us] */
LOG_ADD(LOG_FLOAT, usGde, &benchUsGuide)
/** @brief Mean time in the network [us] */
LOG_ADD(LOG_FLOAT, usNn, &benchUsNn)
LOG_GROUP_STOP(pagb)
