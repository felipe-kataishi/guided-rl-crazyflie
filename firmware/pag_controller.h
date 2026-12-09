/**
 * pag_controller.h - shared state between the controller and the bench task.
 */
#ifndef PAG_CONTROLLER_H
#define PAG_CONTROLLER_H

#include <stdbool.h>
#include <stdint.h>

/* Status bits published as the `pag.stat` log variable. */
#define PAG_ST_POLICY_ACTIVE   0x01u  /* a learned/ported controller is flying   */
#define PAG_ST_FB_NONFINITE    0x02u  /* fell back: NaN/Inf in the action        */
#define PAG_ST_FB_SETPOINT     0x04u  /* fell back: setpoint is not absolute xyz */
#define PAG_ST_SWITCH_REJECTED 0x08u  /* switch refused (too low / not built in) */
#define PAG_ST_TICK_OVERRUN    0x10u  /* policy took longer than one 1 kHz tick  */

/** True while the stock PID is driving the motors (takeoff, landing, fallback). */
bool pagControllerIsStockPid(void);

/** Cortex-M4 cycle counter, enabled once in controllerOutOfTreeInit(). */
uint32_t pagCycles(void);

#endif /* PAG_CONTROLLER_H */
