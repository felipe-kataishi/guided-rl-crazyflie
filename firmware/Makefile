# Path to a checkout of https://github.com/bitcraze/crazyflie-firmware.
# Override on the command line or in the environment:
#
#     make CRAZYFLIE_BASE=/path/to/crazyflie-firmware -j8
#
CRAZYFLIE_BASE ?= $(HOME)/crazyflie-firmware

ifeq ($(wildcard $(CRAZYFLIE_BASE)/tools/make/oot.mk),)
$(error crazyflie-firmware not found at $(CRAZYFLIE_BASE). Set CRAZYFLIE_BASE \
to your checkout, e.g. make CRAZYFLIE_BASE=/path/to/crazyflie-firmware)
endif

include $(CRAZYFLIE_BASE)/tools/make/oot.mk
