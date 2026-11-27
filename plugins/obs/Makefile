CC         ?= gcc
CU264_ROOT ?= ../..
OBS_INC    ?= /usr/include/obs

ifeq ($(OS),Windows_NT)
  EXT = obs-cu264.dll
  LDFLAGS_OBS =
else ifneq (,$(findstring mingw,$(CC)))
  EXT = obs-cu264.dll
  LDFLAGS_OBS =
else
  EXT = obs-cu264.so
  LDFLAGS_OBS = -Wl,-rpath,'$$ORIGIN/..:$$ORIGIN/../..'
endif

all: $(EXT)

obsconfig.h:
	@if [ ! -f "$(OBS_INC)/obsconfig.h" ]; then \
		printf '#pragma once\n#define OBS_INSTALL_PREFIX ""\n#define OBS_DATA_PATH ""\n' > $@; \
	fi

$(EXT): obs-cu264.c $(CU264_ROOT)/include/cu264.h obsconfig.h
	$(CC) -O3 -fPIC -shared -Wall -Wextra -I. -I$(CU264_ROOT)/include -I$(OBS_INC) $(EXTRA_CFLAGS) $< -o $@ -L$(CU264_ROOT) -lcu264 $(LDFLAGS_OBS)

clean:
	rm -f obs-cu264.so obs-cu264.dll obsconfig.h

.PHONY: all clean
