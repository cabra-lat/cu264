CC         ?= gcc
CU264_ROOT ?= ../..
OBS_INC    ?= /usr/include/obs
PREFIX     ?= /usr/local

ifeq ($(OS),Windows_NT)
  EXT = obs-cu264.dll
  LDFLAGS_OBS = $(CU264_ROOT)/libcu264.a -lm
else ifneq (,$(findstring mingw,$(CC)))
  EXT = obs-cu264.dll
  LDFLAGS_OBS = $(CU264_ROOT)/libcu264.a -lm
else
  EXT = obs-cu264.so
  LDFLAGS_OBS = $(CU264_ROOT)/libcu264.a -ldl -lpthread -lm
  ifeq ($(shell uname -s),Linux)
    LDFLAGS_OBS += -Wl,--exclude-libs,libcu264.a
  endif
endif

all: $(EXT)

obsconfig.h:
	@if [ ! -f "$(OBS_INC)/obsconfig.h" ]; then \
		printf '#pragma once\n#define OBS_INSTALL_PREFIX ""\n#define OBS_DATA_PATH ""\n' > $@; \
	fi

$(EXT): obs-cu264.c $(CU264_ROOT)/include/cu264.h $(CU264_ROOT)/libcu264.a obsconfig.h
	$(CC) -O3 -fPIC -shared -Wall -Wextra -I. -I$(CU264_ROOT)/include -I$(OBS_INC) $(EXTRA_CFLAGS) $< -o $@ $(LDFLAGS_OBS)

install: $(EXT)
	install -Dm755 $(EXT) $(DESTDIR)$(PREFIX)/lib/obs-plugins/64bit/$(EXT)

install-user: $(EXT)
	install -Dm755 $(EXT) "$${HOME}/.config/obs-studio/plugins/obs-cu264/bin/64bit/$(EXT)"

clean:
	rm -f obs-cu264.so obs-cu264.dll obsconfig.h

.PHONY: all install install-user clean
