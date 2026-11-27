CC         ?= gcc
PKG_CONFIG ?= pkg-config
PREFIX     ?= /usr/local
CU264_ROOT ?= ../..

GST_CFLAGS := $(shell $(PKG_CONFIG) --cflags gstreamer-1.0 gstreamer-video-1.0)
GST_LIBS   := $(shell $(PKG_CONFIG) --libs gstreamer-1.0 gstreamer-video-1.0)

ifeq ($(OS),Windows_NT)
  EXT = gstcu264.dll
  LIB_FLAGS = -L$(CU264_ROOT) -lcu264
else ifneq (,$(findstring mingw,$(CC)))
  EXT = gstcu264.dll
  LIB_FLAGS = -L$(CU264_ROOT) -lcu264
else
  EXT = libgstcu264.so
  LIB_FLAGS = -L$(CU264_ROOT) -lcu264 -Wl,-rpath,'$$ORIGIN/..:$$ORIGIN/../..'
endif

all: $(EXT)

$(EXT): gstcu264.c $(CU264_ROOT)/include/cu264.h
	$(CC) -O3 -fPIC -shared -Wall -Wextra -I$(CU264_ROOT)/include $(GST_CFLAGS) $< -o $@ $(LIB_FLAGS) $(GST_LIBS)

install: $(EXT)
	install -Dm755 $(EXT) $(DESTDIR)$(PREFIX)/lib/gstreamer-1.0/$(EXT)

clean:
	rm -f libgstcu264.so gstcu264.dll

.PHONY: all install clean
