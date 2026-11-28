CC         ?= gcc
PKG_CONFIG ?= pkg-config
PREFIX     ?= /usr/local
CU264_ROOT ?= ../..

GST_CFLAGS := $(shell $(PKG_CONFIG) --cflags gstreamer-1.0 gstreamer-video-1.0)
GST_LIBS   := $(shell $(PKG_CONFIG) --libs gstreamer-1.0 gstreamer-video-1.0)

ifeq ($(OS),Windows_NT)
  EXT = gstcu264.dll
  LIB_FLAGS = $(CU264_ROOT)/libcu264.a -lm
else ifneq (,$(findstring mingw,$(CC)))
  EXT = gstcu264.dll
  LIB_FLAGS = $(CU264_ROOT)/libcu264.a -lm
else
  EXT = libgstcu264.so
  LIB_FLAGS = $(CU264_ROOT)/libcu264.a -ldl -lpthread -lm
  ifeq ($(shell uname -s),Linux)
    LIB_FLAGS += -Wl,--exclude-libs,libcu264.a
  endif
endif

all: $(EXT)

$(EXT): gstcu264.c $(CU264_ROOT)/include/cu264.h $(CU264_ROOT)/libcu264.a
	$(CC) -O3 -fPIC -shared -Wall -Wextra -I$(CU264_ROOT)/include $(GST_CFLAGS) $< -o $@ $(LIB_FLAGS) $(GST_LIBS)

install: $(EXT)
	install -Dm755 $(EXT) $(DESTDIR)$(PREFIX)/lib/gstreamer-1.0/$(EXT)

install-user: $(EXT)
	install -Dm755 $(EXT) "$${XDG_DATA_HOME:-$$HOME/.local/share}/gstreamer-1.0/plugins/$(EXT)"

clean:
	rm -f libgstcu264.so gstcu264.dll

.PHONY: all install install-user clean
