CC         ?= gcc
PKG_CONFIG ?= pkg-config
CU264_ROOT ?= ../..

FF_CFLAGS := $(shell $(PKG_CONFIG) --cflags libavcodec libavutil)
FF_LIBS   := $(shell $(PKG_CONFIG) --libs libavcodec libavutil)

all: libcu264_avbridge.a

libcu264_avbridge.a: cu264_avcodec_bridge.o
	ar rcs $@ $<

cu264_avcodec_bridge.o: cu264_avcodec_bridge.c cu264_avcodec_bridge.h $(CU264_ROOT)/include/cu264.h
	$(CC) -O3 -fPIC -Wall -Wextra -Werror -I$(CU264_ROOT)/include $(FF_CFLAGS) -c $< -o $@

clean:
	rm -f cu264_avcodec_bridge.o libcu264_avbridge.a

.PHONY: all clean
