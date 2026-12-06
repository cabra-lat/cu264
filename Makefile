CC      ?= gcc
AR      ?= ar
CFLAGS  ?= -O3 -Wall -Wextra -Iinclude
PYTHON  ?= python3

VERSION   = 0.3.0
SOVERSION = 0
PREFIX   ?= /usr/local
BINDIR   ?= $(PREFIX)/bin
LIBDIR   ?= $(PREFIX)/lib
INCDIR   ?= $(PREFIX)/include
PKGDIR   ?= $(LIBDIR)/pkgconfig

SRCS = src/cu264_common.c src/cu264_enc.c src/cu264_dec.c
OBJS = $(SRCS:.c=.o)
DEPS = include/cu264.h src/cu264_cuda.h src/cu264_tables.h src/cu264_cabac_tables.h src/cu264_cabac.h src/cu264_ptx.h

ifeq ($(OS),Windows_NT)
  TARGET ?= windows
else ifneq (,$(findstring mingw,$(CC)))
  TARGET ?= windows
else ifneq (,$(findstring windows,$(CC)))
  TARGET ?= windows
else
  TARGET ?= posix
endif

ifeq ($(TARGET),windows)
LDFLAGS    ?= -lm
DLL         = cu264.dll
IMPLIB      = libcu264.dll.a
DLL_OBJS    = $(SRCS:.c=.dll.o)
CLI         = cu264.exe
LIB_PRIVATE = -lm
ALL_TARGETS = $(DLL) $(IMPLIB) libcu264.a $(CLI)

all: $(ALL_TARGETS)

%.o: %.c $(DEPS)
	$(CC) $(CFLAGS) -c $< -o $@

%.dll.o: %.c $(DEPS)
	$(CC) $(CFLAGS) -DCU264_BUILD_SHARED -c $< -o $@

$(DLL): $(DLL_OBJS)
	$(CC) -shared $(DLL_OBJS) -o $@ -Wl,--out-implib,$(IMPLIB) $(LDFLAGS)

$(IMPLIB): $(DLL)
	@test -f $@

libcu264.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

$(CLI): tools/cu264_cli.c libcu264.a
	$(CC) $(CFLAGS) tools/cu264_cli.c libcu264.a -o $@ $(LDFLAGS)

install: all
	install -Dm755 $(CLI) $(DESTDIR)$(BINDIR)/$(CLI)
	install -Dm755 $(DLL) $(DESTDIR)$(BINDIR)/$(DLL)
	install -Dm644 $(IMPLIB) $(DESTDIR)$(LIBDIR)/$(IMPLIB)
	install -Dm644 libcu264.a $(DESTDIR)$(LIBDIR)/libcu264.a
	install -Dm644 include/cu264.h $(DESTDIR)$(INCDIR)/cu264.h
	install -d $(DESTDIR)$(PKGDIR)
	printf '%s\n' \
		'prefix=$(PREFIX)' \
		'exec_prefix=$${prefix}' \
		'libdir=$(LIBDIR)' \
		'includedir=$(INCDIR)' \
		'' \
		'Name: cu264' \
		'Description: Standalone CUDA compute H.264 Constrained Baseline encoder and decoder' \
		'Version: $(VERSION)' \
		'Libs: -L$${libdir} -lcu264' \
		'Libs.private: $(LIB_PRIVATE)' \
		'Cflags: -I$${includedir}' \
		> $(DESTDIR)$(PKGDIR)/cu264.pc

uninstall:
	rm -f $(DESTDIR)$(BINDIR)/$(CLI) $(DESTDIR)$(BINDIR)/$(DLL) \
		$(DESTDIR)$(LIBDIR)/$(IMPLIB) $(DESTDIR)$(LIBDIR)/libcu264.a \
		$(DESTDIR)$(INCDIR)/cu264.h $(DESTDIR)$(PKGDIR)/cu264.pc
else
CC_CFLAGS   = -fPIC $(CFLAGS)
LDFLAGS    ?= -ldl -lpthread -lm
SONAME      = libcu264.so.$(SOVERSION)
SOLIB       = libcu264.so.$(VERSION)
CLI         = cu264
LIB_PRIVATE = -ldl -lpthread -lm
ALL_TARGETS = libcu264.so libcu264.a $(CLI)

all: $(ALL_TARGETS)

%.o: %.c $(DEPS)
	$(CC) $(CC_CFLAGS) -c $< -o $@

$(SOLIB): $(OBJS)
	$(CC) -shared -Wl,-soname,$(SONAME) $(OBJS) -o $@ $(LDFLAGS)

$(SONAME): $(SOLIB)
	ln -sf $(SOLIB) $@

libcu264.so: $(SONAME)
	ln -sf $(SONAME) $@

libcu264.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

$(CLI): tools/cu264_cli.c libcu264.a
	$(CC) $(CC_CFLAGS) tools/cu264_cli.c libcu264.a -o $@ $(LDFLAGS)

install: all
	install -Dm755 $(CLI) $(DESTDIR)$(BINDIR)/$(CLI)
	install -Dm755 $(SOLIB) $(DESTDIR)$(LIBDIR)/$(SOLIB)
	ln -sf $(SOLIB) $(DESTDIR)$(LIBDIR)/$(SONAME)
	ln -sf $(SONAME) $(DESTDIR)$(LIBDIR)/libcu264.so
	install -Dm644 libcu264.a $(DESTDIR)$(LIBDIR)/libcu264.a
	install -Dm644 include/cu264.h $(DESTDIR)$(INCDIR)/cu264.h
	install -d $(DESTDIR)$(PKGDIR)
	printf '%s\n' \
		'prefix=$(PREFIX)' \
		'exec_prefix=$${prefix}' \
		'libdir=$(LIBDIR)' \
		'includedir=$(INCDIR)' \
		'' \
		'Name: cu264' \
		'Description: Standalone CUDA compute H.264 Constrained Baseline encoder and decoder' \
		'Version: $(VERSION)' \
		'Libs: -L$${libdir} -lcu264' \
		'Libs.private: $(LIB_PRIVATE)' \
		'Cflags: -I$${includedir}' \
		> $(DESTDIR)$(PKGDIR)/cu264.pc

uninstall:
	rm -f $(DESTDIR)$(BINDIR)/$(CLI) $(DESTDIR)$(LIBDIR)/libcu264.so \
		$(DESTDIR)$(LIBDIR)/$(SONAME) $(DESTDIR)$(LIBDIR)/$(SOLIB) \
		$(DESTDIR)$(LIBDIR)/libcu264.a \
		$(DESTDIR)$(INCDIR)/cu264.h $(DESTDIR)$(PKGDIR)/cu264.pc
endif

ptx:
	$(PYTHON) tools/compile_ptx.py

test: all
	$(PYTHON) tests/test_cu264.py

bench-livestream: all
	$(PYTHON) tools/bench_livestream.py

clean:
	rm -f $(SRCS:.c=.o) $(SRCS:.c=.dll.o) libcu264.so libcu264.so.$(SOVERSION) \
		libcu264.so.$(VERSION) libcu264.a cu264 cu264.dll libcu264.dll.a cu264.exe

.PHONY: all install uninstall ptx test bench-livestream clean
