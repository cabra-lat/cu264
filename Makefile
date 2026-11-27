CC      ?= gcc
AR      ?= ar
CFLAGS  ?= -O3 -Wall -Wextra -fPIC -Iinclude
LDFLAGS ?= -ldl -lpthread -lm
PYTHON  ?= python3

VERSION   = 0.2.0
SOVERSION = 0
PREFIX   ?= /usr/local
BINDIR   ?= $(PREFIX)/bin
LIBDIR   ?= $(PREFIX)/lib
INCDIR   ?= $(PREFIX)/include
PKGDIR   ?= $(LIBDIR)/pkgconfig

SRCS      = src/cu264_common.c src/cu264_enc.c src/cu264_dec.c
OBJS      = $(SRCS:.c=.o)
SONAME    = libcu264.so.$(SOVERSION)
SOLIB     = libcu264.so.$(VERSION)

all: libcu264.so libcu264.a cu264

%.o: %.c include/cu264.h src/cu264_cuda.h src/cu264_tables.h src/cu264_ptx.h
	$(CC) $(CFLAGS) -c $< -o $@

$(SOLIB): $(OBJS)
	$(CC) -shared -Wl,-soname,$(SONAME) $(OBJS) -o $@ $(LDFLAGS)

$(SONAME): $(SOLIB)
	ln -sf $(SOLIB) $@

libcu264.so: $(SONAME)
	ln -sf $(SONAME) $@

libcu264.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

cu264: tools/cu264_cli.c libcu264.a
	$(CC) $(CFLAGS) tools/cu264_cli.c libcu264.a -o $@ $(LDFLAGS)

install: all
	install -Dm755 cu264 $(DESTDIR)$(BINDIR)/cu264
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
		'Libs.private: -ldl -lpthread -lm' \
		'Cflags: -I$${includedir}' \
		> $(DESTDIR)$(PKGDIR)/cu264.pc

uninstall:
	rm -f $(DESTDIR)$(BINDIR)/cu264 $(DESTDIR)$(LIBDIR)/libcu264.so \
		$(DESTDIR)$(LIBDIR)/$(SONAME) $(DESTDIR)$(LIBDIR)/$(SOLIB) \
		$(DESTDIR)$(LIBDIR)/libcu264.a \
		$(DESTDIR)$(INCDIR)/cu264.h $(DESTDIR)$(PKGDIR)/cu264.pc

ptx:
	$(PYTHON) tools/compile_ptx.py

test: all
	$(PYTHON) tests/test_cu264.py

clean:
	rm -f $(OBJS) libcu264.so $(SONAME) $(SOLIB) libcu264.a cu264

.PHONY: all install uninstall ptx test clean
