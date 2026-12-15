# Knot-derivative splines: C library (libkdfast.so), used by ../kdsplines/fast.py.  Needs a C99 compiler only.
# -ffp-contract=off is required: fused multiply-adds would break the exact products of the powers of h.
CC       ?= cc
CFLAGS   ?= -O3 -march=native

libkdfast.so: kd_fast.c
	$(CC) $(CFLAGS) -ffp-contract=off -std=c99 -D_POSIX_C_SOURCE=199309L -shared -fPIC -o $@ $< -lm

clean:
	rm -f libkdfast.so

.PHONY: clean
