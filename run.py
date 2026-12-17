#!/usr/bin/env python3
"""nki.simulate runs kernels that the trn2 compiler rejects. Each case below passes in
nki.simulate (some even with a plausible-looking result) and fails only at compile time.

    python run.py            # CPU only: no NeuronCore needed
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
F32 = nl.float32


def sb(shape):
    return nl.ndarray(shape, F32, buffer=nl.sbuf)


@nki.jit
def output_in_hbm(x):                      # output allocated in nl.hbm instead of nl.shared_hbm
    out = nl.ndarray(x.shape, F32, buffer=nl.hbm)
    t = sb(x.shape)
    nisa.dma_copy(dst=t, src=x)
    nisa.dma_copy(dst=out, src=t)
    return out


@nki.jit
def return_sbuf_tile(x):                   # returns an SBUF tile
    t = sb(x.shape)
    nisa.dma_copy(dst=t, src=x)
    return t


@nki.jit
def overlapping_copy(x):                   # dst and src overlap inside one tile
    out = nl.ndarray(x.shape, F32, buffer=nl.shared_hbm)
    n = x.shape[1]
    t = sb(x.shape)
    nisa.dma_copy(dst=t, src=x)
    nisa.tensor_copy(dst=t[:, 1:n], src=t[:, 0:n - 1])
    nisa.dma_copy(dst=out, src=t)
    return out


@nki.jit
def tile_over_capacity(x):                 # one [128, 60000] float32 tile = 234 KiB per partition
    out = nl.ndarray((P, 8), F32, buffer=nl.shared_hbm)
    t = sb((P, 60000))
    nisa.memset(dst=t, value=1.0)
    nisa.dma_copy(dst=out, src=t[:, 0:8])
    return out


@nki.jit
def instruction_over_capacity(x):          # one instruction whose input + output exceed a partition
    out = nl.ndarray((P, 8), F32, buffer=nl.shared_hbm)
    a = sb((P, 30000))
    b = sb((P, 30000))
    nisa.memset(dst=a, value=1.0)
    nisa.tensor_scalar(dst=b, data=a, op0=nl.multiply, operand0=2.0)
    nisa.dma_copy(dst=out, src=b[:, 0:8])
    return out


@nki.jit
def gpsimd_maximum(x):                     # tensor_tensor maximum on GpSimd (also min, is_gt, is_eq)
    out = nl.ndarray(x.shape, F32, buffer=nl.shared_hbm)
    a = sb(x.shape)
    r = sb(x.shape)
    nisa.dma_copy(dst=a, src=x)
    nisa.tensor_tensor(dst=r, data1=a, data2=a, op=nl.maximum, engine=nisa.gpsimd_engine)
    nisa.dma_copy(dst=out, src=r)
    return out


CASES = [("output allocated in nl.hbm", output_in_hbm),
         ("kernel returns an SBUF tile", return_sbuf_tile),
         ("overlapping in-place tensor_copy (shift right by one)", overlapping_copy),
         ("single SBUF tile larger than a partition (234 KiB)", tile_over_capacity),
         ("one instruction's operands larger than a partition", instruction_over_capacity),
         ("tensor_tensor maximum on the GpSimd engine", gpsimd_maximum)]


def first_line(e):
    lines = [l for l in str(e).splitlines() if "error" in l.lower()] or str(e).splitlines() or [type(e).__name__]
    return f"{type(e).__name__}: {lines[0].strip()[:260]}"


def main():
    trn.header("programs nki.simulate accepts and the compiler rejects")
    x = np.arange(8, dtype=np.float32)[None, :].repeat(P, 0)
    n = 0
    for title, k in CASES:
        print(f"\n{title}")
        try:
            r = trn.simulate(k, x)
            r = r[0] if isinstance(r, tuple) else r
            sim_ok = True
            print(f"   nki.simulate : ok, row 0 = {np.asarray(r)[0, :8].tolist()}")
        except Exception as e:
            sim_ok = False
            print(f"   nki.simulate : {first_line(e)}")
        try:
            trn.compile_trn2(k, x)
            comp_ok = True
            print("   compile trn2 : ok")
        except Exception as e:
            comp_ok = False
            print(f"   compile trn2 : {first_line(e)}")
        n += sim_ok and not comp_ok
    return trn.verdict(n > 0, f"{n} of {len(CASES)} kernels pass nki.simulate and are rejected by the compiler")


if __name__ == "__main__":
    sys.exit(main())
