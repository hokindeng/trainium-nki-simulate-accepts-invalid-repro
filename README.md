# nki.simulate runs programs the compiler rejects (six cases)

**Area:** simulator · **Status:** reproduces on the latest Neuron releases (2026-12-17) · **Run time:** under a minute

Six kernels that `nki.simulate` runs (four with a plausible result) and the trn2 compiler rejects: output allocated in `nl.hbm`; returning an SBUF tile; an overlapping in-place `tensor_copy`; a single SBUF tile larger than a partition; one instruction whose operands exceed a partition; `tensor_tensor` max/min/compare on GpSimd. Three of the compiler messages are tagged `[INTERNAL_ERROR]`, one says "Unhandled exception ... Please open a support ticket", although each is a user error.

## Expected

`nki.simulate` should apply the same checks as the compiler (memory kinds, capacity, overlap, engine support), and these compiler messages should be user diagnostics, not internal errors.

## Why it matters

Development in `nki.simulate` on a CPU machine gives no signal that a kernel cannot be built for the device.

## Run

CPU only: the compiler and nki.simulate are enough, no NeuronCore needed.

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com \
    nki==0.8.0 neuronx-cc==2.29.16866.0 nrtpy==2.36.8 numpy
python run.py
```

The last line is `VERDICT: REPRODUCED` or `VERDICT: NOT REPRODUCED`. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (the kernel and the check), `trn.py` (small helpers: compile once, run in `nki.simulate`, in the compiled-program simulation and on the device). `trn.py` uses private names of nki 0.8.0 to compile without executing; it is the only file to adapt on another release.

## Output on trn2

```text
programs nki.simulate accepts and the compiler rejects

output allocated in nl.hbm
   nki.simulate : ok, row 0 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
   compile trn2 : RuntimeError: note: <unknown>:0: error: 'nisa.func' op BIR entry argument #1 must be a shared_hbm memref

kernel returns an SBUF tile
   nki.simulate : ok, row 0 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
   compile trn2 : RuntimeError: note: <unknown>:0: error: 'nisa.func' op function argument #1 must be an hbm or shared_hbm memref

overlapping in-place tensor_copy (shift right by one)
   nki.simulate : ok, row 0 = [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
   compile trn2 : NCCError: (TensorCopy: I-1)Source Kernel "__main__.overlapping_copy"File "run.py",line 44 [INTERNAL_ERROR] [NCC_IBVF029] Invalid in-place write at I-1: _mem_0 and _mem_0 overlap in memory, and read is not guaranteed to complete before write at overlapping locatio

single SBUF tile larger than a partition (234 KiB)
   nki.simulate : ok, row 0 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
   compile trn2 : NCCError: [INTERNAL_ERROR] [NCC_INLA001] Unhandled exception with message: Allocated memory out of bound {_mem_0}@SB<0,0>(128x240000)#Internal DebugInfo: <_mem_0||[128, 60000]> - Please open a support ticket at https://github.com/aws-neuron/aws-neuron-sdk/issues/new. Yo

one instruction's operands larger than a partition
   nki.simulate : ok, row 0 = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
   compile trn2 : NCCError: (TensorScalarPtr: I-1)Source Kernel "__main__.instruction_over_capacity"File "run.py",line 64 [INTERNAL_ERROR] [NCC_IBIR229] State buffer allocation failed: total size of tensors that need to be allocated in state buffer to execute I-1 exceeds state buf

tensor_tensor maximum on the GpSimd engine
   nki.simulate : ok, row 0 = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
   compile trn2 : RuntimeError: note: run.py:75:5: error: 'nisa.tensor_tensor_arith' op cannot run on engine gpsimd: a float TensorTensor 'max' has no GpSimd datapath; only add, subtract and multiply are supported there

VERDICT: REPRODUCED -- 6 of 6 kernels pass nki.simulate and are rejected by the compiler
```

Full log: [`results/2026-12-17_trn2.log`](results/2026-12-17_trn2.log).

## Environment

| | |
|---|---|
| Instance | trn2.48xlarge, one NeuronCore, `NEURON_LOGICAL_NC_CONFIG=1` (also seen on trn2.3xlarge, 2026-12-10) |
| OS / driver | Ubuntu 24.04.5, aws-neuronx-dkms 2.32.6.0 |
| Packages | nki 0.8.0, neuronx-cc 2.29.16866.0, nrtpy 2.36.8, libnrt 2.36.8, numpy 2.5.5, Python 3.12.3 |

These are the newest releases on pip.repos.neuron.amazonaws.com as of 2026-12-17.

## Context

Found while writing numerical NKI kernels for Trainium2. Reported to the AWS Neuron team.

Author: Hokin Deng <hokinxqdeng@gmail.com> · License: Apache-2.0
