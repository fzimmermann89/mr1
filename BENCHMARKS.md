# Benchmarks

Measured with `benchmarks/benchmark.py` (the script documents phantom, sequences and timing): median of
10 calls of `mr1.pdg.execute` on a fixed plan, after warm-up calls that compile the kernels and capture
the CUDA graphs. "+ backward" is forward plus the gradient of `|signal|²` with respect to the T2 of every
voxel. Machine: NVIDIA RTX A6000, 64 hardware threads (32 used by PyTorch), PyTorch 2.14.1 + CUDA 12.6.

```bash
python benchmarks/benchmark.py                          # CUDA, 128 x 128
python benchmarks/benchmark.py --device cpu             # CPU, 64 x 64, 32 threads
python benchmarks/benchmark.py --coils 8                # several receive coils
python benchmarks/benchmark.py --pulses shaped          # finite pulses (the default of `execute`)
```

The targets were set on the events and graph of earlier MRzero benchmarks. Here the graph is the one of
this prepass with the default `Pruning()`, on a disk phantom with 63 % of the grid filled (10160 voxels at
128², 2545 at 64²), one coil and instantaneous pulses. The tables list the graph sizes so that the numbers can be put in relation.

## Targets

GPU, 128 x 128:

| sequence | repetitions | states | measured states | readout pairs | plan [s] | forward [ms] | + backward [ms] | target [ms] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FLASH | 128 | 1039 | 128 | 16384 | 0.10 | 8.9 | 15.6 | 15 / 45 |
| bSSFP | 139 | 5868 | 3465 | 443520 | 0.17 | 78.7 | 158.8 | 200 / 700 |
| TSE | 129 | 217 | 42 | 5376 | 0.02 | 5.8 | 13.6 | 10 / 30 |
| EPI | 1 | 3 | 1 | 16384 | 0.00 | 4.6 | 8.2 | 6 / 10 |

CPU (32 threads), 64 x 64:

| sequence | repetitions | states | measured states | readout pairs | plan [s] | forward [ms] | + backward [ms] | target [ms] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FLASH | 64 | 774 | 64 | 4096 | 0.02 | 53.6 | 117.2 | 50 / 150 |
| bSSFP | 75 | 5266 | 3312 | 211968 | 0.05 | 904 | 1570 | - |
| TSE | 65 | 161 | 42 | 2688 | 0.01 | 25.2 | 68.8 | - |
| EPI | 1 | 3 | 1 | 4096 | 0.00 | 4.7 | 12.1 | - |

All GPU targets are met, with one and with eight coils. On the CPU, FLASH forward is 7 % above its target
and forward + backward is met; the machine was shared (load average 4 to 8), so CPU numbers vary by tens
of percent. What the profile showed, and what was changed:

- The readout dominated (bSSFP: 213 of 228 ms forward). Storing the weighted values of a block for a
  matrix product with the coils costs memory traffic: 40 ps per (pair, voxel) against 15 ps for a kernel
  that only sums. A broadcast over a coil axis sums without storing for one coil only (141 ps with
  eight). A Python loop over the coils inside the kernel compiles to one kernel that computes every weight
  once: 15 ps for one and for eight coils. Beyond about 16 coils the compiler splits the kernel (850 ps
  with 32), so a kernel call handles `COIL_CHUNK = 8` coils: 32 coils take 23 / 46 ms on EPI.
- The adjoint computed the gradients per pair (sequence timing and moments) and per voxel in every call.
  They are now two kernels, and autograd's `needs_input_grad` decides which run.
- On the CPU, `index_add` in the loop handled one edge at a time (65 of 88 ms for FLASH). An element-wise
  `scatter_add` along the same edge list takes 29 ms. Padded tables of the sources of every state (a
  gather) would bring the loop to about 13 ms and FLASH forward under its target, at the price of a
  second representation of the edges; this was not added.

"plan" is the prepass for one tissue times three B1 values plus
the plan tensors; it is not part of the other columns. The first call of a plan additionally compiles the
kernels (seconds; `torch.compile` caches them on disk) and captures the CUDA graphs.

## Variants

GPU, 128 x 128, forward / forward + backward [ms]:

| sequence | 1 coil | 8 coils | 1 coil, shaped pulses |
| --- | --- | --- | --- |
| FLASH | 8.9 / 15.6 | 8.5 / 18.9 | 10.0 / 17.9 |
| bSSFP | 78.7 / 158.8 | 94.4 / 240.4 | 82.6 / 162.4 |
| TSE | 5.8 / 13.6 | 5.8 / 14.9 | 9.1 / 16.8 |
| EPI | 4.6 / 8.2 | 4.4 / 9.9 | 6.4 / 10.0 |

Up to eight coils the cost hardly depends on their number; beyond, it grows with the number of chunks of
eight coils.

The same kernel functions run on every device, compiled by `torch.compile` (on the CPU this needs a C++
compiler); with eager kernels the CPU FLASH benchmark took 289 / 830 ms in an earlier version.

## History of the optimisation

GPU, 128 x 128, forward / forward + backward [ms]:

| step | FLASH | bSSFP | TSE | EPI |
| --- | --- | --- | --- | --- |
| eager kernels, CUDA graphs for the loop | 95.6 / 221.9 | 1748 / 4771 | 52.3 / 105.8 | 66.9 / 176.7 |
| `torch.compile` kernels, readout tiles stored and reduced by a matrix product | 18.7 / 41.0 | 321.5 / 838.8 | 11.0 / 22.8 | 16.0 / 34.6 |
| readout in (states x samples) blocks, fused reductions for one coil | 10.4 / 22.9 | 67.8 / 385.1 | 8.4 / 16.4 | 6.9 / 17.1 |
| cumulative sums along the last axis (CUDA `cumsum` is slow along the first) | 6.7 / 20.0 | 63.7 / 378.9 | 4.6 / 12.9 | 4.2 / 14.8 |
| adjoint as stacked last-axis reductions, only the requested gradients | 6.5 / 11.6 | 52.3 / 111.1 | 4.4 / 10.8 | 3.2 / 6.5 |
| clean-up: one readout path for any coils and motion, one adjoint kernel that always returns all gradients, no flags, loop results copied out of the CUDA graph buffers | 7.9 / 18.8 | 82.8 / 228.8 | 5.1 / 13.4 | 3.3 / 9.1 |
| restructuring: separate autograd functions for loop and readout, one edge list with `index_add` in the loop, no per-call compiler settings | 7.8 / 18.0 | 78.6 / 213.1 | 5.6 / 14.2 | 4.3 / 9.4 |
| coil sums as matrix products (cost independent of the number of coils) | 12.8 / 28.5 | 224 / 519 | 7.3 / 17.6 | 8.4 / 17.2 |
| coil sums as a loop over the coils inside the fused kernels; only the gradients that autograd asks for; element-wise scatter in the loop | 8.9 / 15.6 | 78.7 / 158.8 | 5.8 / 13.6 | 4.6 / 8.2 |

CPU, 64 x 64 (compiled kernels), before and after the restructuring: FLASH 37.8 / 110.7 → 89.8 / 165.1,
bSSFP 801 / 2227 → 1454 / 2684, TSE 28.7 / 80.1 → 33.2 / 76.5, EPI 5.6 / 26.7 → 4.6 / 23.9.

CPU, 64 x 64 (compiled kernels), before and after the first clean-up: FLASH 34.3 / 66.9 → 37.8 / 110.7,
bSSFP 795 / 1177 → 801 / 2227, TSE 17.6 / 34.2 → 28.7 / 80.1, EPI 4.9 / 8.8 → 5.6 / 26.7.

What mattered most, in this order: never storing anything of size pairs × voxels (fused reductions);
writing every reduction over the last axis and stacking the results, so that `torch.compile` emits one
kernel for all of them; replaying the loop as a CUDA graph (the per-call Python overhead of a hundred
compiled steps would otherwise exceed the FLASH target); and keeping the per-call preprocessing free of
slow device operations.

## Accuracy of the pruned graphs

Largest difference of the signal to the unpruned result, relative to the largest signal, for the 16 x 16
regression fixtures (`tests/data`), reported by `tests/test_reference.py`. The last column was measured once
for MRzero's own pruned result (`1e-3, 1e-3, 200, 1e-4`), which is not part of the repository.

| fixture | this engine, default `Pruning()` (1e-2) | MRzero's pruned result (1e-3) |
| --- | --- | --- |
| FLASH | 4.5e-3 | 1.2e-4 |
| bSSFP | 2.8e-2 | 3.0e-2 |
| TSE | 6.4e-3 | 5.4e-3 |
| diffusion | 1.9e-2 | - |

With MRzero's thresholds this engine differs from MRzero's pruned signals by 2.1e-4 (FLASH),
3.0e-2 (bSSFP), 5.4e-3 (TSE) and 5.0e-3 (diffusion), which is MRzero's own distance to the exact result.
