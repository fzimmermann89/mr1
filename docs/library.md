# Sequence library

`mr1.library` holds Pulseq sequences written with `mr1.seq`, following the sequences of
[mrseq](https://github.com/PTB-MR/mrseq). Each module defines one function, named like the module,
that returns a `mr1.seq.Sequence`. With the default parameters, 8 of the 14 write the same `.seq`
files as mrseq, apart from comment lines; the others differ on purpose, see
[Differences from mrseq](#differences-from-mrseq).

```bash
python -m mr1.library radial_flash   # prints the issues of seq.check(), writes radial_flash.seq
```

```python
from mr1.library import radial_flash

seq = radial_flash(n_spokes=64, te=4e-3)
seq.write('radial.seq')
```

## Sequences

| Module | Sequence |
|---|---|
| `radial_flash.py` | golden-angle radial FLASH |
| `spiral_flash.py` | variable-density spiral FLASH |
| `epi2d_fid.py`, `epi2d_se.py` | single-shot gradient-echo and spin-echo EPI |
| `grpe_flash_dixon.py` | 3D multi-echo FLASH with golden-angle radial phase encoding |
| `t1_inv_rec_gre_single_line.py`, `t1_inv_rec_se_single_line.py` | gold-standard inversion recovery (T1) |
| `t1_radial_look_locker.py` | radial Look-Locker (T1) |
| `t1_molli_bssfp.py` | cardiac MOLLI 5(3)3 with bSSFP readouts (T1) |
| `t2_multi_echo_se_single_line.py` | gold-standard spin echo with several echo times (T2) |
| `t2_t2prep_flash.py` | cardiac T2-prepared FLASH (T2) |
| `t2star_multi_echo_flash.py` | cardiac multi-echo FLASH (T2*) |
| `t1rho_se_single_line.py` | spin-lock prepared spin echo (T1rho) |
| `t1_t2_spiral_cmrf.py` | cardiac MR fingerprinting with spiral readouts (T1, T2) |

## Building blocks (`mr1.library.parts`)

A building block that spans several blocks returns a `Sequence`. The sequences compose these parts
like lists, `seq += inversion + wait(ti_delay) + excitation + line`, and the parts share their blocks.
A sequence builds one repetition once without delays and measures it: its `duration` is the
shortest TR, and `echo_time` (from `rf_times` and `adc_times`) is the shortest TE.

Times stay tensors through the parts: a TE or TR given as a tensor, `radial_flash(tr=torch.tensor(...,
requires_grad=True))`, reaches the delays with its gradient, and the rounding to the block raster passes it
straight through. The definitions (`TE`, `TR`, `TI`) are numbers. The sequences need raster times, not
`Opts.continuous()`.

| Module | Contents |
|---|---|
| `preparations.py` | `inversion_prep`, `t2_prep`, `t1rho_prep` |
| `readouts.py` | `line_readout`, `spin_echo_lines`, `multi_echo_readout` and `echo_train`, `spiral_readout`, `noise_scan` |
| `radial.py` | `radial_flash_kernel` and `RadialFlash.spoke` |
| `epi.py` | `epi_readout`, `epi_navigator`, `epi_noise_scan` |
| `pulses.py` | `slice_selective_pulse`, `rf_spoiling_phases` |
| `sampling.py` | `cartesian_phase_encoding`, `variable_density_spiral`, the golden angle |
| `timing.py` | `fill_delay`, `wait`, `echo_time`, `readout_flat_time`, `cardiac_trigger` |
| `system.py` | the default system limits `SYSTEM` |

## Differences from mrseq

With the default parameters, eight sequences write the same files as mrseq, apart from comment lines.
The others differ on purpose:

- `t1_inv_rec_gre_single_line` and `epi2d_fid` leave out delay blocks of zero duration; the timing is
  the same;
- `t1_inv_rec_se_single_line` and `t1rho_se_single_line` add delays so that the spin echo is on the
  k-space center, up to 5 µs; in mrseq, the shortest echo time leaves them 25 µs apart;
- `t2_t2prep_flash` shifts the readout by half a sample, like the other sequences, not half a pixel;
- `grpe_flash_dixon` reports a `TR` that includes the RF ringdown time (20 µs longer).
- `epi2d_se` with several slices shifts the frequency of the refocusing pulse to the slice, as of the excitation;
  mrseq refocuses the center slice.

With other parameters, the timing is consistent where mrseq's is not:

- the `TE` and `TR` definitions are the times that are played, including delays and the block raster;
- radial FLASH with an explicit TE always plays the slice rewinder before the pre-phaser, as its TE
  calculation assumes;
- the TR of the multi-echo sequences includes the delays of an explicit echo spacing, and one echo works;
- GRPE calculates TE for the combined rewinder and pre-phaser block that it plays;
- the multi-echo pre-phaser stays on the gradient raster for any partial echo factor;
- `spiral_flash` takes the longest arm duration, so that few arms are possible.

An explicit TE is met up to the block raster (10 µs): delays are whole blocks, while the pulse and
ADC centers are not on that raster.
