"""Ready-made sequences, following the sequences of mrseq (https://github.com/PTB-MR/mrseq).

Each sequence is a function, named like its module, that returns a `mr1.seq.Sequence`; the building
blocks are in `mr1.library.parts`. Write one with ``python -m mr1.library radial_flash``.
"""

from mr1.library.epi2d_fid import epi2d_fid
from mr1.library.epi2d_se import epi2d_se
from mr1.library.grpe_flash_dixon import grpe_flash_dixon
from mr1.library.radial_flash import radial_flash
from mr1.library.spiral_flash import spiral_flash
from mr1.library.t1_inv_rec_gre_single_line import t1_inv_rec_gre_single_line
from mr1.library.t1_inv_rec_se_single_line import t1_inv_rec_se_single_line
from mr1.library.t1_molli_bssfp import t1_molli_bssfp
from mr1.library.t1_radial_look_locker import t1_radial_look_locker
from mr1.library.t1_t2_spiral_cmrf import t1_t2_spiral_cmrf
from mr1.library.t1rho_se_single_line import t1rho_se_single_line
from mr1.library.t2_multi_echo_se_single_line import t2_multi_echo_se_single_line
from mr1.library.t2_t2prep_flash import t2_t2prep_flash
from mr1.library.t2star_multi_echo_flash import t2star_multi_echo_flash

__all__ = [
    'epi2d_fid',
    'epi2d_se',
    'grpe_flash_dixon',
    'radial_flash',
    'spiral_flash',
    't1_inv_rec_gre_single_line',
    't1_inv_rec_se_single_line',
    't1_molli_bssfp',
    't1_radial_look_locker',
    't1_t2_spiral_cmrf',
    't1rho_se_single_line',
    't2_multi_echo_se_single_line',
    't2_t2prep_flash',
    't2star_multi_echo_flash',
]
