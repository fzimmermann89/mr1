import math
import numpy as np

# =========
# PULSEQ FILE FORMAT VERSION (written to .seq files and checked when reading them)
# =========
PULSEQ_VERSION = '1.5.0'


# =========
# BANKER'S ROUNDING FIX
# =========
def round_half_up(n, decimals=0):
    """
    Avoid banker's rounding inconsistencies; from https://realpython.com/python-rounding/#rounding-half-up
    """
    multiplier = 10**decimals
    return math.floor(abs(n) * multiplier + 0.5) / multiplier


# =========
# EPSILON (Precision of floating point numbers)
# =========

# Instead of np.finfo(np.float64).eps, which was used before, we now try to estimate our precision based on the largest
# expected value for times, amplitudes etc (we choose 1E6) and consider another factor 10 for compounding of rounding errors.
# We then round the value to the closest power of 10.
eps = 10 ** np.floor(np.log10(np.spacing(1e6) * 10))  # this is 1e-9 for np.float64


# =========
# PACKAGE-LEVEL IMPORTS
# =========
from mr1.seq.Sequence.sequence import Sequence
from mr1.seq.add_gradients import add_gradients
from mr1.seq.align import align
from mr1.seq.calc_duration import calc_duration
from mr1.seq.calc_ramp import calc_ramp
from mr1.seq.calc_rf_bandwidth import calc_rf_bandwidth
from mr1.seq.calc_rf_center import calc_rf_center
from mr1.seq.calc_rf_power import calc_rf_power
from mr1.seq.make_adc import make_adc, calc_adc_segments
from mr1.seq.make_adiabatic_pulse import make_adiabatic_pulse
from mr1.seq.make_arbitrary_grad import make_arbitrary_grad
from mr1.seq.make_arbitrary_rf import make_arbitrary_rf
from mr1.seq.make_block_pulse import make_block_pulse
from mr1.seq.make_delay import make_delay
from mr1.seq.make_soft_delay import make_soft_delay
from mr1.seq.make_digital_output_pulse import make_digital_output_pulse
from mr1.seq.make_extended_trapezoid import make_extended_trapezoid
from mr1.seq.make_extended_trapezoid_area import make_extended_trapezoid_area
from mr1.seq.make_gauss_pulse import make_gauss_pulse
from mr1.seq.make_label import make_label
from mr1.seq.make_sinc_pulse import make_sinc_pulse
from mr1.seq.make_trapezoid import make_trapezoid
from mr1.seq.make_trigger import make_trigger
from mr1.seq.opts import Opts
from mr1.seq.points_to_waveform import points_to_waveform
from mr1.seq.rotate import rotate
from mr1.seq.rotate_3d import rotate_3d
from mr1.seq.scale_grad import scale_grad
from mr1.seq.split_gradient import split_gradient
from mr1.seq.split_gradient_at import split_gradient_at
from mr1.seq.supported_labels_rf_use import add_supported_label, get_supported_labels
from mr1.seq.traj_to_grad import traj_to_grad
from mr1.seq.utils.tracing import enable_trace, disable_trace
