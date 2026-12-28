"""compiled_engine_vgeneral_phi_v2.py -- the bridge from Python to the C++ files of the folder
compiled_engine: lsoda_h_ode solves the h-ODE of one branch with LSODA in C++.
C++ files have to be compiled before they can run: the compiler clang++ writes the library
compiled_engine.so when this file is imported for the first time, and again after a change of a C++
file.  ctypes, a part of Python, loads the library and calls its functions.  The Bessel functions
stay those of scipy: the library is told where scipy's compiled functions ive and kve are in the
memory.
"""
import ctypes
import os
import subprocess

import numpy as np
from scipy.special import cython_special

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'compiled_engine')
SOURCES = [os.path.join(FOLDER, name) for name in ('bessel.cpp', 'h_ode.cpp', 'lsoda.cpp')]
HEADER = os.path.join(FOLDER, 'compiled_engine.h')
LIBRARY = os.path.join(FOLDER, 'compiled_engine.so')


def _load_library():
    """The library, compiled first if it is missing or older than one of the C++ files."""
    newest = max(os.path.getmtime(path) for path in SOURCES + [HEADER])
    if not os.path.exists(LIBRARY) or os.path.getmtime(LIBRARY) < newest:
        # compiled under a name of its own and renamed when it is complete: a program that
        # starts at the same moment never loads a half-written library
        temporary = f'{LIBRARY}.{os.getpid()}'
        print('compiling the C++ files of computation/compiled_engine ...', flush=True)
        # -ffp-contract=off: a b + c is rounded in the same way on every computer
        command = ['clang++', '-O3', '-std=c++17', '-fPIC', '-shared', '-ffp-contract=off',
                   *SOURCES, '-o', temporary]
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError):
            raise SystemExit('[ABORT COMPILER] the C++ files of computation/compiled_engine could '
                             'not be compiled with clang++.  If this compiler is missing: install '
                             'the command line tools with xcode-select --install (macOS) or the '
                             'package clang (Linux).')
        os.replace(temporary, LIBRARY)
    return ctypes.CDLL(LIBRARY)


def _address(name):
    """Where scipy's compiled Bessel function is in the memory.  Python stops here if its type is
    not the one that the library calls, double f(double nu, double z, int)."""
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype, get_pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    return get_pointer(cython_special.__pyx_capi__[name],
                       b'double (double, double, int __pyx_skip_dispatch)')


# the two functions of the library that Python calls, with the types of their arguments: _int a
# whole number, _float a number, _array a row of numbers
_int, _float = ctypes.c_int, ctypes.c_double
_array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
_library = _load_library()
_library.set_bessel_functions.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_library.set_bessel_functions(_address('__pyx_fuse_1ive'), _address('__pyx_fuse_1kve'))
_library.lsoda_h_ode.argtypes = [_int, _int, _int, _array, _array, _array, _int, _array, _array,
                                 _float, _float, _float, _int, _array, _array]


def lsoda_h_ode(branch, nu, kappa_i, log_kappa_power, U_int_matrix_at, r_out, rtol, atol, max_step):
    """The h-ODE of the branch '-' or '+' for the neighboring partial waves nu = n + 1, n + 2, ...,
    from h = dh/dr = 0 at the first radius of r_out.  Returns (success, state): success is False if
    LSODA has not reached the last radius; state is the array
    [radius, wave, Born order, value or slope, i, a]."""
    assert np.all(np.diff(nu) == 1.0), 'the partial waves of one solve must be neighbors'
    # C++ needs every array as one row of numbers without gaps; x and c are the radii and the
    # coefficients of the cubic spline U_int_matrix_at
    nu, kappa_i, log_kappa_power, spline_r, spline_c, r_out = map(np.ascontiguousarray, (
        nu, kappa_i, log_kappa_power, U_int_matrix_at.x, U_int_matrix_at.c, r_out))
    N = len(kappa_i)
    state = np.empty((len(r_out), len(nu), 3, 2, N, N))
    success = _library.lsoda_h_ode(branch == '-', len(nu), N, nu, kappa_i, log_kappa_power,
                                   len(spline_r), spline_r, spline_c, rtol, atol, max_step,
                                   len(r_out), r_out, state)
    return success == 1, state
