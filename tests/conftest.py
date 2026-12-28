"""Shared pytest configuration for low-RAM PRoot execution and leak cleanup."""

import gc
import os
import sys

_LOW_RAM_ENV_DEFAULTS = (
    ("OMP_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("MPLBACKEND", "Agg"),
)


def _apply_low_ram_env():
    """Ensure single-threaded BLAS and headless Matplotlib across tests and subprocesses."""
    for key, value in _LOW_RAM_ENV_DEFAULTS:
        if not os.environ.get(key):
            os.environ[key] = value


_apply_low_ram_env()

import pytest  # noqa: E402


def pytest_configure(config):
    """Re-apply low-RAM defaults during pytest startup."""
    _apply_low_ram_env()


@pytest.fixture(autouse=True)
def _cleanup_resources_after_test():
    """Close open Matplotlib figures and collect cyclic garbage after every test."""
    yield
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")
    gc.collect()
