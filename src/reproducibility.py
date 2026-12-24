"""Numerical provenance and checkpoint guards for the corrected Version 10 runs."""
import hashlib
import platform
from pathlib import Path

import numpy as np
import scipy

NUMERICAL_REVISION = 10
ATOL = 1e-10
RTOL = 1e-10


def provenance(runner):
    root = Path(__file__).resolve().parent
    files = ('isac_ra_sim.py', 'ceilings.py', 'design_v9.py', 'v9common.py',
             'reproducibility.py', Path(runner).name)
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in dict.fromkeys(files)}
    return dict(numerical_revision=NUMERICAL_REVISION, source_sha256=hashes,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                posterior_evaluation='direct finite-support, full RU domain',
                prior_tail_tolerance=1e-12)


def require_checkpoint(checkpoint, runner):
    if checkpoint.get('provenance') != provenance(runner):
        raise ValueError('Checkpoint source/environment differs from this run. '
                         'Use a fresh output directory; do not mix old and corrected results.')


def close(a, b):
    return bool(np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=False))
