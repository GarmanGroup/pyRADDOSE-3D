"""ELSEPA's electron angular tables, for pyRADDOSE-3D's Monte Carlo subprograms.

RADDOSE-3D's ``constants/below_20000/{Z}.csv``, every element to 20 keV
(Z = 1 to 94), and ``constants/above_20000/{Z}.csv``, 21 to 300 keV (Z = 1 to
52), each xz-compressed unchanged in ``tables/`` under the same directory
names, with their SHA-256 in each directory's ``MANIFEST.tsv``. Read by
``pyraddose_3d.backend.montecarlo.angles``; built by pyRADDOSE-3D's
``tests/backend/data/build_elsepa_package.py``.
"""
