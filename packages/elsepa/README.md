# pyraddose-3d-elsepa

ELSEPA's differential cross-sections for the elastic scattering of electrons: the tables from which RADDOSE-3D's Monte Carlo and XFEL subprograms draw each electron's deflection. Up to 20 keV there is one for every element from hydrogen to plutonium; from 21 to 300 keV, for hydrogen to tellurium (Z = 1 to 52). RADDOSE-3D has none above 20 keV for heavier elements, and refuses a run that would need one. pyRADDOSE-3D installs this package with its `montecarlo` extra.

The tables are RADDOSE-3D's `constants/below_20000/{Z}.csv` and `constants/above_20000/{Z}.csv` (https://github.com/GarmanGroup/RADDOSE-3D), in `tables/below_20000/` and `tables/above_20000/`, each compressed with xz and otherwise unchanged. Each directory's `MANIFEST.tsv` gives the RADDOSE-3D commit they were taken from and each file's SHA-256 before compression. They are computed with ELSEPA (F. Salvat, A. Jablonski and C. J. Powell, *Comput. Phys. Commun.* 165, 157–190 (2005)).

They are built from a RADDOSE-3D checkout by pyRADDOSE-3D's

    python tests/backend/data/build_elsepa_package.py ~/git/RADDOSE-3D

Like RADDOSE-3D, and pyRADDOSE-3D, this package is licensed under the GNU Affero General Public License version 3.
