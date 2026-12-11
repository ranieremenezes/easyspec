Citing easyspec
===============

To acknowledge ``easyspec`` in a publication, please cite **de Menezes et al., 2025**
(`AJ <https://iopscience.iop.org/article/10.3847/1538-3881/adf220>`_) and the
`DOI in Zenodo <https://doi.org/10.5281/zenodo.15732788>`_.

``easyspec`` would not be possible without the many open-source packages, data and methods it is built on, and their authors deserve the
credit for their work. Depending on which parts of ``easyspec`` you use, please also cite the corresponding works below.

Always
------

Astropy (`Astropy Collaboration 2013 <https://doi.org/10.1051/0004-6361/201322068>`_,
`2018 <https://doi.org/10.3847/1538-3881/aabc4f>`_, `2022 <https://doi.org/10.3847/1538-4357/ac7c74>`_),
NumPy (`Harris et al. 2020 <https://doi.org/10.1038/s41586-020-2649-2>`_),
SciPy (`Virtanen et al. 2020 <https://doi.org/10.1038/s41592-019-0686-2>`_) and
Matplotlib (`Hunter 2007 <https://doi.org/10.1109/MCSE.2007.55>`_).

Data reduction (``cleaning``)
-----------------------------

ccdproc (`Craig et al. <https://doi.org/10.5281/zenodo.1069648>`_), and, for the removal of cosmic rays, astroscrappy
(`McCully et al. 2018 <https://doi.org/10.5281/zenodo.1482019>`_) and the L.A.Cosmic algorithm
(`van Dokkum 2001 <https://doi.org/10.1086/323894>`_).

Spectrum extraction and wavelength calibration (``extraction``)
---------------------------------------------------------------

The built-in line lists of the arc lamps (HgI, NeI, ArI, HeI, CuI, CdI, ZnI, KrI, XeI, FeI and ThAr) were taken from PypeIt
(`Prochaska et al. 2020 <https://doi.org/10.21105/joss.02308>`_; BSD-3-Clause license, see ``extraction/arc_lines/LICENSE_PypeIt.txt``),
which compiled them from the `NIST Atomic Spectra Database <https://www.nist.gov/pml/atomic-spectra-database>`_ and instrument
calibrations: if you use them, please cite PypeIt and NIST. For the correction of the interstellar reddening of the spectra:
dust_extinction (`Gordon 2024 <https://doi.org/10.21105/joss.07023>`_) and the extinction law of
`Fitzpatrick (1999) <https://doi.org/10.1086/316293>`_.

Spectral analysis (``analysis``)
--------------------------------

emcee (`Foreman-Mackey et al. 2013 <https://doi.org/10.1086/670067>`_), corner (`Foreman-Mackey 2016 <https://doi.org/10.21105/joss.00024>`_),
and, for the archival wavelengths used in the identification of the lines, the
`NIST Atomic Spectra Database <https://www.nist.gov/pml/atomic-spectra-database>`_.

Photometry (``photometry``)
---------------------------

Photutils (`Bradley et al. <https://doi.org/10.5281/zenodo.596036>`_), whose star detection follows DAOFIND
(`Stetson 1987 <https://doi.org/10.1086/131977>`_) and whose empirical PSF follows `Anderson & King (2000) <https://doi.org/10.1086/316632>`_.
The aperture corrections and the contamination by neighbouring stars use the Moffat profile
(`Moffat 1969 <https://ui.adsabs.harvard.edu/abs/1969A%26A.....3..455M>`_). Also, depending on the analysis:

* standard stars: `Landolt (1992) <https://doi.org/10.1086/116242>`_, `Landolt (2009) <https://doi.org/10.1088/0004-6256/137/5/4186>`_,
  `Landolt (2013) <https://doi.org/10.1088/0004-6256/146/5/131>`_, `Clem & Landolt (2013) <https://doi.org/10.1088/0004-6256/146/4/88>`_
  and `Clem & Landolt (2016) <https://doi.org/10.3847/0004-6256/152/4/91>`_, for the catalogue you use;
* dereddened color-magnitude diagrams: dust_extinction (`Gordon 2024 <https://doi.org/10.21105/joss.07023>`_) and the extinction law of
  `Fitzpatrick (1999) <https://doi.org/10.1086/316293>`_;
* surface photometry: `King (1962) <https://doi.org/10.1086/108756>`_ for the King profile,
  `Sérsic (1963) <https://ui.adsabs.harvard.edu/abs/1963BAAA....6...41S>`_ for the Sérsic profile, and
  `Jedrzejewski (1987) <https://doi.org/10.1093/mnras/226.4.747>`_ for the isophote fits;
* exoplanet transits: `Mandel & Agol (2002) <https://doi.org/10.1086/345520>`_ for the transit model,
  `Kipping (2013) <https://doi.org/10.1093/mnras/stt1435>`_ for the limb-darkening parametrization, and emcee
  (`Foreman-Mackey et al. 2013 <https://doi.org/10.1086/670067>`_) for the fit;
* color images: `Lupton et al. (2004) <https://doi.org/10.1086/382245>`_, if you use ``color_mode="preserve"``, and
  `Moffat (1969) <https://ui.adsabs.harvard.edu/abs/1969A%26A.....3..455M>`_, if you use ``remove_saturated_pixels=True``.

Gemini GMOS data (``gemini``)
-----------------------------

The detector tables (gains, read noise, saturation levels and geometry of the CCDs) and the line list of the GMOS CuAr arc lamp were taken
from DRAGONS (`Labrie et al. 2023 <https://doi.org/10.3847/2515-5172/ad0044>`_; BSD-3-Clause license, see ``gemini/gemini_gmos_lookup.py``):
if you use them, please cite Labrie et al. (2023) and the `DRAGONS DOI in Zenodo <https://doi.org/10.5281/zenodo.10841622>`_.
