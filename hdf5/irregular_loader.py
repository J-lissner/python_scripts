"""Loader for the irregular RVE data set.

    from irregular_loader import irregular_loader
    images, kappa, tangent_moduli = irregular_loader[:20]
    images, kappa = IrregularRVELoader(problem='heat')[:20]
    images, tangent_moduli = IrregularRVELoader(problem='mech')[:20]   # (n, 6), formatting='matrix' for (n, 3, 3)
    irregular_loader.set_contrast(100)      # thermal phase contrast, default 5
    images, kappa, tangent_moduli = irregular_loader[:20]

images:          (n, 400, 400) uint8, 1 = inclusion (glyph), 0 = matrix
kappa:           (n, 3)    [K11, K22, sqrt2*K12], insulating inclusions with conductivity 1/contrast
tangent_moduli:  (n, 3, 3) plane-strain stiffness, Mandel [11, 22, sqrt2*12] (independent of the contrast),
                 matrix (image==0) E=1, nu=0, inclusion (image==1) E=10, nu=0.3
                 problem='mech' returns the Mandel 6-vector [C11, C22, C33, C12, C13, C23]
Direction 1 = image columns (x), direction 2 = image rows (y).
Available contrasts: 2, 5, 10, 20, 50, 100.
"""
from pathlib import Path

import h5py
import numpy as np


class IrregularRVELoader:
    def __init__(self, path=Path.home() / "arbeit/diss/dataverse/irregular_rves.h5", phase_contrast=5, problem=None, formatting="mandel"):
        """
        problem:    None returns (images, kappa, tangent_moduli) on indexing, 'heat' (images, kappa), 'mech' (images, tangent_moduli)
        formatting: 'mandel' 6-vector or 'matrix' (3, 3), tangent moduli for problem 'mech'
        """
        if problem not in (None, "heat", "mech"):
            raise ValueError(f"problem has to be None, 'heat' or 'mech', got '{problem}'")
        self.problem, self.formatting = problem, formatting
        with h5py.File(path, "r") as f:
            self.labels = np.array([s.decode() for s in f["labels"][()]])
            self.images = f["images"][()]
            self.kappas = {int(k.split("_")[1]): f["kappa"][k][()] for k in f["kappa"]}
            self.tangent_moduli = f["tangent_moduli"][()]
        self.contrasts = sorted(self.kappas)
        self.set_contrast(phase_contrast)

    def set_contrast(self, phase_contrast=5):
        """Select the thermal phase contrast returned in `kappa`."""
        if phase_contrast not in self.kappas:
            raise ValueError(f"phase contrast {phase_contrast} not available, choose from {self.contrasts}")
        self.phase_contrast = phase_contrast
        self.kappa = self.kappas[phase_contrast]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.problem == "heat":
            return self.images[idx], self.kappa[idx]
        if self.problem == "mech":
            C = self.tangent_moduli[idx]
            return self.images[idx], C if self.formatting == "matrix" else C[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        return self.images[idx], self.kappa[idx], self.tangent_moduli[idx]

    def index(self, label):
        """Index of a label, e.g. loader[loader.index('G')]."""
        return int(np.flatnonzero(self.labels == str(label))[0])


class _Lazy:
    """Defers reading the file until first use, so importing works before data exists."""
    _loader = None

    def __getattr__(self, name):
        if _Lazy._loader is None:
            _Lazy._loader = IrregularRVELoader()
        return getattr(_Lazy._loader, name)

    def __getitem__(self, idx):
        return self.__getattr__("__getitem__")(idx)

    def __len__(self):
        return self.__getattr__("__len__")()


irregular_loader = _Lazy()
