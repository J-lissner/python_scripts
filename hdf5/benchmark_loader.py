import numpy as np
import h5py
import os

"""
Loaders for the two 2d benchmark sets in '~/arbeit/diss/dataverse', both with the
effective heat conductivity in mandel notation [k11, k22, sqrt2*k12] for the phase
contrasts R = 2,...,100 and 1500 samples each. They hold DIFFERENT microstructures:

  FeatureEngineeringBenchmark   'feature_engineering_data.h5' / benchmark_set
                                **the benchmark of the paper** (variable phase contrast,
                                deep inception / SnE / vol bypass). Fewer, larger inclusions.
  BenchmarkLoader               '2d_benchmark.h5', one dataset per sample ('dset_<i>'),
                                many small/medium mixed inclusions

!!! The k12 convention has to match the one of the model's TRAINING data !!!
Model-free check 'kappa12_statistic' (corr. of the image structure tensor J12 with k12,
the sign is invariant to rotations/transposes of image AND target, it only detects a
target mirrored relative to its image), verified 2026-09-29 at R=5:
    feature_engineering benchmark_set/train_set, 2d_microstructures.h5:  positive
    2d_benchmark.h5 as stored:                                           negative
The 2023 paper models (e.g. paper_models/variable_only_sne) were trained on data with the
mirrored k12, i.e. **their k12 prediction has the opposite sign of the physical one**.
    FeatureEngineeringBenchmark( kappa12='model')   -> k12 negated, reproduces the published
        errors exactly (MSE/global relmse to 4 digits, with sample 1048 excluded)
    BenchmarkLoader( frame='stored')                -> 2d_benchmark.h5 as stored, already in
        the convention of the paper models
The diagonal entries agree between both files ('orientation_statistic', ~-0.96 at R=5 for
both). 'frame=microstructures' rotates 2d_benchmark.h5 by 90 degrees (k11<->k22, -k12)
into the frame of the models trained on '2d_microstructures.h5' in the sota study
(identical to ~/arbeit/diss/computations/sota/data.load_benchmark_targets).

'BenchmarkLoader( 'stored', problem='mech')' returns the plane strain stiffness as Mandel 6-vector
[C11, C22, C33, C12, C13, C23] of the 3x3 Mandel matrix [[C1111, C1122, sqrt2*C1112], [., C2222, sqrt2*C2212],
[sym, ., 2*C1212]] (formatting='matrix' for (n_samples, 3, 3)), matrix (image==0) E=1, nu=0, inclusion (image==1)
E=10, nu=0.3. In 2d_benchmark.h5 direction 1 is the image rows and direction 2 the image columns, for heat and mech.

Known outliers: feature_engineering benchmark sample 1048 (rel. error ~190% at R=100,
excluded in the paper), 2d_benchmark.h5 sample 1380 (~1000% at R=100).

Example:
--------
    bench    = FeatureEngineeringBenchmark( kappa12='model')
    images   = bench.images()              #(1500,400,400,1) float32
    features = bench.features()            #(1500,51), feature 0 is the volume fraction
    kappa    = bench.targets( contrast=5)  #(1500,3) mandel [k11, k22, sqrt2*k12]
"""

DATAVERSE = os.path.expanduser( '~/arbeit/diss/dataverse/' )
DEFAULT_PATH = DATAVERSE + '2d_benchmark.h5'
FEATURE_ENGINEERING_PATH = DATAVERSE + 'feature_engineering_data.h5'
FRAMES = ['stored', 'microstructures']
KAPPA12 = ['model', 'stored']
PROBLEMS = ['heat', 'mech']
MANDEL_VECTOR = ([0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]) #[C11, C22, C33, C12, C13, C23]


def rotate_frame( target):
    """
    Rotate mandel targets [k11, k22, sqrt2*k12] by 90 degrees, i.e. swap the
    diagonal entries and flip the sign of the off diagonal. Self inverse.
    """
    return np.stack( [ target[:,1], target[:,0], -target[:,2]], axis=1)


def mirror_kappa12( target):
    """ flip the sign of the off diagonal entry of mandel targets, self inverse """
    return target * np.array( [1, 1, -1], dtype=target.dtype)


def orientation_statistic( images, target):
    """
    Correlation of how anisotropic each microstructure looks with how anisotropic
    its conductivity tensor is (k11-k22). Detects a 90 degree rotation of the targets
    relative to the images (sign change), ~0 if images and targets are not paired.
    (copied from ~/arbeit/diss/computations/sota/data.py)
    """
    images = images.reshape( images.shape[0], images.shape[1], images.shape[2] )
    row = images.mean( axis=2)
    col = images.mean( axis=1)
    shape_anisotropy  = row.var( axis=1) - col.var( axis=1)
    tensor_anisotropy = target[:, 0] - target[:, 1]
    return float( np.corrcoef( shape_anisotropy, tensor_anisotropy)[0, 1])


def kappa12_statistic( images, target):
    """
    Correlation of the off diagonal of the image structure tensor (mean of the
    product of the periodic gradients along rows and columns) with k12. Detects a
    target mirrored relative to its image (sign change), see the module doc for
    the reference signs.
    """
    images = images.reshape( images.shape[0], images.shape[1], images.shape[2] ).astype( np.float32)
    grad_row = np.roll( images, -1, axis=1) - images
    grad_col = np.roll( images, -1, axis=2) - images
    return float( np.corrcoef( (grad_row*grad_col).mean( axis=(1,2)), target[:,2])[0, 1])


class FeatureEngineeringBenchmark():
    """
    The benchmark set of the paper, stored in 'feature_engineering_data.h5' under
    'benchmark_set'. The k12 convention has to be specified explicitely, see module doc.
    """
    def __init__( self, kappa12, data_path=FEATURE_ENGINEERING_PATH, n_samples=1500):
        """
        Parameters:
        -----------
        kappa12:    str
                    'model' (k12 negated, convention of the 2023 paper models) or
                    'stored' (as on disk, physically consistent with the images).
                    Deliberately without default, choose it based on the model!
        data_path:  str, default '~/arbeit/diss/dataverse/feature_engineering_data.h5'
        n_samples:  int, default 1500
                    how many samples to read (always the first n_samples)
        """
        if kappa12 not in KAPPA12:
            raise ValueError( f'kappa12 has to be one of {KAPPA12}, got "{kappa12}"' )
        self.kappa12   = kappa12
        self.filename  = data_path
        self.n_samples = n_samples
        with h5py.File( self.filename, 'r') as h5file:
            contrasts = h5file['benchmark_set/effective_heat_conductivity'].keys()
            self.contrasts = sorted( int( x.split('_')[-1]) for x in contrasts )

    def _read( self, path):
        with h5py.File( self.filename, 'r') as h5file:
            return h5file[path][:self.n_samples]

    def images( self, dtype=np.float32):
        """ images of shape (n_samples, 400, 400, 1), phase 1 is the inclusion"""
        return self._read( 'benchmark_set/image_data').reshape( self.n_samples, 400, 400, 1).astype( dtype)

    def features( self):
        """ the 51 features of each sample, feature 0 is the volume fraction"""
        return self._read( 'benchmark_set/feature_vector')

    def targets( self, contrast):
        """ mandel targets [k11, k22, sqrt2*k12] (n_samples, 3) in the specified k12 convention"""
        if contrast not in self.contrasts:
            raise ValueError( f'phase contrast {contrast} not available, choose from {self.contrasts[0]}...{self.contrasts[-1]}' )
        target = self._read( f'benchmark_set/effective_heat_conductivity/contrast_{contrast}').astype( np.float32)
        return mirror_kappa12( target) if self.kappa12 == 'model' else target


class BenchmarkLoader():
    """
    Read the benchmark set of '2d_benchmark.h5' sample wise out of the hdf5 file.
    The frame of the targets has to be specified explicitely, see module doc.
    """
    def __init__( self, frame, data_path=DEFAULT_PATH, n_samples=1500, problem='heat', formatting='mandel'):
        """
        Parameters:
        -----------
        frame:      str
                    'stored' (as on disk, convention of the 2023 paper models) or
                    'microstructures' (rotated, convention of the sota models).
                    Deliberately without default, choose it based on the model!
        data_path:  str, default '~/arbeit/diss/dataverse/2d_benchmark.h5'
                    path to the hdf5 file
        n_samples:  int, default 1500
                    how many samples to read (always the first n_samples)
        problem:    str, default 'heat'
                    which targets to load, 'heat' or 'mech' ('mech' only with frame='stored')
        formatting: str, default 'mandel'
                    'mech' targets as 6-vector ('mandel') or (3,3) matrix ('matrix')
        """
        if frame not in FRAMES:
            raise ValueError( f'frame has to be one of {FRAMES}, got "{frame}"' )
        if problem not in PROBLEMS:
            raise ValueError( f'problem has to be one of {PROBLEMS}, got "{problem}"' )
        if problem == 'mech' and frame != 'stored':
            raise ValueError( 'problem "mech" is only available with frame="stored"' )
        self.problem   = problem
        self.formatting = formatting
        self.frame     = frame
        self.filename  = data_path
        self.n_samples = n_samples
        with h5py.File( self.filename, 'r') as h5file:
            contrasts = h5file['effective_properties/heat_conductivity'].keys()
            self.contrasts = sorted( int( x.split('_')[-1]) for x in contrasts )

    def _stack( self, group):
        with h5py.File( self.filename, 'r') as h5file:
            return np.stack( [ np.asarray( h5file[f'{group}/dset_{i}']) for i in range( self.n_samples)] )

    def images( self, dtype=np.float32):
        """ images of shape (n_samples, 400, 400, 1), phase 1 is the inclusion"""
        return self._stack( 'image_data').reshape( self.n_samples, 400, 400, 1).astype( dtype)

    def features( self):
        """ the 51 features of each sample, feature 0 is the volume fraction"""
        return self._stack( 'features').reshape( self.n_samples, -1)

    def targets( self, contrast=None):
        """
        problem 'heat': effective heat conductivity in mandel notation [k11, k22, sqrt2*k12]
        of shape (n_samples, 3) for the given contrast
        problem 'mech': plane strain stiffness, mandel 6-vector (n_samples, 6) or matrix (n_samples, 3, 3)
        in the frame specified on init
        """
        if self.problem == 'mech':
            with h5py.File( self.filename, 'r') as h5file:
                tangent = h5file['effective_properties/tangent_moduli'][:self.n_samples]
            tangent = tangent.astype( np.float32)
            return tangent if self.formatting == 'matrix' else tangent[:, MANDEL_VECTOR[0], MANDEL_VECTOR[1]]
        if contrast not in self.contrasts:
            raise ValueError( f'phase contrast {contrast} not available, choose from {self.contrasts[0]}...{self.contrasts[-1]}' )
        target = self._stack( f'effective_properties/heat_conductivity/contrast_{contrast}')
        target = target.reshape( self.n_samples, 3).astype( np.float32)
        return target if self.frame == 'stored' else rotate_frame( target)
