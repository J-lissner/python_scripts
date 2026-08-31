import numpy as np
import time

### the 256**3 transforms dominate the runtime and numpy's fft is single
### threaded. scipy's pocketfft takes a <workers> argument and is roughly a
### factor 20 faster on a many core machine, fall back if it is not available
try:
    import scipy.fft as _scipy_fft
    def fftn( x):
        return _scipy_fft.fftn( x, workers=-1)
    def ifftn( x):
        return _scipy_fft.ifftn( x, workers=-1)
    FFT_BACKEND = 'scipy (multithreaded)'
except ImportError:
    from numpy.fft import fftn, ifftn
    FFT_BACKEND = 'numpy (single threaded)'


def hermitian_corner_indexing( resolution, N_c, half=True):
    """
    Index set (and weights) which restrict a flattened Fourier array to the
    low frequency corners |k_i| <= N_c, optionally to one hermitian half of them.

    The 2pcf in Fourier space P = conj(F)*F is real and *even*, P(-k) = P(k),
    and so is every mode of a basis computed from such snapshots. Hence one of
    the two halves is redundant and can be dropped, provided the remaining one
    is weighted: for even arrays a, b

        <a,b>_corners  ==  <w*a[mask], w*b[mask]>,   w = 1 on k=0, sqrt(2) else

    i.e. the restriction is an *isometry*. That is the crucial point. Weighting
    the basis with 2 and the snapshots with 1 also reproduces xi, but then
    B.T @ B != I and every other operation of the reduced basis (norms,
    residuals, and therefore the incremental svd in adjust_basis) is wrong.

    The half is the lexicographic one: the first non vanishing component of k is
    positive. In 2d that degenerates to a single cut, which is why a 2d-only
    implementation does not generalise by adding an axis - in 3d the k_0 = 0
    slab has to be halved again, and its k_0 = k_1 = 0 line a third time.

    Parameters:
    -----------
    resolution: list of ints
                resolution of the (unflattened) snapshots
    N_c:        int
                corner size, keeps the frequencies |k_i| <= N_c. Must satisfy
                N_c < min(resolution)/2 so that the Nyquist frequency, which is
                its own mirror image, is never part of the corners
    half:       bool, default True
                whether to reduce to one hermitian half
    Returns:
    --------
    mask:       numpy 1d-array of bools, of length np.prod( resolution)
                flat index mask, entry 0 (the 0 frequency) is always included
    weights:    numpy 1d-array of floats, of length mask.sum()
                1 for the 0 frequency, sqrt(2) for the rest (all 1 if half=False)
    """
    ndim = len( resolution)
    if not N_c < min( resolution)/2:
        raise ValueError( 'N_c=%d too large for resolution %s, the Nyquist '
                          'frequency is its own mirror image' % (N_c, resolution) )
    ### the corners, |k_i| <= N_c along every axis
    corners = np.ones( resolution, dtype=bool)
    for i in range( ndim):
        indexing = ndim*[ slice( None)]
        indexing[i] = slice( N_c+1, resolution[i]-N_c)
        corners[ tuple( indexing)] = False
    if not half:
        mask = corners.flatten()
        return mask, np.ones( mask.sum() )
    ### lexicographic half: first non vanishing component of k positive
    grids = np.meshgrid( *[np.fft.fftfreq( n)*n for n in resolution], indexing='ij')
    keep = np.zeros( resolution, dtype=bool)
    undecided = np.ones( resolution, dtype=bool)
    for i in range( ndim):
        keep |= undecided & (grids[i] > 0)
        undecided &= (grids[i] == 0)
    is_zero_frequency = undecided  #only k = 0 has all components == 0
    mask = (corners & (keep | is_zero_frequency)).flatten()
    weights = np.where( is_zero_frequency.flatten()[ mask], 1.0, np.sqrt( 2.0))
    return mask, weights

class ReducedBasis():
    """
    A reduced basis object which can iteratively update the reduced basis
    given snapshot data. Can deploy three different methods
    Has some additional functionality for the 2-point correlation function
    derived from image data and tracks variables thereof which can be ignored
    """
    def __init__( self, computation_method='svd', track=True, resolution=(400,400), scaling='fscale'):
        """ 
        Initialize the Class with some default parameters,
        Initialized with self.set_limits() and self.set_S_sizes() with default parameters
        Parameters:
        -----------
        computation_method: str
                            choose between 'svd','corr_matrix' and expand
                            the last one yields a bigger basis faster
        resolution:         list of ints, default (400,400)
                            resolution of the vectorized snapshots
        track:              bool, default True
                            whether metrics to be tracked should be initialized 
        scaling:            str, default 'fscale'
                            which scaling to implement on the 2pcf, see
                            self.scale_snapshots for reference
        """
        allowed_methods = [ 'svd', 'corr_matrix', 'expand' ]
        if computation_method in allowed_methods:
            self.computation_method = computation_method.lower()
        else:
            raise Exception("Non allowed method, choose between %s" % allowed_method )
        self.scaling = scaling
        self.resolution = resolution
        self.set_limits()
        self.set_S_sizes()
        if track:
            self.initialize_tracking_variables()


    #################################################################
    ### bulk of the computation, basis computation and adjustment ###
    def compute_basis( self, S, store_snapshots=True ):
        """ 
        Input: S: Snapshot matrix, column wise arranged
        store_snapshots:    bool, default True
                            wether or not to store the snapshots used for 
                            original computation, just implemented for 
                            convenience right now in the post processing
        Returns: self.B: reduced basis
                 self.Theta: sorted eigenvalues 
                (self.V: only for 'corr_matrix', eigenvectors of the snapshot correlation matrix)
        """
        self.s_orig = S if store_snapshots else None
        if self.computation_method == 'svd':
            U, Theta, W = np.linalg.svd( S, full_matrices=False )
        elif self.computation_method in ['corr_matrix', 'expand']:
            C_s = S.T @ S 
            C_s = 0.5* (C_s.T + C_s)
            Theta, V = np.linalg.eig(C_s)
            Theta =  (np.maximum( 0, Theta)**(0.5)).real 
            permutation = Theta.argsort()[::-1]
            Theta = Theta[permutation]
            V = V[:,permutation].real

        # Compute the truncation limit
        sum_eig = sum(Theta**2)
        for N in range( 1, S.shape[1]):
            trunc_error = max( 0, 1- np.sum(Theta[:N]**2)/sum_eig )**0.5
            if trunc_error < self.truncation_limit:
                break 
        # compute and truncate the RB
        self.Theta = Theta[:N]
        if self.computation_method == 'svd':
            self.B = U[:,:N]
        elif self.computation_method in ['corr_matrix', 'expand']:
            self.V = V[:,:N]
            self.B = S @ (self.V *1/self.Theta)


    def adjust_basis( self, delta_S): 
        """
        adjust the current basis with the snapshots matrix delta_S
        chooses between the method set in the __init__() call
        truncates the additional modes according to the truncation limit set with set_limits
        delta_S - Snapshot matrix for enrichment
        """
        n_s = delta_S.shape[1]
        N_rb = self.B.shape[1]
        if self.computation_method == 'expand':
            return self.expand_basis( delta_S)
        elif self.computation_method == 'svd':
            xi = self.B.T @ delta_S
            U_residual, Theta_residual, W_residual = np.linalg.svd( delta_S - self.B @ xi, full_matrices=False ) #svd( S_residual) after projection onto rb
            U, Theta, _ = np.linalg.svd(  np.vstack( (
                                 np.hstack( (np.diag(self.Theta),    xi) ), 
                                 np.hstack( (np.zeros( (n_s, N_rb)), np.diag(Theta_residual) @ W_residual)  )) ), full_matrices=False )

        elif self.computation_method == 'corr_matrix':
            S_approx = self.B * self.Theta @ self.V.T
            V_expanded = np.vstack( ( #this one is needed for computation of self.V
                                 np.hstack( (self.V,                 np.zeros( (self.V.shape[0], n_s)) )),
                                 np.hstack( (np.zeros( (n_s, N_rb)), np.eye(n_s)) )) )
            C_new = delta_S.T @ delta_S 
            C_new = 0.5* (C_new.T + C_new)
            C_oldnew = self.Theta[:,np.newaxis] * (self.B.T @ delta_S)
            C_star = np.vstack( (
                                 np.hstack( (np.diag(self.Theta**2), C_oldnew) ), 
                                 np.hstack( (C_oldnew.T,             C_new) )) )
            C_star = 0.5* (C_star.T + C_star)
            Theta, V_star = np.linalg.eig(C_star)
            Theta =  (np.maximum( 0, Theta.real)**0.5)
            permutation = Theta.argsort()[::-1]
            Theta = Theta[permutation]
            V_star = V_star[:,permutation].real

        #compute the truncation limit
        added_info = np.linalg.norm( delta_S, 'fro')**2
        for N_trunc in range( delta_S.shape[1], -1, -1): #revert the range and loop until 1
            truncation_error = max( 0, np.sum( Theta[-N_trunc:]**2) /added_info )**0.5
            if truncation_error < self.truncation_limit:
                break 
        ## reassemble the basis update
        N_trunc = -N_trunc if N_trunc != 0 else None #for indexing below
        self.Theta = Theta[:N_trunc]
        if self.computation_method == 'svd':
            self.B = np.hstack( (self.B, U_residual) ) @ U[:,:N_trunc]
        elif self.computation_method == 'corr_matrix':
            self.V = V_expanded @ V_star[:,:N_trunc]
            self.B = np.hstack( (S_approx, delta_S) ) @ (self.V* (1/self.Theta) ) 


    def expand_basis(self, delta_S ):
        """
        Expands the basis by simply appending modes and leaving the existing ones unchanged
        Input:
        delta_S - Snapshots which will enrich the basis B
        Output:
        Enriched basis
        """
        S_residual = delta_S - self.B @ (self.B.T @ delta_S)
        C_s = S_residual.T @ S_residual
        C_s = 0.5* (C_s.T + C_s)
        Theta, V = np.linalg.eig(C_s)
        Theta = (np.maximum( 0, Theta.real)**0.5)
        permutation = Theta.argsort()[::-1]
        Theta = Theta[permutation]
        V = V[:,permutation].real  #columns are the eigenvectors, not rows
        # Compute the truncation limit
        sum_eig = np.linalg.norm( delta_S, 'fro')**2
        for N in range( delta_S.shape[1], -1, -1): #revert the range and loop until 1
            truncation_error = max( 0, np.sum( Theta[-N:]**2)/sum_eig )**0.5
            if truncation_error < self.truncation_limit:
                break 
        # truncate delta_B and return the expanded basis
        Theta = Theta[:N]
        V = V[:,:N]
        delta_B = S_residual @ (V *1/Theta)
        self.B = np.hstack( (self.B, delta_B) )
        self.Theta = np.hstack( (self.Theta, Theta) )
        #if self.computation_method == 'corr_matrix':
        #    self.V = np.hstack( (self.V, V) )

    #####################################
    ### functionalities with return value 
    def correlation_function( self, images, scale=True, *args, **kwargs):
        """
        Compute the 2pcf of the flattened image arrays and (optional) scale
        them with the same scheme used for the reduced basis
        Assumes row wise arranged flattened data which is reshaped to
        the original resolution (stored in self)
        Parameters:
        -----------
        images: numpy nd-array of shape np.prod( self.resolution), n_s
                flattened and row wise arranged image data
        scale:  bool, default True
                whether the basis related scaling should be applied 
        Returns:
        --------
        pcf:    numpy nd_array
                column wise arranged 2pcf in Fourier space
        """
        n_s = images.shape[-1]
        pcf = np.zeros( images.shape, dtype=float )
        for i in range(n_s):
            sample_pcf = fftn( images[:,i].reshape( self.resolution) )
            sample_pcf = np.conj(sample_pcf) * sample_pcf  #real up to roundoff errors
            sample_pcf = ifftn(sample_pcf)
            pcf[:,i] = sample_pcf.real.flatten()
        if scale:
            pcf = self.scale_snapshots( pcf)
        return pcf

    def scale_snapshots(self, pcf):
        """ 
        Scale the snapshots of the 2pcf in real space given different 
        saling schemes. Applies a minimum 0 mean scaling. Choose between
        None: (or baseline) zero mean each snapshot
        'max1':   scale every corner to have
        'fscale': filter out the volume fraction by division
        Parameters:
        -----------
        pcf:    numpy 2d-array of shape (?, n_s)
                sample wise arranged data of snapshots
        Returns:
        --------
        pcf:    numpy 2d-array of shape (?, n_s)
                sample wise shifted (and scaled) snapshots
        """
        vol = np.mean( pcf, 0 )**0.5
        pcf = pcf - vol**2 #zero mean
        if self.scaling == 'max1': #every corner has value 1
            pcf = pcf / ( vol -vol**2 )
        elif self.scaling == 'fscale': #take out the volume fraction
            pcf = pcf / vol  
        return pcf


    def get_xi( self, pcf, n_xi=None):
        """
        compute the reduced coefficients of the snapshots
        using the current reduced basis
        Parameters:
        -----------
        pcf:    numpy 2d-array of shape (?, n_s)
                snapshot data (preferably used for basis computation
        n_xi:   int, default None
                how many eigenmodes to consider for projection
        Returns:
        --------
        xi:     numpy 2d-array of shape (n_xi, n_s)
                reduced coefficients of the snapshots
        """
        return self.B.T[:n_xi] @ pcf

    def mean_projection_error( self, pcf, n_xi=None):
        """
        Relative projection error of <pcf> onto the current basis.
        NOTE the max( 0, .) below: if the basis represents the snapshot down to
        machine precision, ||xi||^2/||S||^2 comes out as 1+O(1e-16) and the bare
        expression returns NaN. NaN then silently passes every "< allowed_pdelta"
        test as False, i.e. it is counted as converged, which used to terminate
        the enrichment loop with a bogus 'converged' message.
        """
        xi = self.get_xi( pcf, n_xi=n_xi )
        if pcf.ndim == 1:
            pcf = pcf[None]
            xi = xi[None]#implying xi is a 1 vector too
        data_norm = np.linalg.norm( pcf,'fro')**2 #just ad ann axis that it always goes through
        p_delta = max( 0.0, 1.0- (np.linalg.norm( xi, 'fro')**2 / data_norm) )**0.5
        return p_delta


    def reorthogonalize_B( self, tolerance=10**-9):
        """
        Reorthogonalizes the reduced basis self.B
        if B.T @ B = np.eye() is vialoted by a certain treshold
        Note that this recombines the modes, i.e. afterwards they are no longer
        the singular vectors and self.Theta does not belong to them anymore.
        """
        ortho = self.B.T @ self.B
        #the diagonal alone is blind to loss of orthogonality between the modes,
        #which is exactly what the incremental update produces
        deviation = np.abs( ortho - np.eye( ortho.shape[0])).max()
        if deviation > tolerance:
            Lower = np.linalg.cholesky( ortho)
            self.B = self.B @ np.linalg.inv( Lower).T
            return 1
        return 0


    ########################################
    ### allocators and tracker functions ###
    def set_limits( self, truncation_limit=0.05, allowed_pdelta=0.05, n_converged=150):#hierfür vllt noch getter schreiben
        """
        Sets the "accuracy limits" for the truncation and enrichment
        Input
        truncation_limit - percentage of information to discard on basis computation
        allowed_pdelta   - projection error for which snapshots to buffer for enrichment
        n_converged      - number of consecutive snapshots with pdelta < allowed_pdelta for convergence criteria
        """
        self.truncation_limit = truncation_limit
        self.allowed_pdelta = allowed_pdelta
        self.n_converged = n_converged

    def set_S_sizes( self, n_orig=50, n_adjust=25 ): #hierfür vllt noch getter schreiben
        """
        sets the sizes of the snapshots matrices for the basis computations/enrichments
        n_orig   - number of snapshots for original basis construction
        n_adjust - number of snapshots for adjustment of the basis
        """
        self.n_orig = n_orig
        self.n_adjust = n_adjust

    def initialize_tracking_variables( self):
        """
        Initialize some tracking variables, these include:
        n_updates       - number of updates conducted
        n_reortho       - list, when the reorthogonalization was done
        N_em            - list, how many eigenmodes after the current enrichment step
        n_pdelta_S_orig - list, current projection error on S_0
        n_over          - list, accumulated number of snapshots over the tolerance for the enrichment
        n_under         - list, discarded number of snapshots unter the tolerance for the enrichment
        n_reortho       - list, if a reorthogonalization has been conducted for this enrichment step
        """
        self.n_updates = 0
        self.iteration_time = [time.time()]
        self.n_reortho = []
        self.N_em = []
        self.pdelta_S_orig = []
        self.n_over = []
        self.n_under = []
        self.n_reortho = []
        self.tracked_variables = dict() #other variables which are tracked from remote

    def update_tracking_variables( self, n_over=None, n_under=None, pdelta=None, reorthogonalize=True, printout=False, **tracked ):
        """ 
        update the tracking variables defined by "initialize_tracking_variables()
        every manually given tracking variable is optional
        pdelta:     float, default None
                    relative projection error on the original snapshots, *as a
                    fraction*, not in percent. If not given it is computed here
        printout:   bool, default True
                    whether or not the data should be printed at call
        **tracked:  kwargs,
                    which other variables to track while training. Will store them in
                    self.tracked_variables[ key] = [value1, value2,...]
                    Every list is kept at length self.n_updates, padded with nan
                    where a variable was not passed, so that all tracked
                    quantities can be plotted against each other and against
                    self.N_em without an off by one
        additional input:
        reorthogonalize - if a reorthogonalization is to be carried out with the "update_tracking_variables" call
        """
        if reorthogonalize == True:
            self.n_reortho.append( self.reorthogonalize_B() )
        self.n_updates += 1
        for key in set( self.tracked_variables) | set( tracked):
            #back fill keys which only show up later, pad the ones missing now
            values = self.tracked_variables.setdefault( key, (self.n_updates-1)*[np.nan] )
            values.append( tracked.get( key, np.nan) )
        self.iteration_time.append( time.time() - self.iteration_time[-1] )
        self.N_em.append( self.B.shape[1] )
        if not isinstance( pdelta, float) and self.s_orig is not None:
            #as a fraction, like every pdelta passed in from outside. This used
            #to be stored in percent, which made the first entry of
            #pdelta_S_orig inconsistent with all the following ones
            pdelta = self.mean_projection_error( self.s_orig )
        self.pdelta_S_orig.append( pdelta )
        self.n_over.append( n_over )
        self.n_under.append( n_under )
        if printout:
            print( f'    Current size of basis {self.N_em[-1]} after {self.n_updates} updates, projection error {100*pdelta:2.3f}' )
            print( f'    discarded {self.n_under[-1]} snapshots in the last iteration, {sum(self.n_under)} total' )
            print( f'    maximum number of discareded snapshots in a single update increment: {max( self.n_under) }' )




class FourierBasis(ReducedBasis):
    """
    Fourier basis is a special case of a Reduced Basis, computed in 
    "fourier space" (transformed to with fft)
    Has an additional function to truncate the eigenmodes to for 
    compuptational speedup and storage efficiency
    Tracks one more variable for debugging purposes
    """
    def __init__( self, computation_method='svd', *args, **kwargs):
        #explicitely writing an init method seems better (using the super method)
        super().__init__( computation_method, *args, **kwargs)
        self.corner_indexing = slice( None)
        self.corner_weights = None
        self.N_c = None
        self.truncation_energy_loss = 0.0
        self.is_shrunk = 0

    ############################################
    ### Fourier (corner) truncation of the data
    def set_corner_size( self, N_c, half=True):
        """
        Fix the corner size *before* the basis is computed, so that the
        snapshots are truncated at the source and everything downstream
        (svd, enrichment, projection) happens in the small space.
        This is the recommended way of using this class in 3d: the basis is
        then orthonormal in the truncated space by construction and the
        incremental update in adjust_basis stays exact.
        Parameters:
        -----------
        N_c:    int
                corner size, keeps the frequencies |k_i| <= N_c
        half:   bool, default True
                whether to additionally reduce to one hermitian half
        """
        self.N_c = N_c
        self.corner_indexing, self.corner_weights = hermitian_corner_indexing(
                self.resolution, N_c, half=half)
        self.is_shrunk = 2 if half else 1
        return self.corner_indexing.sum()

    def estimate_corner_size( self, images, tol=0.01, half=True, scale=True):
        """
        Choose the corner size from the spectrum of a few snapshots instead of
        from an already computed basis. Returns the smallest N_c for which the
        snapshot energy outside of the corners is below <tol>, i.e.

            sqrt( sum_{|k_i| > N_c} S(k)^2 / sum_k S(k)^2 ) < tol

        <tol> is therefore a lower bound for the projection error that any basis
        living on these corners can reach; pick it well below allowed_pdelta.
        Sets the corner size on self and returns (N_c, realised relative loss).
        Parameters:
        -----------
        images: numpy 2d-array of shape (prod(resolution), n_s)
                a handful of flattened images, 10-20 are plenty
        tol:    float, default 0.01
                tolerated relative loss of snapshot energy
        half:   bool, default True
                whether to additionally reduce to one hermitian half
        """
        ndim = len( self.resolution)
        was_shrunk, self.is_shrunk = self.is_shrunk, 0  #accumulate at full size
        energy = np.zeros( self.resolution)
        for i in range( images.shape[-1]):
            snapshot = self.correlation_function( images[:,i:i+1], scale=scale)
            energy += snapshot.reshape( self.resolution)**2
        self.is_shrunk = was_shrunk
        total = energy.sum()
        ## cumulative energy inside the corners, walking N_c outwards
        loss = 1.0
        for N_c in range( 1, min( self.resolution)//2):
            inside = np.ones( self.resolution, dtype=bool)
            for i in range( ndim):
                indexing = ndim*[ slice( None)]
                indexing[i] = slice( N_c+1, self.resolution[i]-N_c)
                inside[ tuple( indexing)] = False
            loss = max( 0.0, 1 - energy[ inside].sum()/total)**0.5
            if loss < tol:
                break
        else:
            print( 'WARNING: corners of the maximum size N_c=%d still discard %.4f '
                   'of the snapshot energy, requested was %.4f' % (N_c, loss, tol) )
        self.truncation_energy_loss = loss
        self.set_corner_size( N_c, half=half)
        return N_c, loss

    def restrict( self, S):
        """
        Restrict full resolution, flattened Fourier data to the current corner
        indexing, including the hermitian weights. Use this instead of indexing
        with self.corner_indexing by hand - the weights are what makes the
        restriction norm preserving.
        Parameters:
        -----------
        S:  numpy nd-array of shape (prod(resolution),) or (prod(resolution), n_s)
        Returns:
        --------
        S:  the same data restricted to the corners, unchanged if not shrunk
        """
        if not self.is_shrunk:
            return S
        S = S[ self.corner_indexing]
        if self.corner_weights is None:
            return S
        return S * (self.corner_weights if S.ndim == 1 else self.corner_weights[:,None])

    def corner_truncation( self, tol=0.01, inspected_mode=-1, shrink_basis=True, half=True):
        """
        Truncate an *already computed* basis to the low frequency corners, with
        the corner size determined by the error introduced in <inspected_mode>.
        Prefer set_corner_size()/estimate_corner_size() before the basis
        computation: restricting an existing basis leaves B.T @ B != I (the
        discarded tails are small but not zero), and adjust_basis amplifies that
        defect multiplicatively with every enrichment step until the basis
        diverges. If you do use this, reorthogonalize afterwards and keep
        reorthogonalizing after every update.
        Parameters:
        -----------
        tol:            float, default 0.01
                        maximum relative amount of mode energy discarded
        inspected_mode: int, default -1
                        which eigenmode to size the corners on. Assuming
                        increasingly higher frequencies, the last one is the
                        most demanding
        shrink_basis:   bool, default True
                        whether to actually shrink self.B, or only zero the
                        entries outside of the corners
        half:           bool, default True
                        whether to additionally reduce to one hermitian half
        """
        if self.is_shrunk:
            raise RuntimeError( 'basis is already truncated (is_shrunk=%d)' % self.is_shrunk)
        ndim = len( self.resolution)
        if not -self.B.shape[1] <= inspected_mode < self.B.shape[1]:
            inspected_mode = -1
        reference_mode = self.B[:,inspected_mode].reshape( self.resolution)
        ## note: norm( ref) - norm( truncated) measures the *square* of the
        ## discarded fraction (~e**2/2) and is far too optimistic, the discarded
        ## part itself is what has to be compared
        info_last = np.linalg.norm( reference_mode)
        for N_c in range( 1, min( self.resolution)//2):
            truncated_mode = reference_mode.copy()
            for i in range( ndim):
                indexing = ndim*[ slice( None)]
                #always keep the 0 frequency
                indexing[i] = slice( N_c+1, self.resolution[i]-N_c)
                truncated_mode[ tuple( indexing)] = 0
            rel_error = np.linalg.norm( reference_mode - truncated_mode) /info_last
            if rel_error < tol:
                break
        self.truncation_energy_loss = rel_error
        if not shrink_basis:
            ## keep the full size, only zero what is outside of the corners
            mask, _ = hermitian_corner_indexing( self.resolution, N_c, half=False)
            self.B[ ~mask] = 0
            self.N_c = N_c
            self.corner_indexing = mask
            self.corner_weights = None
            return N_c
        self.set_corner_size( N_c, half=half)
        self.B = self.restrict( self.B)
        if self.s_orig is not None:
            self.s_orig = None  #stored at full resolution, no longer compatible
        return N_c



    #####################################
    ### functionalities with return value 
    def correlation_function( self, images, scale=True):
        """
        Compute the 2pcf of the flattened image arrays and (optional) scale
        them with the same scheme used for the reduced basis
        Assumes row wise arranged flattened data which is reshaped to
        the original resolution (stored in self)
        If a corner size has been set, every snapshot is restricted to the
        corners right after its fft, i.e. the full resolution snapshot matrix
        is never allocated - only one image at a time.
        Parameters:
        -----------
        images: numpy nd-array of shape np.prod( self.resolution), n_s
                flattened and row wise arranged image data
        scale:  bool, default True
                whether the basis related scaling should be applied
        Returns:
        --------
        pcf_four:   numpy nd_array
                    column wise arranged 2pcf in Fourier space, restricted to
                    the corners (and weighted) if a corner size has been set
        """
        images = images if images.ndim > 1 else images[:,None]
        n_s = images.shape[-1]
        n_rows = self.corner_indexing.sum() if self.is_shrunk else images.shape[0]
        pcf_four = np.zeros( (n_rows, n_s), dtype=float )
        for i in range(n_s):
            sample_pcf_four = fftn( images[:,i].reshape( self.resolution) ).flatten()
            if self.is_shrunk:
                sample_pcf_four = sample_pcf_four[ self.corner_indexing]
            sample_pcf_four = np.conj(sample_pcf_four) * sample_pcf_four  #real up to roundoff errors
            pcf_four[:,i] = sample_pcf_four.real
        if scale:
            pcf_four = self.scale_snapshots( pcf_four)  #before the weights, row 0 is the 0 frequency
        if self.is_shrunk and self.corner_weights is not None:
            pcf_four = pcf_four * self.corner_weights[:,None]
        return pcf_four


    def scale_snapshots(self, pcf_four):
        """ 
        Scale the snapshots of the 2pcf in real space given different 
        saling schemes. Applies a minimum 0 mean scaling. Is equivalent
        to the scale_snapshots implemented for the parent method (after
        applying ifft) Choose between
        None: (or baseline) zero mean each snapshot
        'max1':   scale every corner to have
        'fscale': filter out the volume fraction by division
        Parameters:
        -----------
        pcf_four:   numpy 2d-array of shape (?, n_s)
                    sample wise arranged data of snapshots
        Returns:
        --------
        pcf_four:   numpy 2d-array of shape (?, n_s)
                    sample wise shifted (and scaled) snapshots
        """
        vol = pcf_four[0,:]**0.5
        if np.any( vol == 0):
            #the 0 frequency carries the volume fraction and is zeroed below, so
            #this means the snapshots have been scaled once already
            raise ValueError( 'snapshots have a vanishing 0 frequency, they were '
                              'most likely passed through correlation_function twice')
        pcf_four[0,:] = 0 #zero mean snapshot
        if self.scaling == 'max1': #every corner has value 1
            pcf_four = pcf_four /( vol -vol**2 )
        elif self.scaling == 'fscale': #take out the volume fraction
            pcf_four = pcf_four /( vol )
        return pcf_four

    
    def get_xi( self, pcf, n_xi=None):
        """
        compute the reduced coefficients given the current basis.
        Accepts snapshots either already restricted to the corners or at full
        resolution, in which case they are restricted here.
        """
        if pcf.shape[0] != self.B.shape[0]:
            pcf = self.restrict( pcf)
        return self.B[:,:n_xi].T @ pcf

    def total_projection_error( self, pcf, n_xi=None):
        """
        Projection error of the *untruncated* data, i.e. the error inside the
        corners combined with the energy that the corner truncation discarded.
        The two contributions are orthogonal, so they add in squares.
        """
        inside = self.mean_projection_error( pcf, n_xi=n_xi)
        return (inside**2 + self.truncation_energy_loss**2)**0.5

    def initialize_tracking_variables( self):
        """
        see the parent method for reference
        additional tracking variable:
        N_corner - total number of nonzero values at the current enrichment step
        """
        super().initialize_tracking_variables()
        self.N_corner = []


    def update_tracking_variables( self, *args, **kwargs):
        """
        see the parent method for reference, simply tracks also the
        size in the Fourier truncation if that has been implemented
        """
        super().update_tracking_variables( *args, **kwargs)
        self.N_corner.append( self.B.shape[0] if self.is_shrunk else None)
