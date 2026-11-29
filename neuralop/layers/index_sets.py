"""Fourier index sets used by spectral convolution backends."""

from math import ceil, prod
from typing import Optional, Sequence

import torch


class IndexSet:
    """Base class for index sets."""

    @property
    def n_dim(self):
        """Dimensionality of the index set."""
        # Default implementation assumes modes have been computed and returns shape[1].
        return self.modes().shape[1]

    @property
    def n_modes(self):
        """Number of modes in the index set."""
        # Default implementation assumes modes have been computed and returns shape[0].
        return self.modes().shape[0]

    def modes(self, device=None, radius=None):
        """
        Return the Fourier modes in the index set.

        This could be pre-computed, or generated on demand.
        This iterates over all the Fourier modes in the index set.
        We do not use this for RegularGridFFT and a real-valued field since then
        we can skip the Fourier modes in the last dimension that have negative mode
        by the conjugate symmetry of real-valued functions.

        Parameters
        ----------
        device : torch.device or None, optional
            Device on which to return the mode tensor.
        radius : int or float or None, optional
            Active radius to select from a nested radius-based index set. If
            None, return all modes stored by the index set. Index sets without a
            radius structure may ignore this argument.

        Returns
        -------
        torch.Tensor
            Integer tensor of shape ``(n_modes, n_dim)``.
        """
        raise NotImplementedError

class RadialIndexSet(IndexSet):

    @property
    def radius(self):
        return self._radius

    @radius.setter
    def radius(self, value):
        self._radius = value

    def radius_from_n_modes(self, n_modes):
        """Return the radius represented by ``n_modes[0]``.

        For legacy NeuralOp compatibility, ``n_modes`` is an ``n_dim``-
        dimensional tuple or list, but only ``n_modes[0]`` is used.
        """
        return None


class ExplicitIndexSet(IndexSet):
    """Index set defined by a given list of Fourier modes.

    Parameters
    ----------
    modes : torch.Tensor or Sequence[Sequence[int]]
        Integer tensor of shape ``(n_modes, n_dim)``.
    """

    def __init__(self, modes):
        modes = torch.as_tensor(modes, dtype=torch.long)
        if modes.ndim != 2:
            raise ValueError("modes must have shape (n_modes, n_dim)")
        self._modes = modes

    def modes(self, device=None, radius=None):
        if radius is not None:
            raise ValueError("ExplicitIndexSet does not support radius selection")
        return self._modes.to(device=device)


class HyperRectangleIndexSet(RadialIndexSet):
    """Hyperrectangular index set with product weights.

    With all weights equal to 1, ``radius`` determines the same number of
    modes in every direction.
    For example, ``radius=2`` and ``n_dim=2`` gives four modes per dimension,
    ``{-2, -1, 0, 1} x {-2, -1, 0, 1}``.
    Taking a half-integer radius gives an odd number of modes: ``radius=1.5`` gives
    ``{-1, 0, 1} x {-1, 0, 1}``.
    In general, the one-dimensional range with ``M = round(2 * radius)`` modes is
    ``{-M // 2, ..., M // 2 + M % 2 - 1}``, and the hyperrectangle is the
    Cartesian product of these ranges.

    Parameters
    ----------
    radius : int
        Radius used to derive the number of modes along each Fourier dimension.
        The active number of modes in each dimension is ``round(2 * radius * weight[j])``.
    n_dim : int
        Number of dimensions.
    weights : Sequence[float], optional
        Per-dimension weights. The active number of modes in each dimension is
        ``round(2 * radius * weight[j])``.

    References
    ----------
    .. [1] Li, Z. et al. "Fourier Neural Operator for Parametric Partial Differential
        Equations" (2021). ICLR 2021, https://arxiv.org/pdf/2010.08895.
    """

    def __init__(
        self,
        radius,
        n_dim,
        weights: Optional[Sequence[float]] = None,
    ):
        if weights is None:
            weights = [1.0] * n_dim
        elif len(weights) != n_dim:
            raise ValueError("weights must have length n_dim")
        self.weights = tuple(float(weight) for weight in weights)
        self._n_dim = n_dim
        self._set_radius(radius) # Also sets n_modes_per_dim

    def _set_radius(self, radius):
        # Internally we still keep n_modes_per_dim (as in the legacy interface)
        self.radius = radius
        self.n_modes_per_dim = self.n_modes_per_dim_for_radius(radius, self.weights)
        self._n_modes = prod(self.n_modes_per_dim)
        self._ranges = self.mode_ranges_from_n_modes_per_dim(self.n_modes_per_dim)

    @classmethod
    def from_n_modes_per_dim(cls, n_modes_per_dim):
        """Construct from (true) Fourier extents.

        ``n_modes_per_dim`` is the ``true_n_modes``. For real-valued fields,
        pass ``M`` rather than ``M // 2 + 1`` in the last dimension.

        Currently used by ``SpectralConv`` when constructing the default
        HyperRectangleIndexSet, not directly by the spectral transform backends.
        """
        n_modes_per_dim = tuple(int(n_mode) for n_mode in n_modes_per_dim)
        radius = n_modes_per_dim[0] / 2
        weights = [1.0]
        weights.extend(
            float(n_mode) / float(n_modes_per_dim[0])
            for n_mode in n_modes_per_dim[1:]
        )
        return cls(radius=radius, n_dim=len(n_modes_per_dim), weights=weights)

    @staticmethod
    def n_modes_per_dim_for_radius(radius, weights):
        """Return hyperrectangle extents for given ``radius`` and ``weights``.

        Used by ``RegularGridFFT`` to build regular-grid slices for the active
        hyperrectangle of given radius and weights.
        """
        return tuple(
            max(1, int(round(2 * radius * weight))) for weight in weights
        )

    @staticmethod
    def mode_ranges_from_n_modes_per_dim(n_modes_per_dim):
        """Return integer mode ranges for each extent.

        Used internally by ``HyperRectangleIndexSet``. Currently not called
        directly by ``RegularGridFFT`` or ``Rank1LatticeFFT``.
        """
        ranges = []
        for n_mode in n_modes_per_dim:
            negative_freqs = n_mode // 2
            positive_freqs = n_mode // 2 + n_mode % 2
            ranges.append((int(-negative_freqs), int(positive_freqs)))
        return tuple(ranges)

    @property
    def n_dim(self):
        """Dimensionality of the hyperrectangle."""
        return self._n_dim

    @property
    def n_modes(self):
        """Total number of modes in the hyperrectangle."""
        return self._n_modes

    @property
    def mode_ranges(self):
        """Stored integer ranges for the hyperrectangle."""
        return self._ranges

    def modes(self, device=None, radius=None):
        """Return the hyperrectangle modes, optionally at an active radius.

        Used by ``Rank1LatticeFFT``. ``RegularGridFFT`` uses
        ``n_modes_per_dim`` and ``n_modes_per_dim_for_radius`` instead so it can
        construct slice-based selections.
        """
        if radius is None:
            n_modes_per_dim = self.n_modes_per_dim
        else:
            n_modes_per_dim = self.n_modes_per_dim_for_radius(radius, self.weights)
        ranges = [
            torch.arange(start, stop, dtype=torch.long, device=device)
            for start, stop in self.mode_ranges_from_n_modes_per_dim(n_modes_per_dim)
        ]
        grids = torch.meshgrid(*ranges, indexing="ij")
        return torch.stack(grids, dim=-1).reshape(-1, len(n_modes_per_dim))

    def radius_from_n_modes(self, n_modes):
        """Return the radius radius represented by ``n_modes[0]``.

        For legacy NeuralOp compatibility, ``n_modes`` is an ``n_dim``-
        dimensional tuple or list, but only ``n_modes[0]`` is used. The
        active radius is ``n_modes[0] / (2 * weights[0])``.
        """
        return n_modes[0] / (2 * self.weights[0])


class HyperbolicCrossIndexSet(RadialIndexSet, ExplicitIndexSet):
    """Hyperbolic cross index set with product, order-dependent or POD weights.

    Modes satisfy
    ``prod(abs(k[j]) ** beta / weights[j] for k[j] != 0) / order_weights[q - 1] <= radius``
    with ``q`` the number of nonzero entries of ``k`` (no division for ``q = 0`` or ``order_weights=None``).
    In the notation of weighted Korobov spaces, ``r(k) = prod_{j in supp k} |k_j|^beta / rho_{supp k}`` with
    POD weights ``rho_u = Gamma_{|u|} prod_{j in u} gamma_j``: ``weights = gamma`` (product weights; all ones for
    pure order-dependent weights) and ``order_weights = (Gamma_1, ..., Gamma_d)``, ``Gamma_0 = 1``
    (``order_weights=None``: all ones, i.e. product weights). ``Gamma_q = 0`` excludes all modes with ``q``
    nonzero entries (a bound on the interaction order).
    Modes are ordered by integer radius blocks: all modes with radius <= 1,
    then the new modes with radius <= 2, and so on. ``radius_starts[r]`` gives
    the first index in ``modes()`` whose integer radius is ``r``.

    ``beta=0`` is treated as the exceptional hyperrectangle case. Otherwise
    ``beta`` must be at least 1.


    References
    ----------
    .. [1] Dilen, J., Keller, A., Kuo, F. Y., Nuyens, D. "Fourier Neural Operators
        with Rank-1 Lattice Points and Hyperbolic Cross" (2026).
        https://arxiv.org/abs/2606.08871.
    """

    def __init__(
        self,
        radius: int,
        n_dim: int,
        weights: Optional[Sequence[float]] = None,
        beta: float = 1.0,
        order_weights: Optional[Sequence[float]] = None,
    ):
        if weights is None:
            weights = [1.0] * n_dim
        else:
            weights = list(weights)
            if len(weights) != n_dim:
                raise ValueError("weights must have length n_dim")
        if beta != 0 and beta < 1:
            raise ValueError("beta must be at least 1 (or exceptionally zero)")
        self.weights = tuple(float(weight) for weight in weights)
        self.beta = float(beta)
        if order_weights is not None:
            order_weights = [float(g) for g in order_weights]
            if len(order_weights) < n_dim:          # orders beyond the given ones are excluded
                order_weights = order_weights + [0.0] * (n_dim - len(order_weights))
            if beta == 0:
                raise ValueError("order_weights need a hyperbolic cross (beta != 0)")
            if any(g < 0 for g in order_weights):
                raise ValueError("order_weights must be nonnegative")
            self.order_weights = tuple(order_weights[:n_dim])
        else:
            self.order_weights = None
        self._n_dim = n_dim
        self.set_radius(radius)

    @classmethod
    def from_n_modes_per_dim(cls, n_modes_per_dim, beta: float = 1.0):
        """Construct from (true) Fourier extents.

        ``n_modes_per_dim`` is the ``true_n_modes``. For real-valued fields,
        pass ``M`` rather than ``M // 2 + 1`` in the last dimension.
        """
        n_modes_per_dim = tuple(int(n_mode) for n_mode in n_modes_per_dim)
        radius = cls._radius_from_n_modes_per_dim(n_modes_per_dim[0], beta)
        weights = [1.0]
        if beta == 0:
            weights.extend(
                float(n_mode - 1) / float(n_modes_per_dim[0] - 1)
                for n_mode in n_modes_per_dim[1:]
            )
        else:
            weights.extend(
                (((n_mode - 1) / 2) ** beta) / radius
                for n_mode in n_modes_per_dim[1:]
            )
        return cls(radius=radius, n_dim=len(n_modes_per_dim), weights=weights, beta=beta)

    @staticmethod
    def _radius_from_n_modes_per_dim(n_modes_per_dim, beta):
        half_width = (n_modes_per_dim - 1) / 2
        if beta == 0:
            return half_width
        return half_width**beta

    def set_radius(self, radius):
        """Update the stored radius.

        Currently not called by ``RegularGridFFT`` or ``Rank1LatticeFFT``.
        """
        self.radius = radius
        self._modes, self.radius_starts = self._compute_modes(radius)

    def _compute_modes(self, radius):
        """Compute modes sorted by integer radius blocks.

        Internal helper used by ``set_radius``. Currently not called directly by
        ``RegularGridFFT`` or ``Rank1LatticeFFT``.
        """
        if self.beta == 0:
            max_modes = [int(radius * weight) for weight in self.weights]
            ranges = [
                torch.arange(-max_mode, max_mode + 1, dtype=torch.long)
                for max_mode in max_modes
            ]
            max_integer_radius = int(ceil(radius))
        else:
            # one nonzero coordinate: |k|^beta / weights[j] / Gamma_1 <= radius (order weights may enlarge the range)
            g1 = 1.0 if self.order_weights is None else max(1.0, max(self.order_weights))
            max_mode = ceil((radius * max(self.weights) * g1) ** (1 / self.beta))
            ranges = [torch.arange(-max_mode, max_mode + 1, dtype=torch.long)] * self._n_dim
            max_integer_radius = int(ceil(radius))
        n_dim = self._n_dim
        if self.beta == 0:
            grids = torch.meshgrid(*ranges, indexing="ij")
            modes = torch.stack(grids, dim=-1).reshape(-1, n_dim)
        else:
            # candidates in the same (lexicographic) order as the meshgrid above, but built coordinate by
            # coordinate with pruning, so the work grows with the size of the hyperbolic cross instead of
            # (2 max_mode + 1)^n_dim; the exact criterion below is then applied to these candidates unchanged
            modes = self._hyperbolic_cross_candidates(radius, max_mode)

        weights_tensor = torch.as_tensor(self.weights, dtype=torch.float64)
        if self.beta == 0:
            scaled_modes = torch.abs(modes).to(torch.float64) / weights_tensor
            mode_radii = torch.max(scaled_modes, dim=1).values
        else:
            abs_modes = torch.abs(modes).to(torch.float64)
            scaled_modes = abs_modes**self.beta / weights_tensor
            scaled_modes = torch.where(abs_modes == 0, 1, scaled_modes)
            mode_radii = torch.prod(scaled_modes, dim=1)
            if self.order_weights is not None:
                gamma = torch.as_tensor((1.0,) + self.order_weights, dtype=torch.float64)    # Gamma_0 = 1
                g = gamma[(modes != 0).sum(dim=1)]
                mode_radii = torch.where(g > 0, mode_radii / torch.where(g > 0, g, torch.ones_like(g)),
                                         torch.full_like(mode_radii, float("inf")))
        criterion = mode_radii <= radius
        modes = modes[criterion]
        mode_radii = mode_radii[criterion]

        integer_radii = torch.ceil(mode_radii).to(torch.long)
        radius_starts = [0] * (max_integer_radius + 2)
        ordered_modes = []
        start = 0
        for integer_radius in range(max_integer_radius + 1):
            radius_starts[integer_radius] = start
            block = modes[integer_radii == integer_radius]
            if block.numel():
                order = torch.argsort(torch.sum(torch.abs(block), dim=1))
                block = block[order]
                ordered_modes.append(block)
                start += block.shape[0]
        radius_starts[max_integer_radius + 1] = start

        if ordered_modes:
            modes = torch.cat(ordered_modes, dim=0)
        else:
            modes = modes.reshape(0, n_dim)
        return modes, radius_starts

    def _hyperbolic_cross_candidates(self, radius, max_mode):
        """All k in [-max_mode, max_mode]^n_dim that can satisfy the criterion, in lexicographic order (first
        coordinate slowest, as meshgrid "ij"): a superset, see `_recursive_candidates`."""
        values = torch.arange(-max_mode, max_mode + 1, dtype=torch.long)
        abs_v = torch.abs(values).to(torch.float64)
        factors = []
        for j in range(self._n_dim):
            f = abs_v ** self.beta / self.weights[j]
            factors.append(torch.where(abs_v == 0, torch.ones_like(f), f))
        return _recursive_candidates(radius, values, factors, "prod", self.order_weights)

    def modes(self, device=None, radius=None):
        """Return stored hyperbolic-cross modes, optionally truncated by radius."""
        if radius is None:
            modes = self._modes
        else:
            radius = int(radius)
            if radius >= len(self.radius_starts) - 1:
                modes = self._modes
            else:
                modes = self._modes[: self.radius_starts[radius + 1]]
        return modes.to(device=device)

    def radius_from_n_modes(self, n_modes):
        """Return the radius radius represented by ``n_modes[0]``.

        For legacy NeuralOp compatibility, ``n_modes`` is an ``n_dim``-
        dimensional tuple or list, but only ``n_modes[0]`` is used. The
        active radius is ``((n_modes[0] - 1) / 2) ** beta / weights[0]``.
        """
        half_width = (n_modes[0] - 1) / 2
        if self.beta == 0:
            return half_width / self.weights[0]
        return half_width**self.beta / self.weights[0]


# ----------------------------------------------------------------------------- weighted index sets (general r(h))
def _recursive_candidates(radius, values, factors, combine="prod", order_weights=None, rel_tol=1e-9):
    """Candidates for {k : r(k) <= radius}, r(k) = (combine_j factors[j][k_j]) / Gamma_{|supp k|}, built coordinate
    by coordinate, in lexicographic order (first coordinate slowest), as a superset: a prefix is kept while the
    smallest value it can still reach does not exceed radius by more than rel_tol (relative). The caller applies
    the exact criterion to the result.

    values: (n_values,) the integer values of one coordinate; factors: one (n_values,) float64 tensor per
    coordinate, with the neutral element of `combine` at value 0 (1 for "prod", 0 for "sum" and "max") and
    nonnegative entries; order_weights: (Gamma_1, ..., Gamma_d) or None (Gamma_q = 0 excludes order q)."""
    n_dim = len(factors)
    neutral = {"prod": 1.0, "sum": 0.0, "max": 0.0}[combine]
    op = {"prod": torch.mul, "sum": torch.add, "max": torch.maximum}[combine]
    # the smallest possible combined value of the coordinates j, ..., n_dim-1 (a coordinate may always be 0)
    rest = [neutral] * (n_dim + 1)
    for j in range(n_dim - 1, -1, -1):
        m = min(neutral, float(factors[j].min()))
        rest[j] = {"prod": rest[j + 1] * m, "sum": rest[j + 1] + m, "max": max(rest[j + 1], m)}[combine]
    bound = radius * (1 + rel_tol)
    if order_weights is not None:
        gamma = (1.0,) + tuple(order_weights) + (0.0,) * (n_dim - len(order_weights))
        best_gamma = [[max(gamma[q:q + (n_dim - j) + 1]) for q in range(n_dim + 1)] for j in range(n_dim + 1)]
    prefix = torch.zeros(1, 0, dtype=torch.long)
    acc = torch.full((1,), neutral, dtype=torch.float64)
    support = torch.zeros(1, dtype=torch.long)
    nonzero_v = values != 0
    for j in range(n_dim):
        # extend every prefix by every value (prefix-major, value-minor: keeps the lexicographic order)
        new_acc = op(acc[:, None], factors[j][None, :])                        # (n_prefix, n_values)
        reach = op(new_acc, torch.full_like(new_acc, rest[j + 1])) if combine != "prod" else new_acc * rest[j + 1]
        new_support = support[:, None] + nonzero_v[None, :].long()
        if order_weights is None:
            keep = reach <= bound
        else:
            bg = torch.as_tensor(best_gamma[j + 1], dtype=torch.float64)[new_support]
            keep = (bg > 0) & (reach <= bound * bg)
        rows, cols = keep.nonzero(as_tuple=True)                              # row-major: ordered
        prefix = torch.cat([prefix[rows], values[cols][:, None]], dim=1)
        acc = new_acc[rows, cols]
        support = new_support[rows, cols]
    return prefix


def weighted_index_set(radius, n_dim, combine="prod", cost=None, beta=1.0, weights=None, order_weights=None,
                       max_value=10**6):
    """Weighted index set {h in Z^d : r(h) <= radius} with

        r(h) = ( combine_{j in supp h} cost(|h_j|) / weights[j] ) / Gamma_{|supp h|},

    combine in {"prod", "sum", "max"}, cost(k) = k**beta by default (any nondecreasing, positive function of
    k >= 1, vectorised), product weights `weights` (gamma_j, default 1) and order weights
    `order_weights` = (Gamma_1, ..., Gamma_d) (default 1; Gamma_q = 0 excludes q nonzero entries). Then
    r(h_1, ..., h_k, 0, ..., 0) = r(h_1, ..., h_k), which is what the recursive construction needs. Examples:
      combine="prod", cost=k^(2 omega): the weighted hyperbolic cross of weighted Korobov spaces, with product,
          order-dependent or POD weights rho_u = Gamma_{|u|} prod_{j in u} gamma_j;
      combine="sum", cost=k: weighted total degree (weighted degree of exactness);
      combine="max": weighted box (hyperrectangle).
    Built coordinate by coordinate (work proportional to the size of the set, not (2m+1)^d). Returns an
    ExplicitIndexSet, modes sorted by r (ties lexicographic), with the radii as attribute `radii`."""
    weights = [1.0] * n_dim if weights is None else [float(w) for w in weights]
    if len(weights) != n_dim:
        raise ValueError("weights must have length n_dim")
    if combine not in ("prod", "sum", "max"):
        raise ValueError(combine)
    cost = (lambda k: k ** beta) if cost is None else cost
    neutral = 1.0 if combine == "prod" else 0.0
    gmax = 1.0 if order_weights is None else max(1.0, max(float(g) for g in order_weights))
    # the largest |h_j| that can occur: a single coordinate with all others 0 (for "prod" the others may also
    # contribute factors < 1 when weights > 1: take that into account)
    others = 1.0
    if combine == "prod":
        c1 = float(cost(torch.ones(1, dtype=torch.float64))[0])
        others = min(1.0, c1 / max(weights)) ** (n_dim - 1)
    k_max = 0
    for k in range(1, max_value + 1):
        ck = float(cost(torch.tensor([float(k)], dtype=torch.float64))[0])
        if ck / max(weights) * (others if combine == "prod" else 1.0) > radius * gmax * (1 + 1e-9):
            break
        k_max = k
    else:
        raise ValueError("the cost does not grow beyond the radius: no finite index set")
    values = torch.arange(-k_max, k_max + 1, dtype=torch.long)
    abs_v = torch.abs(values).to(torch.float64)
    c = cost(torch.where(abs_v == 0, torch.ones_like(abs_v), abs_v))
    factors = [torch.where(abs_v == 0, torch.full_like(abs_v, neutral), c / w) for w in weights]
    cand = _recursive_candidates(radius, values, factors, combine, order_weights)
    # the exact criterion
    idx = cand + k_max
    f = torch.stack([factors[j][idx[:, j]] for j in range(n_dim)], dim=1) if n_dim else torch.zeros(len(cand), 0)
    r = {"prod": lambda t: t.prod(dim=1), "sum": lambda t: t.sum(dim=1), "max": lambda t: t.amax(dim=1)}[combine](f)
    if order_weights is not None:
        gamma = torch.as_tensor((1.0,) + tuple(float(g) for g in order_weights) + (0.0,) * n_dim,
                                dtype=torch.float64)[: n_dim + 1]
        g = gamma[(cand != 0).sum(dim=1)]
        r = torch.where(g > 0, r / torch.where(g > 0, g, torch.ones_like(g)), torch.full_like(r, float("inf")))
    keep = r <= radius
    cand, r = cand[keep], r[keep]
    order = torch.sort(r, stable=True).indices                 # by radius; ties keep the lexicographic order
    out = ExplicitIndexSet(cand[order])
    out.radii = r[order]
    return out


# ----------------------------------------------------------------------------- lower sets from a given r(h)
def lower_set(r, n_dim, radius, max_value=10**4, check=True, lattice=None, update=None):
    """The index set {h in Z^d : r(h) <= radius} for a given, computable r.

    r is either
      - a vectorised function, (N, n_dim) long tensor -> (N,) float tensor (it sees the whole vector h), or
      - an *updatable* radius: an object with
            initial()               -> state of the zero vector (a tensor, or a tuple of tensors, batch size 1),
            extend(state, j, h_j)   -> state of the vectors with coordinate j set to h_j (all coordinates after
                                       j still 0), for a batch of states and a (N,) long tensor h_j,
            radius(state)           -> (N,) float tensor, r of those vectors;
        then each evaluation costs O(1) instead of O(d) (e.g. `PODRadius`: product and support size).
    update: True / False forces the updatable / the plain path (default: updatable if r has `extend`).
    Weights inside r are themselves computable functions (e.g. POD weights rho_u = Gamma_{|u|} prod gamma_j).

    Condition: r is monotone, r(k) <= r(h) whenever |k_j| <= |h_j| for all j, so the set is downward closed (a
    lower set). Built coordinate by coordinate: every vector built so far (zeros in the remaining coordinates) is
    extended by h_j = +1, +2, ... and -1, -2, ... until r exceeds the radius; at most about 3 d |set| evaluations.
    The set is kept as a tree (parent index and value per coordinate), the n_dim-dimensional modes are only
    assembled at the end: O(d |set|) work and memory for an updatable r.

    check: verify monotonicity along the construction (raises ValueError if r decreases when a coordinate grows).
    lattice: optional (z, n); then the result also carries `positions` = h.z mod n (1D FFT positions of a rank-1
    lattice). Returns an ExplicitIndexSet, modes sorted by r (ties lexicographic), with attribute `radii`."""
    use_update = hasattr(r, "extend") if update is None else bool(update)
    if use_update:
        modes, radii = _lower_set_updatable(r, n_dim, radius, max_value, check)
    else:
        modes, radii = _lower_set_plain(r, n_dim, radius, max_value, check)
    # sort lexicographically, then stably by r
    if len(modes):
        order = torch.argsort(modes[:, n_dim - 1], stable=True)
        for j in range(n_dim - 2, -1, -1):
            order = order[torch.argsort(modes[order, j], stable=True)]
        modes, radii = modes[order], radii[order]
        order = torch.sort(radii, stable=True).indices
        modes, radii = modes[order], radii[order]
    return _with_radii(ExplicitIndexSet(modes), radii, lattice)


def _not_monotone():
    return ValueError("r is not monotone in |h_j| (e.g. product weights > 1 or order weights increasing with the "
                      "order): the recursive construction would not give the full set")


def _lower_set_plain(r, n_dim, radius, max_value, check):
    zero = torch.zeros(1, n_dim, dtype=torch.long)
    r0 = torch.as_tensor(r(zero), dtype=torch.float64)
    if float(r0[0]) > radius:
        return zero[:0], r0[:0]
    modes, rad = zero, r0
    for j in range(n_dim):
        parts, prad = [modes], [rad]                      # h_j = 0
        for sign in (1, -1):
            active, arad = modes, rad
            for t in range(1, max_value + 1):
                cand = active.clone()
                cand[:, j] = sign * t
                rr = torch.as_tensor(r(cand), dtype=torch.float64)
                if check and bool((rr < arad * (1 - 1e-12)).any()):
                    raise _not_monotone()
                ok = rr <= radius
                if not bool(ok.any()):
                    break
                parts.append(cand[ok]); prad.append(rr[ok])
                active, arad = active[ok], rr[ok]         # by monotonicity only these can go further
            else:
                raise ValueError(f"r does not exceed the radius along coordinate {j}: no finite set")
        modes, rad = torch.cat(parts, dim=0), torch.cat(prad)
    return modes, rad


def _tmap(f, *states):
    """apply f to a state (tensor) or to the tensors of a tuple state"""
    if isinstance(states[0], tuple):
        return tuple(f(*parts) for parts in zip(*states))
    return f(*states)


def _lower_set_updatable(r, n_dim, radius, max_value, check):
    state = r.initial()
    rad = torch.as_tensor(r.radius(state), dtype=torch.float64)
    if float(rad[0]) > radius:
        return torch.zeros(0, n_dim, dtype=torch.long), rad[:0]
    parents, values = [], []                              # per coordinate: parent index and value of each node
    for j in range(n_dim):
        n = len(rad)
        par, val, sts, rads = [torch.arange(n)], [torch.zeros(n, dtype=torch.long)], [state], [rad]
        for sign in (1, -1):
            act = torch.arange(n)
            for t in range(1, max_value + 1):
                if len(act) == 0:
                    break
                base = _tmap(lambda x: x[act], state)
                cand = r.extend(base, j, torch.full((len(act),), sign * t, dtype=torch.long))
                rr = torch.as_tensor(r.radius(cand), dtype=torch.float64)
                if check and bool((rr < rads[0][act] * (1 - 1e-12)).any()):
                    raise _not_monotone()
                ok = rr <= radius
                if not bool(ok.any()):
                    break
                par.append(act[ok]); val.append(torch.full((int(ok.sum()),), sign * t, dtype=torch.long))
                sts.append(_tmap(lambda x: x[ok], cand)); rads.append(rr[ok])
                act = act[ok]
            else:
                raise ValueError(f"r does not exceed the radius along coordinate {j}: no finite set")
        parents.append(torch.cat(par)); values.append(torch.cat(val))
        state = _tmap(lambda *xs: torch.cat(xs), *sts)
        rad = torch.cat(rads)
    # assemble the modes from the tree: follow the parents back from the last coordinate
    modes = torch.zeros(len(rad), n_dim, dtype=torch.long)
    idx = torch.arange(len(rad))
    for j in range(n_dim - 1, -1, -1):
        modes[:, j] = values[j][idx]
        idx = parents[j][idx]
    return modes, rad


def _with_radii(index_set, radii, lattice):
    index_set.radii = radii
    if lattice is not None:
        z, n = lattice
        z = torch.as_tensor(z, dtype=torch.long)
        index_set.positions = (index_set.modes() * z).sum(dim=1) % int(n)
    return index_set


class PODRadius:
    """r(h) = prod_{j in supp h} |h_j|^beta / rho_{supp h}, POD weights rho_u = Gamma_{|u|} prod_{j in u} gamma_j, with
    weights(j) -> gamma_j and order_weights(q) -> Gamma_q computable functions (None: all ones; Gamma_0 = 1).
    Monotone if gamma_j <= 1 and Gamma_q nonincreasing. Usable by `lower_set` both as a plain function (calling it
    on (N, d) modes) and as an updatable radius (state: product over the support and the support size)."""

    def __init__(self, beta, weights=None, order_weights=None):
        self.beta, self.weights, self.order_weights = float(beta), weights, order_weights
        self._g, self._G = {}, {}

    def _gamma(self, j):
        if j not in self._g:
            self._g[j] = 1.0 if self.weights is None else float(self.weights(j))
        return self._g[j]

    def _Gamma(self, q):
        q = int(q)
        if q not in self._G:
            self._G[q] = 1.0 if (self.order_weights is None or q == 0) else float(self.order_weights(q))
        return self._G[q]

    def _divide(self, prod, q):
        G = torch.as_tensor([self._Gamma(k) for k in range(int(q.max()) + 1)], dtype=torch.float64)[q]
        return torch.where(G > 0, prod / torch.where(G > 0, G, torch.ones_like(G)), torch.full_like(prod, float("inf")))

    def __call__(self, h):                                  # plain function
        a = h.abs().to(torch.float64)
        g = torch.as_tensor([self._gamma(j) for j in range(h.shape[1])], dtype=torch.float64)
        prod = torch.where(a == 0, torch.ones_like(a), a ** self.beta / g).prod(dim=1)
        return self._divide(prod, (h != 0).sum(dim=1))

    def initial(self):                                      # updatable radius
        return (torch.ones(1, dtype=torch.float64), torch.zeros(1, dtype=torch.long))

    def extend(self, state, j, hj):
        prod, q = state
        a = hj.abs().to(torch.float64)
        f = torch.where(a == 0, torch.ones_like(a), a ** self.beta / self._gamma(j))
        return (prod * f, q + (hj != 0).long())

    def radius(self, state):
        prod, q = state
        return self._divide(prod, q)


def pod_radius(beta, weights=None, order_weights=None):
    """POD radius as a plain function (see PODRadius, which can also be updated coordinate by coordinate)."""
    return PODRadius(beta, weights, order_weights)
