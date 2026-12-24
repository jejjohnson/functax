"""Plans: a scheme frozen for one source and one target, f̂(X_*) = H 𝒮(y).

A plan holds a fit c = 𝒮(y), from the N samples y to the coefficients c, a
read-out H, from c to the values f̂ at the M targets X_*, and the policies. It
is built once (the locate and the weights are paid then) and applied to every
field, and its adjoint 𝒮ᵀ Hᵀ sends residuals back. Building may use the host;
applying traces. Two plans compose into one (``outer @ inner``, a `ComposedPlan`), a
plan on a grid target cuts to a window of it (``plan[window]``, a
`WindowedPlan`), and a local plan exports its stencil for gaussx
(`Plan.to_gaussx`) or as a SciPy sparse matrix (`Plan.to_scipy`).
"""

from __future__ import annotations

from functax._src._backend import import_scipy, is_tracer, require_jax


require_jax(__name__)

import dataclasses
import io
import math
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from functax._src.interp._compose import compose
from functax._src.interp._derivative import ReadGeometry, derivative_stencil
from functax._src.interp._fit import Fit, Identity
from functax._src.interp._policies import Policies
from functax._src.interp._stencil import Readout, Stencil
from functax._typing import Shape
from functax.exceptions import PolicyError, ValidationError


__all__ = [
    "ComposedPlan",
    "DerivativePlan",
    "Plan",
    "WindowedPlan",
]


class Plan(eqx.Module):
    """f̂(X_*) = H 𝒮(y), fitted once, applied to many fields.

    Invalid rows (targets outside the domain under ``outside="nan"``, or with
    no weight left under ``missing="renormalise"``) read ``fill_value``.

    Args:
        fit: 𝒮, from samples to coefficients (`Identity` for local schemes).
        read: H, from coefficients to target values (a `Stencil` here).
        policies: The outside, missing and boundary rules the plan was built
            with; ``missing`` and ``fill_value`` act when it is applied.
        local: What the stencil was built from, which `derivative` needs: a
            `LocalGeometry` for a local scheme, a `HermiteGeometry` for a
            1-D series scheme, ``None`` for a plan built by hand.
        target_shape: The shape of a grid target, whose nodes are the rows in
            row-major order (``einx.id("... y x -> ... (y x)")``); ``None``
            for a flat list of M targets. `__getitem__` cuts windows of it.

    Raises:
        ValidationError: If ``target_shape`` does not hold the plan's M rows.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, Points
        >>> from functax.interp import Linear
        >>> plan = Linear().plan(
        ...     Axis(jnp.arange(4.0)), Points(jnp.array([[0.5], [2.25], [9.0]]))
        ... )
        >>> plan(jnp.array([0.0, 10.0, 20.0, 30.0])).tolist()
        [5.0, 22.5, nan]
        >>> plan.adjoint(jnp.ones(3)).tolist()
        [0.5, 0.5, 0.75, 0.25]
    """

    fit: Fit
    read: Readout
    policies: Policies = eqx.field(default_factory=Policies)
    local: ReadGeometry | None = None
    target_shape: Shape | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        n_target = self.read.valid.shape[0]
        if self.target_shape is not None and math.prod(self.target_shape) != n_target:
            msg = (
                f"'target_shape' {self.target_shape} must hold the plan's "
                f"{n_target} target rows"
            )
            raise ValidationError(msg)

    @property
    def valid(self) -> Bool[Array, " target"]:
        """Whether each target row is a real read-out (before missing samples)."""
        return self.read.valid

    @property
    def grid_shape(self) -> Shape:
        """The shape of the targets: ``target_shape``, or (M,) for a flat list."""
        if self.target_shape is None:
            return (self.read.valid.shape[0],)
        return self.target_shape

    def __matmul__(self, inner: Plan) -> ComposedPlan:
        """``inner`` then this plan, as one `ComposedPlan`: H_self H_inner 𝒮_inner."""
        return ComposedPlan(self, inner)

    def __getitem__(self, window: slice | tuple[slice, ...]) -> WindowedPlan:
        """The rows of the targets inside ``window``, as a `WindowedPlan`."""
        return WindowedPlan(self, window)

    def to_gaussx(self) -> tuple[Int[Array, "target tap"], Float[Array, "target tap"]]:
        """The stencil arrays (iₖₛ, wₖₛ) in gaussx's row layout, invalid rows zeroed.

        Row k of H has weights wₖₛ at source indices iₖₛ for its S taps
        s = 1, …, S, repeated indices adding: the ``(interp_indices,
        interp_values)`` of gaussx's ``InterpolatedOperator`` (W K Wᵀ, with
        W = H), and the rows of a ``SparseOperator``. Invalid rows get index 0
        and weight 0, so H is the linear map of `operator`. Nothing from gaussx
        is imported.

        Returns:
            The (M, S) indices and the (M, S) weights.

        Raises:
            PolicyError: If the plan is not local (identity fit, stencil
                read-out), or its weights depend on the data
                (``missing="renormalise"``).

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.geometry import Axis, Points
            >>> from functax.interp import Linear
            >>> plan = Linear().plan(
            ...     Axis(jnp.arange(4.0)), Points(jnp.array([[0.5], [9.0]]))
            ... )
            >>> indices, weights = plan.to_gaussx()
            >>> indices.tolist(), weights.tolist()
            ([[0, 1], [0, 0]], [[0.5, 0.5], [0.0, 0.0]])
        """
        stencil = self._fixed_stencil("to_gaussx()")
        if stencil.n_target == 0:
            return stencil.indices, stencil.weights
        valid = self.valid
        zero_index = jnp.zeros((), stencil.indices.dtype)
        zero_weight = jnp.zeros((), stencil.weights.dtype)
        # iₖₛ ← 0 and wₖₛ ← 0 on invalid rows
        indices = einx.where(
            "target, target tap, -> target tap", valid, stencil.indices, zero_index
        )
        weights = einx.where(
            "target, target tap, -> target tap", valid, stencil.weights, zero_weight
        )
        return indices, weights

    def to_scipy(self) -> tuple[Any, np.ndarray]:
        """H as a SciPy sparse matrix, and which of its rows are real read-outs.

        Build the weights once, then apply them to many NumPy fields without
        JAX: ``H @ field.ravel()`` reads one field, ``H @ fields`` one field per
        column, and ``H.T @ residual`` is `adjoint`. Row k has the weights wₖₛ
        at the source indices iₖₛ, repeated indices summed. An invalid row is
        empty, so H is the linear map of `operator` and reads 0 there, where
        the plan writes ``fill_value``.

        The policies stay behind: write your own fill value where ``valid`` is
        false, and under ``missing="fill"`` replace the non-finite samples
        before you apply H. A NaN sample spreads to the rows that read it, as
        it does in the plan, also through a weight of 0.

        Returns:
            H, a ``scipy.sparse.csr_array`` of shape (M, N) in the dtype of the
            weights, and ``valid``, M booleans.

        Raises:
            PolicyError: If the plan is not local (identity fit, stencil
                read-out), so its weights are not sparse, or they depend on the
                data (``missing="renormalise"``).
            ValidationError: If the plan is traced (export it outside ``jit``),
                or its weights are not float32 or float64.
            MissingExtraError: If SciPy (the ``functax[scipy]`` extra) is
                missing.

        Examples:
            >>> import jax.numpy as jnp
            >>> import numpy as np
            >>> from functax.geometry import Axis, Points
            >>> from functax.interp import Linear
            >>> plan = Linear().plan(
            ...     Axis(jnp.arange(4.0)), Points(jnp.array([[0.5], [2.25], [9.0]]))
            ... )
            >>> H, valid = plan.to_scipy()
            >>> H.shape, valid.tolist()
            ((3, 4), [True, True, False])
            >>> field = np.array([0.0, 10.0, 20.0, 30.0])
            >>> np.where(valid, H @ field, np.nan).tolist()
            [5.0, 22.5, nan]
        """
        stencil = self._fixed_stencil("to_scipy()")
        leaves = (stencil.indices, stencil.weights, stencil.valid)
        if any(is_tracer(leaf) for leaf in leaves):
            msg = "to_scipy() needs a concrete plan; export it outside jit"
            raise ValidationError(msg)
        if stencil.weights.dtype not in (jnp.float32, jnp.float64):
            msg = (
                "to_scipy() needs float32 or float64 weights, which SciPy's sparse "
                f"matrices support, got {stencil.weights.dtype}"
            )
            raise ValidationError(msg)
        sparse = import_scipy("sparse", needed_by="Plan.to_scipy")
        valid = np.array(stencil.valid)
        # an invalid row holds no entry, so no sample reaches it, NaN or not
        indices = np.asarray(stencil.indices)[valid]
        weights = np.asarray(stencil.weights)[valid]
        row_sizes = np.where(valid, stencil.n_taps, 0)
        row_ends = np.cumsum(row_sizes)
        row_starts = np.concatenate([[0], row_ends])
        # flatten copies, so SciPy never writes into the plan's arrays
        entries = (weights.flatten(), indices.flatten(), row_starts)
        shape = (stencil.n_target, stencil.n_source)
        matrix = sparse.csr_array(entries, shape=shape)
        # repeated indices add; a weight of 0 stays, and still carries a NaN
        matrix.sum_duplicates()
        return matrix, valid

    def _fixed_stencil(self, what: str) -> Stencil:
        """The plan's stencil, for an export of weights that must not change."""
        stencil = self._local_stencil(what)
        if self.policies.missing == "renormalise":
            msg = (
                f"{what} needs fixed weights, but under missing='renormalise' "
                "they depend on the data"
            )
            raise PolicyError(msg)
        return stencil

    def _fill(
        self, data: Float[Array, "*batch source"]
    ) -> Float[Array, "*batch source"]:
        """Replace non-finite samples by ``fill_value`` under ``missing="fill"``."""
        fill = jnp.asarray(self.policies.fill_value, dtype=data.dtype)
        finite = jnp.isfinite(data)
        # yⱼ ← y_fill where yⱼ is not finite
        return jnp.where(finite, data, fill)

    def __call__(
        self, data: Float[Array, "*batch source"]
    ) -> Float[Array, "*batch target"]:
        """f̂(X_*) = H 𝒮(y) over any leading batch dims, ``fill_value`` at invalid rows.

        Algorithm:
            1. Under ``missing="fill"``, replace non-finite samples by
               ``fill_value``.
            2. Fit and read, c = 𝒮(y) and f̂ = H c; under
               ``missing="renormalise"``, read only the finite samples and
               divide each row by the weight left.
            3. Write ``fill_value`` at invalid rows and rows with no weight.

        Args:
            data: y, the samples, with the flat source last.

        Returns:
            f̂ at the targets, with the targets last.
        """
        data = jnp.asarray(data)
        if self.policies.missing == "fill":
            data = self._fill(data)
        if self.valid.shape[0] == 0:
            # no targets: nothing to mask, and einx rejects zero-length axes
            coefficients = self.fit.apply(data)
            return self.read.apply(coefficients)
        if self.policies.missing == "renormalise":
            values, supported = self._renormalised(data)
        else:
            # c = 𝒮(y)
            coefficients = self.fit.apply(data)
            # f̂ = H c
            values = self.read.apply(coefficients)
            supported = jnp.ones(values.shape, dtype=bool)
        valid = einx.logical_and(
            "... target, target -> ... target", supported, self.valid
        )
        fill = jnp.asarray(self.policies.fill_value, dtype=values.dtype)
        # f̂ₖ ← y_fill on invalid rows
        return jnp.where(valid, values, fill)

    def _renormalised(
        self, data: Float[Array, "*batch source"]
    ) -> tuple[Float[Array, "*batch target"], Bool[Array, "*batch target"]]:
        """∑ₛ wₖₛ y[iₖₛ] / ∑ₛ wₖₛ over the finite samples, where any are left."""
        stencil = self._local_stencil("missing='renormalise'")
        # y[iₖₛ]
        gathered = data[..., stencil.indices]
        finite = jnp.isfinite(gathered)
        zero = jnp.zeros((), data.dtype)
        # drop the taps at missing samples, then divide by the weight left
        weights = einx.where(
            "... target tap, target tap, -> ... target tap",
            finite,
            stencil.weights,
            zero,
        )
        safe = jnp.where(finite, gathered, zero)
        # ∑ₛ wₖₛ over the finite taps
        total = einx.sum("... target [tap]", weights)
        # ∑ₛ wₖₛ y[iₖₛ] over the finite taps
        weighted = einx.dot(
            "... target tap, ... target tap -> ... target", safe, weights
        )
        supported = total != 0
        one = jnp.ones((), total.dtype)
        safe_total = jnp.where(supported, total, one)
        # f̂ₖ = ∑ₛ wₖₛ y[iₖₛ] / ∑ₛ wₖₛ
        renormalised = weighted / safe_total
        return renormalised, supported

    def _local_stencil(self, what: str) -> Stencil:
        """The plan's stencil, for policies defined only on local read-outs."""
        if not isinstance(self.fit, Identity) or not isinstance(self.read, Stencil):
            msg = f"{what} needs a local plan (identity fit, stencil read-out)"
            raise PolicyError(msg)
        return self.read

    def adjoint(
        self, residual: Float[Array, "*batch target"]
    ) -> Float[Array, "*batch source"]:
        """g = 𝒮ᵀ Hᵀ r over any leading batch dims; invalid rows contribute nothing.

        Residuals at invalid rows are zeroed first, so a NaN written there by
        the forward pass cannot spread through the scatter.

        Args:
            residual: r at the targets, with the targets last.

        Returns:
            g on the flat source.
        """
        residual = jnp.asarray(residual)
        if self.valid.shape[0] > 0:
            zero = jnp.zeros((), residual.dtype)
            # rₖ ← 0 on invalid rows
            residual = einx.where(
                "target, ... target, -> ... target", self.valid, residual, zero
            )
        # Hᵀ r
        read_adjoint = self.read.apply_adjoint(residual)
        # g = 𝒮ᵀ Hᵀ r
        return self.fit.apply_adjoint(read_adjoint)

    def operator(self) -> lx.FunctionLinearOperator:
        """H 𝒮 as one (M, N) lineax operator, with zero rows where invalid.

        The fill value is not part of the linear map, so ``operator().mv(y)``
        is 0 where `__call__` writes ``fill_value``; its transpose is `adjoint`.

        Returns:
            A ``lineax.FunctionLinearOperator`` from ℝᴺ to ℝᴹ.

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.geometry import Axis, Points
            >>> from functax.interp import Linear
            >>> plan = Linear().plan(
            ...     Axis(jnp.arange(3.0)), Points(jnp.array([[0.5], [9.0]]))
            ... )
            >>> plan.operator().mv(jnp.array([0.0, 2.0, 4.0])).tolist()
            [1.0, 0.0]
            >>> plan.operator().T.mv(jnp.ones(2)).tolist()
            [0.5, 0.5, 0.0]
        """
        read_operator = self.read.operator()
        coefficients = read_operator.in_structure()
        n_data = self.fit.data_size(coefficients.shape[0])
        structure = jax.ShapeDtypeStruct((n_data,), coefficients.dtype)

        def apply(data: Float[Array, " source"]) -> Float[Array, " target"]:
            # c = 𝒮(y)
            fitted = self.fit.apply(data)
            # H c
            return self.read.apply(fitted)

        return lx.FunctionLinearOperator(apply, structure)

    def linearize(
        self, data: Float[Array, " source"] | None = None
    ) -> lx.FunctionLinearOperator:
        """The linear map of the plan at ``data``: `operator` for a linear plan.

        Under ``missing="renormalise"`` the weights depend on which samples are
        finite, so ``data`` is needed and the result is the stencil of that
        mask, renormalised row by row.

        Args:
            data: y, the samples the weights depend on; needed only under
                ``missing="renormalise"``.

        Returns:
            A lineax operator from ℝᴺ to ℝᴹ.

        Raises:
            PolicyError: Under ``missing="renormalise"`` without ``data``.

        Examples:
            Under ``missing="renormalise"`` a missing sample drops out and its
            row is reweighted:

            >>> import jax.numpy as jnp
            >>> from functax.geometry import Axis, Points
            >>> from functax.interp import Linear, Policies
            >>> plan = Linear().plan(
            ...     Axis(jnp.arange(3.0)),
            ...     Points(jnp.array([[0.5], [1.5]])),
            ...     policies=Policies(missing="renormalise"),
            ... )
            >>> data = jnp.array([1.0, jnp.nan, 3.0])
            >>> plan.linearize(data).mv(jnp.array([1.0, 0.0, 3.0])).tolist()
            [1.0, 3.0]

            Without ``data`` the weights are unknown:

            >>> plan.linearize()  # doctest: +IGNORE_EXCEPTION_DETAIL
            Traceback (most recent call last):
            functax.exceptions.PolicyError: linearize() ... needs the data
        """
        if self.policies.missing != "renormalise":
            return self.operator()
        if data is None:
            msg = "linearize() under missing='renormalise' needs the data"
            raise PolicyError(msg)
        stencil = self._local_stencil("missing='renormalise'")
        samples = jnp.asarray(data)
        finite_samples = jnp.isfinite(samples)
        finite = finite_samples[stencil.indices]
        zero = jnp.zeros((), stencil.weights.dtype)
        # wₖₛ ← 0 at missing samples
        weights = jnp.where(finite, stencil.weights, zero)
        # ∑ₛ wₖₛ
        total = einx.sum("target [tap]", weights)
        supported = total != 0
        one = jnp.ones((), total.dtype)
        safe_total = jnp.where(supported, total, one)
        # wₖₛ / ∑ₛ wₖₛ
        normalised = einx.divide(
            "target tap, target -> target tap", weights, safe_total
        )
        valid = stencil.valid & supported
        rows = Stencil(
            stencil.indices, normalised, n_source=stencil.n_source, valid=valid
        )
        return rows.operator()

    def serialize(self) -> bytes:
        """The plan's array leaves as bytes, by ``eqx.tree_serialise_leaves``.

        Only the arrays (the stencil's indices, weights and valid rows) are
        written; the static fields (N, the policies) and any other leaf (a
        kernel's Python parameters, a callable kernel) come back from the
        template that `deserialize` is given. Runs on the host.

        Returns:
            The bytes.

        Raises:
            ValidationError: If a leaf is traced or abstract, as inside ``jit``
                or for a template from ``eqx.filter_eval_shape``.

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.geometry import Axis, Points
            >>> from functax.interp import Linear
            >>> plan = Linear().plan(Axis(jnp.arange(4.0)), Points(jnp.array([[0.5]])))
            >>> isinstance(plan.serialize(), bytes)
            True
        """
        for leaf in jax.tree_util.tree_leaves(self):
            # arrays must be concrete; other leaves (a kernel's Python
            # parameters or a callable) come back from the template
            if is_tracer(leaf) or isinstance(leaf, jax.ShapeDtypeStruct):
                msg = (
                    "'self' must hold concrete arrays to serialize, got a "
                    f"{type(leaf).__name__} leaf; call serialize outside jit"
                )
                raise ValidationError(msg)
        buffer = io.BytesIO()
        eqx.tree_serialise_leaves(buffer, self)
        return buffer.getvalue()

    @classmethod
    def deserialize(cls, data: bytes, *, like: Plan) -> Plan:
        """The plan whose array leaves `serialize` wrote, in the structure of ``like``.

        ``like`` fixes everything the bytes do not hold: the scheme's static
        fields, N and the policies, and the shape and dtype of every leaf. It
        need not be computed: ``eqx.filter_eval_shape(lambda:
        scheme.plan(source, target))`` traces the build without running it
        and gives a template with abstract leaves. Key the bytes by
        `plan_key` so they are only read into the template of the same plan.

        Args:
            data: Bytes from `serialize`.
            like: A plan, or an abstract template, of the same structure.

        Returns:
            The plan, applying bit-identically to the one serialized.

        Raises:
            ValidationError: If ``data`` is not bytes, ``like`` is not a
                `Plan`, or ``data`` does not match ``like`` (another shape or
                dtype, too few or too many leaves).

        Examples:
            >>> import equinox as eqx
            >>> import jax.numpy as jnp
            >>> from functax.geometry import Axis, Points
            >>> from functax.interp import Linear, Plan
            >>> axis, points = Axis(jnp.arange(4.0)), Points(jnp.array([[0.5]]))
            >>> data = Linear().plan(axis, points).serialize()
            >>> like = eqx.filter_eval_shape(lambda: Linear().plan(axis, points))
            >>> Plan.deserialize(data, like=like)(jnp.arange(4.0)).tolist()
            [0.5]
        """
        if not isinstance(data, bytes):
            msg = f"'data' must be bytes from Plan.serialize, got {type(data).__name__}"
            raise ValidationError(msg)
        if not isinstance(like, Plan):
            msg = f"'like' must be a Plan, got {type(like).__name__}"
            raise ValidationError(msg)
        buffer = io.BytesIO(data)
        try:
            plan: Any = eqx.tree_deserialise_leaves(buffer, like)
        except (RuntimeError, ValueError, EOFError) as err:
            msg = f"'data' does not match 'like': {err}"
            raise ValidationError(msg) from err
        if buffer.read(1):
            msg = "'data' holds more leaves than 'like'"
            raise ValidationError(msg)
        return plan

    def derivative(self, axis: int, order: int = 1) -> DerivativePlan:
        """The plan of ∂ᵐf̂/∂x_dᵐ, with read-out entries ∂ᵐφⱼ/∂x_dᵐ at target k.

        x_d is the d-th target coordinate (a column of ``Points.xy``: one per
        source axis on an `Axis` or a `RectilinearGrid`, the two map
        coordinates on an `AffineGrid`), and φⱼ is the basis function that
        coefficient j carries. The result has the plan's fit, taps and
        validity, and its own adjoint.

        Args:
            axis: d; negative counts from the end.
            order: m ≥ 1.

        Returns:
            The `DerivativePlan`.

        Raises:
            ValidationError: If the plan has no local geometry (built by hand),
                ``axis`` is out of range, or ``order`` is not positive.
            PolicyError: Under ``missing="renormalise"``, whose division by the
                row's weight has no derivative counterpart.

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.geometry import Axis, Points
            >>> from functax.interp import Cubic
            >>> axis = Axis(jnp.linspace(0.0, 2.5, 6))
            >>> plan = Cubic().plan(axis, Points(jnp.array([[1.25]])))
            >>> # d/dx of x² is 2x
            >>> slope = plan.derivative(axis=0)(axis.values**2)
            >>> bool(jnp.allclose(slope, jnp.array([2.5])))
            True
        """
        if self.local is None or not isinstance(self.read, Stencil):
            msg = "derivative() needs a plan built by a local scheme"
            raise ValidationError(msg)
        if self.policies.missing == "renormalise":
            msg = "derivative() is not defined under missing='renormalise'"
            raise PolicyError(msg)
        read = derivative_stencil(
            self.local, self.read, self.policies, axis=axis, order=order
        )
        return DerivativePlan(
            self.fit,
            read,
            self.policies,
            None,
            self.target_shape,
            axis=axis,
            order=order,
        )

    def __add__(self, other: Plan) -> Plan:
        """H₁ + H₂, as one stencil holding both plans' taps.

        Both plans must share the fit and the policies (as two derivatives of
        one plan do); a row is valid when it is valid in both.

        Args:
            other: The plan to add, H₂.

        Returns:
            The `Plan` of H₁ + H₂, with S₁ + S₂ taps per row.

        Raises:
            ValidationError: If either read-out is not a stencil, or the fits,
                policies or source sizes differ.

        Examples:
            f̂ + ∂f̂/∂x, as one plan holding the taps of both:

            >>> import jax.numpy as jnp
            >>> from functax.geometry import Axis, Points
            >>> from functax.interp import Linear
            >>> plan = Linear().plan(Axis(jnp.arange(4.0)), Points(jnp.array([[0.5]])))
            >>> both = plan + plan.derivative(axis=0)
            >>> both.read.n_taps, both(jnp.array([0.0, 1.0, 4.0, 9.0])).tolist()
            (4, [1.5])
        """
        if not isinstance(other, Plan):
            return NotImplemented
        if not isinstance(self.read, Stencil) or not isinstance(other.read, Stencil):
            msg = "plans add when both read-outs are stencils"
            raise ValidationError(msg)
        if self.read.n_source != other.read.n_source:
            msg = (
                f"plans add on one source, got {self.read.n_source} and "
                f"{other.read.n_source} source values"
            )
            raise ValidationError(msg)
        same_structure = jax.tree.structure(self.fit) == jax.tree.structure(other.fit)
        if not same_structure or self.policies != other.policies:
            msg = "plans add when they share the fit and the policies"
            raise ValidationError(msg)
        # the taps of H₁, then those of H₂, on each row
        indices = einx.id(
            "target first, target second -> target (first + second)",
            self.read.indices,
            other.read.indices,
        )
        weights = einx.id(
            "target first, target second -> target (first + second)",
            self.read.weights,
            other.read.weights,
        )
        valid = self.read.valid & other.read.valid
        zero = jnp.zeros((), weights.dtype)
        # wₖₛ ← 0 on rows invalid in either plan
        weights = einx.where("target, target tap, -> target tap", valid, weights, zero)
        read = Stencil(indices, weights, n_source=self.read.n_source, valid=valid)
        same_shape = self.target_shape == other.target_shape
        target_shape = self.target_shape if same_shape else None
        return Plan(self.fit, read, self.policies, None, target_shape)


class DerivativePlan(Plan):
    """A plan whose read-out holds basis derivatives: ∂ᵐf̂/∂x_dᵐ at the targets.

    It is linear in the data, with its own `adjoint` and `operator`, and
    passes the dot-product test like any plan. Made by `Plan.derivative`.

    Args:
        axis: d, the target coordinate x_d it differentiates along.
        order: m ≥ 1, the derivative order.

    Examples:
        The slope of a linear read-out is the slope of its cell:

        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, Points
        >>> from functax.interp import DerivativePlan, Linear
        >>> plan = Linear().plan(
        ...     Axis(jnp.arange(4.0)), Points(jnp.array([[0.5], [2.5]]))
        ... )
        >>> slope = plan.derivative(axis=0)
        >>> isinstance(slope, DerivativePlan), slope.axis, slope.order
        (True, 0, 1)
        >>> slope(jnp.array([0.0, 1.0, 4.0, 9.0])).tolist()
        [1.0, 5.0]

        Its adjoint sends a residual back through the derivative weights:

        >>> slope.adjoint(jnp.array([1.0, 0.0])).tolist()
        [-1.0, 1.0, 0.0, 0.0]
    """

    axis: int = eqx.field(static=True, kw_only=True)
    order: int = eqx.field(static=True, kw_only=True)


class ComposedPlan(Plan):
    """``outer @ inner``: H_outer H_inner 𝒮_inner, one plan with the product stencil.

    The product stencil is computed when the plan is built (`compose`), so
    applying it costs one gather of S_outer · S_inner taps per row. A row of
    ``outer`` that reads an invalid row of ``inner`` is invalid; on every row
    it marks valid, the composed plan equals ``outer(inner(y))``. It applies
    ``inner``'s missing policy to the samples and writes ``outer``'s fill value
    at invalid rows, and its adjoint is 𝒮ᵀ_inner Hᵀ_inner Hᵀ_outer.

    Args:
        outer: The plan applied second: a local plan (identity fit, stencil
            read-out) with ``missing="propagate"``.
        inner: The plan applied first: a stencil read-out after any fit, with
            ``missing="propagate"``, or ``"fill"`` with ``outer``'s fill value.
        merge: Whether to merge repeated indices of the product on the host
            (see `compose`).

    Raises:
        PolicyError: If the two plans cannot fold into one stencil: ``outer``
            is not local or has another missing policy, or ``inner`` has no
            stencil read-out, uses ``missing="renormalise"``, or fills missing
            samples with a value ``outer`` does not share. Their linear
            maps still compose in lineax, as
            ``outer.operator() @ inner.operator()``.
        ValidationError: If ``outer`` does not read ``inner``'s targets.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, Points
        >>> from functax.interp import Linear
        >>> # 5 fine samples read at 3 points, then those 3 read at 2 points
        >>> spectral = Linear().plan(
        ...     Axis(jnp.arange(5.0)), Points(jnp.array([[0.5], [2.0], [3.5]]))
        ... )
        >>> srf = Linear().plan(
        ...     Axis(jnp.arange(3.0)), Points(jnp.array([[0.5], [1.5]]))
        ... )
        >>> instrument = srf @ spectral
        >>> data = jnp.array([0.0, 2.0, 4.0, 6.0, 8.0])
        >>> instrument(data).tolist(), srf(spectral(data)).tolist()
        ([2.5, 5.5], [2.5, 5.5])
        >>> instrument.read.n_taps
        4
    """

    def __init__(self, outer: Plan, inner: Plan, *, merge: bool = False) -> None:
        outer_stencil = outer._local_stencil("the outer plan of a composition")
        if not isinstance(inner.read, Stencil):
            msg = (
                "the inner plan of a composition needs a stencil read-out; compose "
                "the operators in lineax instead (outer.operator() @ inner.operator())"
            )
            raise PolicyError(msg)
        if outer.policies.missing != "propagate":
            msg = (
                "the outer plan of a composition needs missing='propagate', got "
                f"{outer.policies.missing!r}, which would act on intermediate values"
            )
            raise PolicyError(msg)
        if inner.policies.missing == "renormalise":
            msg = (
                "the inner plan of a composition cannot use missing='renormalise', "
                "whose weights depend on the data"
            )
            raise PolicyError(msg)
        inner_fill = inner.policies.fill_value
        outer_fill = outer.policies.fill_value
        same_fill = inner_fill == outer_fill or (
            math.isnan(inner_fill) and math.isnan(outer_fill)
        )
        if inner.policies.missing == "fill" and not same_fill:
            # one fill value serves both the missing samples and invalid rows
            msg = (
                "under missing='fill' the inner plan of a composition must share "
                f"the outer plan's fill_value, got {inner_fill!r} and {outer_fill!r}"
            )
            raise PolicyError(msg)
        self.fit = inner.fit
        self.read = compose(outer_stencil, inner.read, merge=merge)
        self.policies = dataclasses.replace(
            inner.policies, fill_value=outer.policies.fill_value
        )
        self.local = None
        self.target_shape = outer.target_shape


class WindowedPlan(Plan):
    """``plan[window]``: the rows of a grid target inside a window, sources unchanged.

    The window holds one slice per target axis (a bare slice for a flat list
    of targets) and keeps the rows of the nodes inside it, in row-major
    order, with ``valid`` sliced alongside. Each row is the parent's row, so
    ``plan[window](y)`` equals the matching slice of ``plan(y)`` bit for bit:
    one plan on the destination grid, cut per chip, gives chips that agree
    with the full read-out.

    Args:
        plan: The plan to cut; its read-out must be a `Stencil`.
        window: One slice per axis of ``plan.grid_shape``.

    Raises:
        ValidationError: If ``window`` does not hold one slice per target axis,
            or selects no targets.
        PolicyError: If ``plan`` has no stencil read-out.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, RectilinearGrid
        >>> from functax.interp import Linear
        >>> source = RectilinearGrid((Axis(jnp.arange(3.0)), Axis(jnp.arange(4.0))))
        >>> target = RectilinearGrid(
        ...     (Axis(jnp.array([0.5, 1.5])), Axis(jnp.array([0.5, 1.5, 2.5])))
        ... )
        >>> plan = Linear().plan(source, target)
        >>> plan(jnp.arange(12.0)).tolist()
        [2.5, 3.5, 4.5, 6.5, 7.5, 8.5]
        >>> chip = plan[0:2, 1:3]
        >>> chip.grid_shape, chip(jnp.arange(12.0)).tolist()
        ((2, 2), [3.5, 4.5, 7.5, 8.5])
    """

    window: tuple[slice, ...] = eqx.field(static=True, default=())

    def __init__(self, plan: Plan, window: slice | tuple[slice, ...]) -> None:
        window = (window,) if isinstance(window, slice) else tuple(window)
        shape = plan.grid_shape
        all_slices = all(isinstance(axis_window, slice) for axis_window in window)
        if len(window) != len(shape) or not all_slices:
            msg = (
                f"'window' must hold one slice per target axis ({len(shape)}), "
                f"got {window!r}"
            )
            raise ValidationError(msg)
        if not isinstance(plan.read, Stencil):
            msg = "a window needs a plan with a stencil read-out"
            raise PolicyError(msg)
        # the nodes kept on each axis, then their flat row-major row numbers
        kept = [
            np.arange(n_nodes)[axis_window]
            for n_nodes, axis_window in zip(shape, window, strict=True)
        ]
        window_shape = tuple(axis_nodes.size for axis_nodes in kept)
        if math.prod(window_shape) == 0:
            msg = f"'window' {window!r} selects no targets of a grid of {shape}"
            raise ValidationError(msg)
        # host-side grid of kept nodes; einx has no meshgrid form
        mesh = np.meshgrid(*kept, indexing="ij")
        grid_rows = np.ravel_multi_index(mesh, shape)
        rows = einx.id("... -> (...)", grid_rows)
        stencil = plan.read
        self.fit = plan.fit
        self.read = Stencil(
            stencil.indices[rows],
            stencil.weights[rows],
            n_source=stencil.n_source,
            valid=stencil.valid[rows],
        )
        self.policies = plan.policies
        self.local = None
        self.target_shape = window_shape
        self.window = window
