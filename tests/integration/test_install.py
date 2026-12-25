"""How functax installs and imports: the NumPy-only base never loads JAX, a module that
needs the extra names it, and a plan key is the same in a fresh process. Each test
runs a subprocess.
"""

from __future__ import annotations

import subprocess
import sys

import jax.numpy as jnp
import pytest

from functax.geometry import (
    AffineGrid,
    Points,
)
from functax.interp import (
    Linear,
    Policies,
    plan_key,
)


pytestmark = pytest.mark.integration


AFFINE = AffineGrid([10.0, 0.0, 500.0, 0.0, -10.0, 900.0], (4, 5))


BASE_MODULES = [
    "functax",
    "functax.geometry",
    "functax.geometry.affine",
    "functax._src.geometry._affine",
    "functax._src.geometry._transform",
    "functax.filter",
    "functax._src.filter._band",
    "functax._src.filter._bilateral",
    "functax._src.filter._boundary",
    "functax._src.filter._design",
    "functax._src.filter._fft",
    "functax._src.filter._separable",
    "functax._src.filter._window",
    "functax.transform",
    "functax._src.transform._wavelet",
    "functax._src.transform._wavelet_2d",
    "functax.basis",
    "functax.basis.eigen",
    "functax._src.basis._eof",
    "functax.project",
    "functax._src.project._fill_direct",
    "functax.interp",
    "functax._src.interp._neighbourhood_direct",
]


def _run(code: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter, so no module is imported yet."""
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )


class TestBaseInstall:
    @pytest.mark.parametrize("module", BASE_MODULES)
    def test_base_modules_never_import_jax(self, module: str) -> None:
        result = _run(
            f"import sys, {module}; "
            "loaded = sorted(n for n in ('jax', 'equinox', 'lineax', 'einx', "
            "'jaxtyping') if n in sys.modules); "
            "assert not loaded, loaded"
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize("module", BASE_MODULES)
    def test_base_modules_import_with_jax_blocked(self, module: str) -> None:
        result = _run(f"import sys; sys.modules['jax'] = None; import {module}")
        assert result.returncode == 0, result.stderr

    def test_the_kernels_never_import_jax(self) -> None:
        code = (
            "import sys, functax.geometry as g, numpy as np\n"
            "g.to_pixel(np.zeros(6) + [1, 0, 0, 0, -1, 0], np.zeros((1, 2)))\n"
            "g.from_pixel(np.zeros(6) + [1, 0, 0, 0, -1, 0], np.zeros((1, 2)))\n"
            "import types\n"
            "grid = types.SimpleNamespace(\n"
            "    transform=(1.0, 0, 0, 0, -1.0, 0), shape=(2, 2)\n"
            ")\n"
            "g.pixel_centres(grid)\n"
            "g.window(grid, (0.0, -1.0, 1.0, 0.0))\n"
            "import functax.filter as ff\n"
            "ff.gaussian_filter(np.ones((4, 4)), 1.0, mask=np.ones((4, 4), bool))\n"
            "ff.local_moments(np.ones(5), 3)\n"
            "ff.fft_filter(np.ones((6, 6)), np.ones((3, 3)) / 9)\n"
            "ff.median_filter(np.ones((6, 6)), 3, chunk=2)\n"
            "ff.bilateral_filter(np.ones((6, 6)), sigma_space=1.0, sigma_range=0.5)\n"
            "import functax.project as fp\n"
            "row = np.array([[0.0, 1.0, np.nan, np.nan, 0.0]])\n"
            "for method in ('laplace', 'biharmonic'):\n"
            "    fp.fill_gaps_direct(row, mask=np.isfinite(row), method=method)\n"
            "import functax.interp as fi\n"
            "square = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])\n"
            "fi.inverse_distance_direct(square, np.arange(3.0), square + 0.1)\n"
            "assert 'jax' not in sys.modules, 'jax was imported'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr


class TestMissingExtra:
    def test_geometry_types_name_the_extra_when_jax_is_blocked(self) -> None:
        result = _run(
            "import sys; sys.modules['jax'] = None\n"
            "import functax.geometry\n"
            "try:\n"
            "    functax.geometry.Axis\n"
            "except ImportError as err:\n"
            "    assert 'functax[jax]' in str(err), err\n"
            "else:\n"
            "    raise AssertionError('Axis imported without JAX')\n"
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        ("module", "name"),
        [
            ("functax.transform", "SphericalHarmonicTransform"),
            ("functax.basis.eigen", "graph_laplacian_eigpairs"),
            ("functax.project", "fill_gaps"),
            ("functax.interp", "Linear"),
        ],
    )
    def test_a_lazy_name_names_the_extra_when_jax_is_blocked(
        self, module: str, name: str
    ) -> None:
        # a base module imports without JAX; its JAX names say which extra to install
        result = _run(
            "import sys; sys.modules['jax'] = None\n"
            f"import {module}\n"
            "try:\n"
            f"    {module}.{name}\n"
            "except ImportError as err:\n"
            "    assert 'functax[jax]' in str(err), err\n"
            "else:\n"
            f"    raise AssertionError('{name} imported without JAX')\n"
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "module",
        [
            "functax.basis.features",
            "functax.quad",
            "functax.diffops",
        ],
    )
    def test_a_jax_module_names_the_extra_when_jax_is_blocked(
        self, module: str
    ) -> None:
        # gate G-message of #48: a module that needs JAX says which extra to install
        result = _run(
            "import sys; sys.modules['jax'] = None\n"
            "try:\n"
            f"    import {module}\n"
            "except ImportError as err:\n"
            "    assert 'functax[jax]' in str(err), err\n"
            "else:\n"
            f"    raise AssertionError('{module} imported without JAX')\n"
        )
        assert result.returncode == 0, result.stderr


class TestLazyInterp:
    def test_one_name_loads_every_scheme(self) -> None:
        # `Scheme.from_config` looks a class up among the loaded ones
        result = _run(
            "from functax.interp import Scheme\n"
            "names = {c.__name__ for c in Scheme.__subclasses__()}\n"
            "assert {'Kriging', 'RBF', 'InverseDistance', 'Delaunay'} <= names, names\n"
        )
        assert result.returncode == 0, result.stderr


class TestAcrossProcesses:
    def test_is_identical_across_processes(self) -> None:
        code = (
            "import jax\n"
            "jax.config.update('jax_enable_x64', True)\n"
            "import jax.numpy as jnp\n"
            "from functax.geometry import AffineGrid, Points\n"
            "from functax.interp import Linear, Policies, plan_key\n"
            "grid = AffineGrid([10.0, 0.0, 500.0, 0.0, -10.0, 900.0], (4, 5))\n"
            "points = Points(jnp.array([[515.0, 885.0], [540.0, 870.0]]))\n"
            "policies = Policies(extent='cells', boundary='edge')\n"
            "print(plan_key(Linear(), grid, points, policies=policies))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr
        points = Points(jnp.array([[515.0, 885.0], [540.0, 870.0]]))
        policies = Policies(extent="cells", boundary="edge")
        expected = plan_key(Linear(), AFFINE, points, policies=policies)
        assert result.stdout.strip() == expected


class TestMissingScipy:
    def test_the_direct_fill_names_the_extra_when_scipy_is_blocked(self) -> None:
        result = _run(
            "import sys; sys.modules['scipy'] = None\n"
            "import numpy as np\n"
            "from functax import MissingExtraError\n"
            "from functax.project import fill_gaps_direct\n"
            "row = np.array([[0.0, np.nan, 2.0]])\n"
            "try:\n"
            "    fill_gaps_direct(row, mask=np.isfinite(row))\n"
            "except MissingExtraError as err:\n"
            "    assert 'functax[scipy]' in str(err), err\n"
            "else:\n"
            "    raise AssertionError('filled without SciPy')\n"
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize("scheme", ["InverseDistance()", "Delaunay()"])
    def test_a_scipy_plan_names_the_extra_when_scipy_is_blocked(
        self, scheme: str
    ) -> None:
        # functax imports without SciPy; a scheme that searches or triangulates on
        # the host raises MissingExtraError naming functax[scipy] when it plans
        result = _run(
            "import sys; sys.modules['scipy'] = None\n"
            "import jax\n"
            "jax.config.update('jax_enable_x64', True)\n"
            "import jax.numpy as jnp\n"
            "from functax import MissingExtraError\n"
            "from functax.geometry import Points\n"
            "from functax.interp import Delaunay, InverseDistance\n"
            "points = Points(jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))\n"
            "try:\n"
            f"    {scheme}.plan(points, Points(jnp.array([[0.2, 0.2]])))\n"
            "except MissingExtraError as err:\n"
            "    assert 'functax[scipy]' in str(err), err\n"
            "else:\n"
            "    raise AssertionError('planned without SciPy')\n"
        )
        assert result.returncode == 0, result.stderr
