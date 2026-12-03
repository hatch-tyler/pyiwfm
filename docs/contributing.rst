Contributing
============

We welcome contributions to pyiwfm! This guide explains how to contribute.

Getting Started
---------------

1. Fork the repository on GitHub
2. Clone your fork locally:

   .. code-block:: bash

       git clone https://github.com/YOUR_USERNAME/pyiwfm.git
       cd pyiwfm

3. Create a virtual environment and install development dependencies:

   .. code-block:: bash

       python -m venv venv
       source venv/bin/activate  # On Windows: venv\Scripts\activate
       pip install -e ".[dev]"

4. Create a branch for your changes:

   .. code-block:: bash

       git checkout -b feature/your-feature-name

Development Workflow
--------------------

Running Tests
~~~~~~~~~~~~~

.. code-block:: bash

    # Run all tests
    pytest tests/

    # Run with coverage
    pytest tests/ --cov=pyiwfm --cov-report=html

    # Run specific test file
    pytest tests/unit/test_mesh.py -v

``tests/unit`` is what CI runs on every push; it needs no model data or
IWFM executables.

Integration Tests
~~~~~~~~~~~~~~~~~

``tests/integration`` reads, writes and runs real models:

.. code-block:: bash

    pytest tests/ -m integration       # all integration tests
    pytest tests/ -m verification      # benchmarks against analytical solutions
    pytest tests/ -m roundtrip         # read -> write -> read

The IWFM 2026.0.1848 sample model is downloaded on first use from the
``hatch-tyler/iwfm-test-models`` GitHub release (DWR's zip, unmodified,
checked against a pinned SHA-256), with the CNRA portal as fallback. Set
``IWFM_SAMPLE_MODEL_DIR`` to use a local copy instead. Tests that run IWFM
use the official executables in the sample's ``Bin/`` folder (Windows; there
is no official Linux 2026 build, so they skip on Linux). Other environment
variables enable optional tests:

- ``C2VSIMCG_DIR``, ``C2VSIMFG_DIR``: tests on the C2VSim coarse and fine
  grid models; ``C2VSIMFG_SUBS_HDF`` points at the fine grid's subsidence
  output.
- ``IWFM_FORK_BIN`` and ``IWFM_FORK_SAMPLE_DIR``: tests of the
  integrated-water-flow-model fork's own options.
- ``IWFM_BENCHMARK_BIN``: a folder with another IWFM build to run the
  verification benchmarks with (see below).

Verification Benchmarks
~~~~~~~~~~~~~~~~~~~~~~~

``tests/integration/test_benchmarks.py`` builds models with pyiwfm's API,
writes them, runs IWFM and compares the results with analytical solutions:
Theis, Hantush–Jacob (leaky aquifer), Hunt (1999) stream depletion, 1-D
advection-dispersion (Lagrangian transport) and Terzaghi consolidation
(subsidence v5.0 delay interbeds). They take about 90 s in total.

Bugs the benchmarks found in IWFM itself are listed in ``KNOWN_IWFM_BUGS``
in that file and marked as expected failures. With the official
executables these are strict: when a new official IWFM build fixes a bug,
its test fails with ``XPASS(strict)``, which means the marker can be
removed. To check whether another build (for example the fork) fixes them,
point ``IWFM_BENCHMARK_BIN`` at its folder; the markers are then not strict
and a fixed bug is reported as ``XPASS``:

.. code-block:: bash

    IWFM_BENCHMARK_BIN=/path/to/iwfm/Bin pytest tests/integration/test_benchmarks.py -rxX

Code Style
~~~~~~~~~~

We use the following tools for code quality:

- **Ruff** for linting and formatting
- **mypy** for type checking

.. code-block:: bash

    # Format code
    ruff format src/ tests/

    # Lint code
    ruff check src/ tests/

    # Type check
    mypy src/pyiwfm/

Pre-commit Hooks
~~~~~~~~~~~~~~~~

Install pre-commit hooks to automatically check code:

.. code-block:: bash

    pip install pre-commit
    pre-commit install

Writing Tests
-------------

All new features should include tests. Follow these guidelines:

1. Place unit tests in ``tests/unit/``
2. Use pytest fixtures for common setup
3. Name test files ``test_*.py``
4. Name test functions ``test_*``

Example test:

.. code-block:: python

    import pytest
    from pyiwfm.core.mesh import Node

    def test_node_creation():
        node = Node(id=1, x=100.0, y=200.0)
        assert node.id == 1
        assert node.x == 100.0
        assert node.y == 200.0

Documentation
-------------

Building Documentation
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

    cd docs
    pip install -r requirements.txt
    make html

The built documentation will be in ``docs/_build/html/``.

Writing Documentation
~~~~~~~~~~~~~~~~~~~~~

- Use NumPy-style docstrings
- Include examples in docstrings
- Add new modules to the appropriate RST files

Docstring Example
~~~~~~~~~~~~~~~~~

.. code-block:: python

    def example_function(param1: int, param2: str = "default") -> bool:
        """
        Short description of the function.

        Longer description if needed, explaining the function's purpose
        and behavior in more detail.

        Parameters
        ----------
        param1 : int
            Description of param1.
        param2 : str, optional
            Description of param2. Default is "default".

        Returns
        -------
        bool
            Description of return value.

        Raises
        ------
        ValueError
            If param1 is negative.

        Examples
        --------
        >>> example_function(1)
        True
        >>> example_function(1, param2="test")
        True
        """
        pass

Submitting Changes
------------------

1. Ensure all tests pass
2. Update documentation if needed
3. Commit your changes with a descriptive message:

   .. code-block:: bash

       git commit -m "Add feature X that does Y"

4. Push to your fork:

   .. code-block:: bash

       git push origin feature/your-feature-name

5. Open a Pull Request on GitHub

Pull Request Guidelines
~~~~~~~~~~~~~~~~~~~~~~~

- Provide a clear description of the changes
- Reference any related issues
- Include tests for new features
- Update documentation as needed
- Ensure CI passes

Code of Conduct
---------------

Please be respectful and constructive in all interactions. We follow the
`Contributor Covenant <https://www.contributor-covenant.org/>`_ code of conduct.

Questions?
----------

If you have questions, please:

1. Check existing issues and documentation
2. Open a new issue with a clear description
3. Contact the maintainers
