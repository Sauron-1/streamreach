# Contributing to Streamreach

## Report a problem

Include the Streamreach, Python and NumPy versions, the backend and the
smallest example that reproduces the problem. For build issues, include
the compiler, CMake version, build command and the first error.

For a surprising connection, show how to construct the field, coordinate
vectors, terminal labels and seed selection. Include the seed index,
expected endpoints and tracing options. If possible, compare that seed
with `connect_points` as described in `docs/validation.md`. A generated
example lets others investigate without access to simulation files.

## Test a change

From the project root in a virtual environment, run the following.

~~~sh
python -m pip install '.[test]'
python -m pytest -q
~~~

Rebuild after editing native code. See `docs/build.md` for CUDA and
direct CMake builds. The CMake test suite includes the native indexing
check. For changes to tracing, exercise the affected backends and report
which you ran.

Keep a regression test small enough to run without external data. For
exact label assertions, choose seeds whose paths have an unambiguous
destination. For convergence tests, explain the error bound and allow
for rounding differences across compilers and devices. Update the
relevant examples or API guide when behavior changes.
