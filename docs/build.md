# Install Streamreach

Use the Python interpreter that will import streamreach for all build and
test commands. The examples below use a Unix shell in the source
directory containing `pyproject.toml` and `CMakeLists.txt`.

## CPU installation

You need Python 3.9 or newer, its development headers and a C++17
compiler with OpenMP support. Streamreach requires OpenMP even in a CUDA build.
NumPy is the only required Python runtime dependency.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -c 'import streamreach as sr; print(sr.__version__)'
~~~

The Python build uses scikit-build-core, pybind11 2.12 or newer and
CMake 3.24 or newer. The SIMD build also needs xsimd 13 or newer.
CMake can fetch missing C++ dependencies as described below.

To include pytest and check your installation, run these commands.

~~~sh
python -m pip install '.[test]'
python -m pytest -q
~~~

The CPU tests need no simulation files. Include the same build
options on each install to keep your chosen features, especially CUDA.

## Choose where CMake finds pybind11 and xsimd

Each dependency is resolved separately, in this order.

1. **Local source.** Place the unpacked upstream source or a Git
   checkout under this project's `thirdparty` directory with the
   `CMakeLists.txt` files shown below. Local files take precedence over
   installed packages. For a headers-only copy of xsimd, place its
   include tree at `thirdparty/xsimd/include/xsimd/`.
2. **Installed package.** CMake calls `find_package`. Use
   `CMAKE_PREFIX_PATH` for an installation outside standard prefixes,
   or set `pybind11_DIR` or `xsimd_DIR` to the directory containing
   the corresponding CMake package configuration. The search includes
   the pybind11 configuration visible to the selected Python interpreter.
3. **GitHub.** If no compatible package is found, CMake uses Git to
   fetch pybind11 v3.0.1 or xsimd 14.0.0 into the build tree. This step
   needs network access.

~~~text
CMakeLists.txt
pyproject.toml
thirdparty/
    pybind11/CMakeLists.txt
    xsimd/CMakeLists.txt
~~~

Provide either or both source trees. Git and Python source distributions
exclude these local checkouts. For an offline build, place them in the
unpacked project before configuring. These commands use the fallback
tags. Run them only for missing directories.

~~~sh
git clone --depth 1 --branch v3.0.1 https://github.com/pybind/pybind11.git thirdparty/pybind11
git clone --depth 1 --branch 14.0.0 https://github.com/xtensor-stack/xsimd.git thirdparty/xsimd
~~~

Turning `STREAMREACH_SIMD` off skips xsimd entirely. Other
dependencies, including Python and OpenMP, use their usual CMake
discovery. Use `python -m pip install -v .` to see which source CMake
selects. Pip builds in isolation by default, so a pybind11 package in
your active environment may be invisible to the build.

## Build options

Use `-Ccmake.define.NAME=VALUE` with pip or `-DNAME=VALUE` when
configuring CMake directly.

| CMake setting | Default | Use |
| --- | --- | --- |
| `STREAMREACH_NATIVE` | `OFF` | Tune CPU instructions for the build machine on GCC or Clang. Leave off for binaries shared across different CPUs. |
| `STREAMREACH_SIMD` | `ON` | Use xsimd for CPU integration. Turn off to build without xsimd. |
| `STREAMREACH_CUDA` | `OFF` | Add the NVIDIA backend alongside the CPU backend. |
| `CMAKE_CUDA_ARCHITECTURES` | `native` with CUDA | Target the visible GPU or specify the target compute capabilities. |
| `STREAMREACH_REFERENCE` | `OFF` | Build the optional separate `_reference` module for independent checks in a CMake build. |

### Apple silicon

Use an arm64 Python interpreter and the Xcode command line tools.
If you use Homebrew, give CMake the paths to OpenMP and xsimd.

~~~sh
brew install cmake libomp xsimd
python -m pip install . \
    -Ccmake.define.CMAKE_PREFIX_PATH="$(brew --prefix libomp);$(brew --prefix xsimd)"
~~~

If CMake cannot find OpenMP, check that the compiler and libomp target
the same architecture and that the prefix points to the active libomp
installation.

### Offline installation

Install the compiler, CMake, a build tool such as Ninja, the Python
development headers, `scikit-build-core>=0.11` and `numpy>=1.22` ahead
of time. Supply pybind11 and xsimd under `thirdparty` or make installed
copies visible to CMake. Then use the active environment for the build.

~~~sh
python -m pip install --no-index --no-build-isolation --no-deps . \
    -Ccmake.define.FETCHCONTENT_FULLY_DISCONNECTED=ON
~~~

If you only have pybind11, append `-Ccmake.define.STREAMREACH_SIMD=OFF`.
Use a fresh build folder for direct CMake builds when changing
dependency locations.

## NVIDIA CUDA

Install a CUDA toolkit with `nvcc` and a compatible host compiler.
Set `CUDACXX` to the path of `nvcc` before configuring if you have
multiple toolkits. With the target GPU visible, run the following.

~~~sh
python -m pip install '.[test]' -Ccmake.define.STREAMREACH_CUDA=ON
python -c 'import streamreach as sr; print(sr.with_cuda, sr.cuda_devices())'
python -m pytest -q
~~~

`sr.with_cuda` reports whether the extension includes CUDA.
`sr.cuda_devices()` returns the visible device count. If it is zero,
check the installed build, driver and device visibility. To compile
without a visible GPU, add an explicit architecture, for example
`-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=86` for compute capability 8.6.

Streamreach takes NumPy arrays and returns NumPy arrays on both
backends. Use `backend="cuda"` to request a GPU explicitly.

## Direct CMake build

This route builds the extension in a separate directory. Use a fresh
build directory when changing the interpreter, compiler, source path or
hardware target. Add `-DSTREAMREACH_CUDA=ON` during configuration for CUDA.

~~~sh
python -m pip install 'numpy>=1.22' 'pytest>=7'
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v python)"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
PYTHONPATH="$PWD/build" python examples/dipole.py --size 65
~~~

These commands assume a single-configuration generator such as Ninja
or Unix Makefiles. To install under a private prefix, add the install
directory to the Python import path when running your program.

~~~sh
cmake --install build --prefix "$PWD/build/install"
PYTHONPATH="$PWD/build/install" python -c 'import streamreach; print(streamreach.__version__)'
~~~
