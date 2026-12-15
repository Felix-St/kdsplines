"""Builds the C backend (cpp/kd_fast.c -> kdsplines/_libkdfast.so or .dll, loaded with ctypes).

The library does not use the Python C API, so one wheel per platform serves every Python version (tag py3-none-<platform>).
From the source package, the build is optional: without a C compiler, kdsplines installs without the C backend
(backend="python" then).  KDSPLINES_REQUIRE_C=1 makes a failed build an error (used for the wheels)."""
import os
import sys

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

REQUIRE_C = os.environ.get("KDSPLINES_REQUIRE_C") == "1"


class OptionalBuildExt(build_ext):
    def run(self):
        try:
            super().run()
        except Exception as e:                                            # noqa: BLE001
            if REQUIRE_C:
                raise
            print(f'warning: C backend not built ({e}); use kdsplines with backend="python"')

    def build_extension(self, ext):
        if self.compiler.compiler_type == "msvc":
            ext.extra_compile_args = ["/O2", "/std:c11", "/fp:precise"]
        else:                                     # no fused multiply-adds: the powers of h use exact products
            ext.extra_compile_args = ["-O3", "-std=c99", "-ffp-contract=off"]
            if sys.platform.startswith("linux"):              # clock_gettime; on macOS this macro would hide it
                ext.extra_compile_args.append("-D_POSIX_C_SOURCE=199309L")
            ext.libraries = ["m"]
        try:
            super().build_extension(ext)
        except Exception as e:                                            # noqa: BLE001
            if REQUIRE_C:
                raise
            print(f'warning: C backend not built ({e}); use kdsplines with backend="python"')

    def get_export_symbols(self, ext):                                    # plain C library, no Python module
        return ["kd_fit", "kd_fit_multi", "kd_eval"]

    def get_ext_filename(self, ext_name):                                 # no Python version in the file name
        return os.path.join(*ext_name.split(".")) + (".dll" if sys.platform == "win32" else ".so")


class PlatformWheel(bdist_wheel):
    """Wheel for any Python 3 on this platform: the library is loaded with ctypes, not imported."""

    def get_tag(self):
        return ("py3", "none", super().get_tag()[2])


setup(ext_modules=[Extension("kdsplines._libkdfast", ["cpp/kd_fast.c"])],
      cmdclass={"build_ext": OptionalBuildExt, "bdist_wheel": PlatformWheel})
