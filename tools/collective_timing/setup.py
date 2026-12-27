# Copyright 2026 OptAI UG (haftungsbeschraenkt)
# SPDX-License-Identifier: Apache-2.0

"""Optional accelerator. Build explicitly against the training environment."""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="traceml-collectives",
    version="0.1",
    ext_modules=[
        CUDAExtension(
            "_traceml_collectives",
            ["collectives.cpp"],
            extra_compile_args=["-O2", "-g0"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
