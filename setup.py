import sys
from setuptools import setup, find_packages
from pybind11.setup_helpers import Pybind11Extension, build_ext

extra_compile_args = ["/O2"] if sys.platform == "win32" else ["-O3", "-std=c++17"]

ext_modules = [
    Pybind11Extension(
        "quant_math",
        ["src_cpp/pricing_engine.cpp"],
        define_macros=[("VERSION_INFO", "2.0.0")],
        extra_compile_args=extra_compile_args,
    ),
]

setup(
    name="ArbitrageFreePINN",
    version="2.0.0",
    author="Parthiv S. Patel",
    description="Institutional-grade options pricing, Arbitrage-Free PINN, C++ backend, and Alpha Generation platform",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.20.0",
        "scipy>=1.10.0",
        "pandas>=1.3.0",
        "fastapi>=0.100.0",
        "uvicorn>=0.23.0",
        "pytest>=7.0.0",
    ],
)
