#!/usr/bin/env python3
"""
Setup script for the Synthetic Evaluation Framework
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="eval-synth-eval",
    version="1.0.0",
    author="Research Team",
    description="A comprehensive framework for synthetic evaluation and experimental research",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    include_package_data=True,
    package_data={
        "": ["data/human_eval_templates/*.html"],
    },
    entry_points={
        "console_scripts": [
            "eval-synth-run=edit.run:main",
        ],
    },
    extras_require={
        "gpu": ["torch[gpu]", "accelerate", "bitsandbytes"],
        "dev": ["pytest", "black", "flake8", "mypy"],
        "all": ["torch[gpu]", "accelerate", "bitsandbytes", "pytest", "black", "flake8", "mypy"],
    },
)