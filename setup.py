import re
from pathlib import Path

from setuptools import setup

# Single source of truth is lml_version.py. It is parsed rather than imported so
# that building or installing does not require torch to be present yet.
_version_source = Path(__file__).with_name("lml_version.py").read_text(encoding="utf-8")
VERSION = re.search(r'^VERSION\s*=\s*"([^"]+)"', _version_source, re.MULTILINE).group(1)

setup(
    name="lml",
    version=VERSION,
    description="Let's Make LLM - AI-assisted model training pipeline",
    py_modules=[
        "lml_core",
        "lml_engine",
        "lml_config",
        "lml_dataset_loader",
        "lml_utils",
        "lml_version",
    ],
    data_files=[("share/lml", ["lml_persona.md"])],
    install_requires=[
        "transformers>=4.40.0",
        "torch",
        "datasets",
        "accelerate",
        "tokenizers",
        "peft",
        "galore-torch",
    ],
    entry_points={
        "console_scripts": ["lml=lml_engine:main"],
    },
    python_requires=">=3.10",
)
