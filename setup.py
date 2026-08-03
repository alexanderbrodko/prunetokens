from setuptools import setup
from pathlib import Path

# Читаем README
long_description = Path("README.md").read_text(encoding="utf-8")

setup(
    name="prunetokens",
    version="0.1.3",
    description="Prune unused tokens from LLM models",
    long_description=long_description,
    long_description_content_type="text/markdown",  # <-- важно!
    py_modules=["prunetokens"],
    install_requires=[
        "safetensors>=0.4.0",
        "torch>=2.0.0",
    ],
    entry_points={
        "console_scripts": [
            "prunetokens=prunetokens:main",
        ],
    },
)
