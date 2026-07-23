from setuptools import setup

setup(
    name="prunetokens",
    version="0.1.0",
    py_modules=["prunetokens"],  # указываем один файл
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