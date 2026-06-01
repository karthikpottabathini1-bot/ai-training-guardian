from setuptools import setup, find_packages

setup(
    name="guardian-sdk",
    version="0.1.0",
    description="AI Training Guardian SDK — safety monitoring for AI model training",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[],
    extras_require={
        "torch": ["torch", "transformers"],
    },
)
