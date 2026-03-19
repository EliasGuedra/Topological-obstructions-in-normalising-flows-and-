from setuptools import find_packages
from setuptools import setup

setup(
    name="TONF",
    version="0.1",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "lightning==2.6.1",
        "torchvision==0.25.0",
        "matplotlib==3.10.8",
        "pandas==2.3.3",
        "jsonargparse[signatures]==4.47.0",
        "rich==13.7.0",
        "scikit-learn==1.7.2"
    ],
    description="Topology-Optimized Normalizing Flows",
)
