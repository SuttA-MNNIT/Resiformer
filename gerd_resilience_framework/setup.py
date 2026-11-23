from setuptools import find_packages, setup

setup(
    name='gerd_resilience_framework',
    version='0.0.1',
    author='Your Name',
    packages=find_packages(),
    install_requires=['pandas', 'numpy', 'scikit-learn', 'flask', 'tensorflow', 'gunicorn']
)
