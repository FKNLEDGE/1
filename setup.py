"""
Setup script for CD-SED Framework
"""

from setuptools import setup, find_packages
import os

# Read README
with open('README.md', 'r', encoding='utf-8') as f:
    long_description = f.read()

# Read requirements
with open('requirements.txt', 'r', encoding='utf-8') as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name='cd-sed-framework',
    version='1.0.0',
    description='A Holistic Fusion Framework for Cross-Domain Sparse Event Detection',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/cd-sed-framework',
    packages=find_packages(exclude=['tests', 'docs', 'scripts']),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
    python_requires='>=3.8',
    install_requires=requirements,
    extras_require={
        'dev': [
            'pytest>=7.4.0',
            'black>=23.0.0',
            'flake8>=6.0.0',
            'ipython>=8.0.0',
            'jupyter>=1.0.0',
        ],
        'viz': [
            'tensorboard>=2.13.0',
            'plotly>=5.14.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'cd-sed-train=train:main',
            'cd-sed-evaluate=evaluate:main',
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
