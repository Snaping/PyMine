from setuptools import setup, find_packages

setup(
    name='pymine-edu',
    version='0.1.0',
    author='Fash & Chubike',
    author_email='fashjr@icloud.com',  
    description='An interpretable, transparent, and educational data mining library built from scratch in pure Python.',
    long_description=open('README.md', encoding='utf-8').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/fashjr/pymine',
    license='MIT',
    packages=find_packages(),
    classifiers=[
        'Programming Language :: Python :: 3',
        'Intended Audience :: Education',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Education',
        'License :: OSI Approved :: MIT License',
    ],
    python_requires='>=3.7',
    install_requires=[],
    extras_require={
        'numpy': ['numpy>=1.21'],
        'dev': [
            'pytest>=7.0',
            'black>=23.0',
            'flake8>=5.0',
            'mypy>=1.0',
            'build>=1.3',
            'twine>=6.0',
            'readme-renderer>=35.0',
        ],
    },
    include_package_data=True,
    project_urls={
        'Documentation': 'https://github.com/fashjr/pymine/wiki',
        'Source': 'https://github.com/fashjr/pymine',
        'Bug Tracker': 'https://github.com/fashjr/pymine/issues',
    },
    keywords=[
        'data mining', 'machine learning', 'education', 'explainable ai',
        'classification', 'clustering', 'association rules', 'preprocessing',
        'python from scratch', 'interpretable ml', 'pure python'
    ]
)
