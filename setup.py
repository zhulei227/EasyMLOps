from setuptools import find_packages, setup
import re

# 构建隔离环境中 easymlops 不可见, 正则读版本号(勿 import 自身包)
with open('easymlops/__init__.py', encoding='utf8') as f:
    __version__ = re.search(r'__version__\s*=\s*["\']([^"\']+)', f.read()).group(1)

with open('requirements.txt',encoding="utf8") as f:
    requirements = f.read()

setup(
    name='easymlops',
    version=__version__,
    python_requires='>=3.6',
    author='zhulei227',
    description='MLOps Toolkit In Pipeline',
    packages=find_packages(),
    include_package_data=True,
    license='Apache-2.0',
    install_requires=requirements)
