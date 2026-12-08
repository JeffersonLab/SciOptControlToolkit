from setuptools import setup, find_namespace_packages

setup(
   name='jlab_opt_control',
   version='0.1',
   description='JLab optimization and controls package',
   author='',
   author_email='',
   packages=find_namespace_packages(include=["jlab_opt_control", "jlab_opt_control.*"]),
   include_package_data=True,
   package_data={"jlab_opt_control": ["cfgs/**/*", "**/*.yaml", "**/*.json"]},
)