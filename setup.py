from setuptools import setup, find_packages

setup(
   name='jlab_opt_control',
   version='0.1',
   description='JLab optimization and controls package',
   author='Malachi Schram',
   author_email='schram@jlab.org',
   packages=find_packages(include=["jlab_opt_control", "jlab_opt_control.*"]),
)