from setuptools import find_packages, setup
from glob import glob

package_name = "magnav_viz"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.yaml")),
        ("share/" + package_name + "/data", glob("data/*.csv")),
        ("share/" + package_name + "/data", glob("data/*.png")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="aditya",
    maintainer_email="apenumarti@ufl.edu",
    description="This package visualizes the magnav particle filter for localization as well as the information driven method that is used for navigation.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "viz = magnav_viz.viz:main",
        ],
    },
)
