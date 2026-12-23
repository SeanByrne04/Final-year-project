from glob import glob
from setuptools import find_packages, setup

package_name = 'factory_line'

setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/worlds', glob('worlds/*.sdf')),
        ('share/' + package_name + '/urdf', glob('urdf/*.xacro')),
        ('share/' + package_name + '/models', glob('models/*.sdf')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sean Byrne',
    maintainer_email='todo@todo.todo',
    description='Factory line pick-and-place simulation',
    license='MIT',
    entry_points={
        'console_scripts': [
            'pick_place = factory_line.pick_place:main',
        ],
    },
)
