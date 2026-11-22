import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'auditory_cues'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
        (os.path.join('share', package_name, 'config'),
            glob(os.path.join('config', '*.yaml'))),
    ],
    install_requires=['setuptools', 'numpy>=1.21'],
    zip_safe=True,
    maintainer='PyLoT Robotics',
    maintainer_email='163533636+PyLoT-Robotics@users.noreply.github.com',
    description='VoxCue: speech activity cues with robot self-speech gating',
    license='Apache-2.0',
    extras_require={'test': ['pytest>=7'], 'vad': ['onnxruntime>=1.16', 'huggingface_hub>=0.20']},
    entry_points={
        'console_scripts': [
            'auditory_cue_node = auditory_cues.auditory_cue_node:main',
        ],
    },
)
