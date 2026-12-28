# A stand-in for the robot runtime

For the tests of `frontier_approach` only. It was written from `docs/RUNTIME_INTERFACE.md` and the simulated devices in `experiment_a.py`. It moves no robot, opens no camera or joystick, and is not our runtime. Only `configs/home_position.json` is our own file, since the programs check its hash.

It does not cover the skill executor and the VLA: five of its modules are empty, and the tests of the other three entries need a real runtime. From the root of the repository:

    SEA_VLA_ROOT=tests/runtime_stand_in python -m pytest tests/test_frontier_approach.py

It can also serve as the skeleton of your own runtime, since it has the module names of section 3.1 of the document.
