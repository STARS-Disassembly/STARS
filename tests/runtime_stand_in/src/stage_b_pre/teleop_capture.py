import threading


class TeleopCaptureController:
    def __init__(self, agent, robot):
        self.agent, self.robot, self.active = agent, robot, False

    def set_active(self, on):
        self.active = on
        if not on:
            self.robot.speed_stop()

    def tick(self):
        if self.active:
            a = self.agent.act({})
            self.robot.command_cartesian_velocity(velocity=a["velocity"], acceleration=a["acceleration"], time_running=a["time"], gripper_vel=a["gripper_vel"])


class TeleopThread(threading.Thread):
    def __init__(self, controller):
        super().__init__(daemon=True)
        self.controller, self.last_error, self._halt = controller, None, threading.Event()

    def run(self):
        try:
            while not self._halt.wait(0.01):
                self.controller.tick()
        except Exception as fault:
            self.last_error = fault

    def stop(self):
        self._halt.set()
