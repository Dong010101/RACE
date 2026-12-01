"""PTS/FreeSpeed mock driver pattern, with multiple distinct synthetic candidates."""

import asyncio
import time
from dataclasses import replace
import numpy as np
from forcebench.runner.execution import MockRobotDriver
from .server import server_metadata


class FreshMockRobot(MockRobotDriver):
    def get_state(self):
        return replace(self.state, timestamp=time.monotonic(), wall_timestamp=time.time())

    def command_pose(self, position, quaternion, extras=None):
        super().command_pose(position, quaternion, extras)
        if extras and "gripper" in extras:
            self.state = replace(self.state, extras={**self.state.extras, "gripper_state": extras["gripper"]})


class MockTransport:
    def __init__(self, capabilities, settings, delay=0.12):
        self.capabilities, self.settings, self.delay = capabilities, settings, delay
        self.server_metadata = server_metadata(settings.task, settings.train_config, settings.num_candidates)
        self.server_metadata["synthetic"] = True

    async def connect(self):
        return self.capabilities

    async def configure(self, config):
        return config

    async def infer(self, observation):
        await asyncio.sleep(self.delay)
        state = np.asarray(observation["observation/state"])
        candidates = np.tile(state, (self.settings.num_candidates, 50, 1)).astype(np.float64)
        p = np.arange(1, 51)
        for i, candidate in enumerate(candidates):
            candidate[:, 0] += 0.0005 * p
            candidate[:, 1] += (i + 1) * 0.0001 * np.sin(p / 8)
            candidate[:, 6] = 0.04
        return {"actions": candidates[0], "race_candidates": candidates}

    async def close(self):
        pass
