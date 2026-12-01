"""Optional local-framework integration checks; core tests remain standalone."""
import asyncio
from dataclasses import replace
import json
import time

import numpy as np
import pytest

from race.deployment import add_sources, source_root, task_spec

try:
    add_sources(forcebench=source_root("ForceBenchWeb"), openpi=True)
except FileNotFoundError:
    pytest.skip("Local ForceBench/OpenPI sources not present", allow_module_level=True)
pytest.importorskip("cv2")
pytest.importorskip("yaml")
pytest.importorskip("msgpack")
pytest.importorskip("websockets")

from forcebench.config import load_run_configuration
from forcebench.runner.transport import OpenPIWebSocketPolicyClient
from race.forcebench import ProgressHistory, RACERunner, validate_state
from race.mock import FreshMockRobot, MockTransport
from race.server import CandidatePolicy, candidate_array, check_server, server_metadata


def test_delayed_image_uses_progress_at_capture_not_rpc_dispatch():
    history = ProgressHistory()
    history.append(10, 0)
    history.append(10.10, 1)
    history.append(10.15, 2)
    observed = history.at(10.12)
    assert observed == 1
    assert 5 - observed == 4  # delivery after 5 completed endpoints: discard four
    assert history.at(9.9) == 0
    with pytest.raises(ValueError, match="monotonic"):
        history.append(10.14, 3)


def test_invalid_measured_state_cannot_bypass_drift_comparison():
    state = FreshMockRobot().get_state()
    with pytest.raises(ValueError, match="position"):
        validate_state(replace(state, position=np.array([np.nan, 0, 0])))
    with pytest.raises(ValueError, match="tcp_velocity"):
        validate_state(replace(state, extras={**state.extras, "tcp_velocity": np.full(6, np.inf)}))


def test_openpi_server_and_forcebench_transport_preserve_all_candidates():
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from websockets.asyncio.server import serve

    async def scenario():
        spec = task_spec("flip")[1]
        class Model:
            count = 0
            def infer(self, obs):
                self.count += 1
                return {"actions": np.full((50, 7), self.count, np.float32)}
        metadata = server_metadata("flip", spec.train_config, 4)
        server = WebsocketPolicyServer(CandidatePolicy(Model(), metadata), metadata=metadata)
        async with serve(server._handler, "127.0.0.1", 0, compression=None) as socket:
            port = socket.sockets[0].getsockname()[1]
            transport = OpenPIWebSocketPolicyClient(f"ws://127.0.0.1:{port}", timeout=2)
            try:
                await transport.connect()
                check_server(transport.server_metadata, spec)
                await transport.configure({})
                result = await transport.infer({"observation/state": np.zeros(7)})
                np.testing.assert_array_equal(candidate_array(result, 4)[:, 0, 0], [1, 2, 3, 4])
            finally:
                await transport.close()
    asyncio.run(scenario())


def test_cancel_during_inference_stops_driver_and_cameras(tmp_path):
    async def scenario():
        spec = task_spec("flip")[1]
        resolved = load_run_configuration(source_root("ForceBenchWeb") / "configs/runs/flipping_pi05.yaml")
        class Robot(FreshMockRobot):
            stopped = False
            def safe_stop(self):
                self.stopped = True
                super().safe_stop()
        class Cameras:
            stopped = False
            def start(self):
                pass
            def read(self):
                return {name: {"image": np.zeros((224, 224, 3), np.uint8), "monotonic_timestamp": time.monotonic()}
                        for name in ("global", "wrist")}
            def stop(self):
                self.stopped = True
        class Transport(MockTransport):
            def __init__(self):
                super().__init__(resolved.policy_protocol_config(), spec, delay=30)
                self.entered = asyncio.Event()
                self.cancelled = self.closed = False
            async def infer(self, observation):
                self.entered.set()
                try:
                    return await super().infer(observation)
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
            async def close(self):
                self.closed = True
        transport, robot, cameras = Transport(), Robot(), Cameras()
        runner = RACERunner(settings=spec, log=tmp_path / "events.jsonl", transport=transport,
                            robot=robot, camera_hub=cameras, config=resolved.policy_runtime_config(),
                            profile=replace(resolved.runner_execution_profile(), dropout_enabled=False))
        task = asyncio.create_task(runner.run())
        await asyncio.wait_for(transport.entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert robot.stopped and cameras.stopped and transport.closed and transport.cancelled
        stop = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[-1])
        assert stop["commands_sent"] == 0 and not stop["cleanup_errors"]
    asyncio.run(scenario())
