import json
import pathlib
import sys
import unittest
from unittest import mock


SCRIPTS_DIR = pathlib.Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import resource_scheduler as rs


class ResourceSchedulerTests(unittest.TestCase):
    def make_state(self, gpu_count=0):
        gpus = [
            rs.GPUInfo(
                id=str(index),
                vendor="nvidia",
                name=f"GPU {index}",
                memory_total_mb=24576,
                memory_free_mb=20000,
                utilization_percent=5.0,
                temperature_c=45.0,
            )
            for index in range(gpu_count)
        ]
        return rs.SystemState(
            cpu=rs.CPUInfo(
                physical_cores=8,
                logical_cores=16,
                current_usage_percent=10.0,
                per_cpu_usage_percent=[10.0] * 16,
                load_average=[1.0, 1.0, 1.0],
                numa_nodes=[rs.NumaNode(id=0, cpu_ids=list(range(16)))],
                model="Test CPU",
            ),
            gpus=gpus,
            memory=rs.MemoryInfo(total_gb=64.0, available_gb=48.0, used_percent=25.0),
            disks=[
                rs.DiskInfo(
                    mountpoint="/",
                    total_gb=1000.0,
                    free_gb=800.0,
                    used_percent=20.0,
                )
            ],
            platform="linux",
            timestamp="2026-05-09T00:00:00Z",
        )

    def test_parse_cpu_list_handles_ranges_and_singletons(self):
        self.assertEqual(rs.parse_cpu_list("0-3,6,8-9"), [0, 1, 2, 3, 6, 8, 9])

    def test_infer_requirement_detects_gpu_training(self):
        requirement = rs.infer_requirement(
            "Train a PyTorch model with CUDA",
            command="python train.py --device cuda",
        )
        self.assertEqual(requirement.primary_resource, "GPU")
        self.assertEqual(requirement.parallel_mode, "gpu_single_or_data_parallel")
        self.assertTrue(any("cuda" in reason.lower() for reason in requirement.reasons))

    def test_explicit_cpu_device_overrides_training_keyword(self):
        requirement = rs.infer_requirement(
            "Train a model on CPU only",
            command="python train.py --device cpu",
        )
        self.assertEqual(requirement.primary_resource, "CPU")
        self.assertTrue(any("explicit cpu" in reason.lower() for reason in requirement.reasons))

    def test_gpu_plan_falls_back_to_cpu_when_no_gpu_is_available(self):
        plan = rs.plan_allocation(
            self.make_state(gpu_count=0),
            rs.infer_requirement("run cuda training", command="python train.py"),
            task_units=2,
        )
        self.assertEqual(plan.requirement.primary_resource, "GPU")
        self.assertEqual(plan.fallback_resource, "CPU")
        self.assertEqual(len(plan.allocations), 2)
        self.assertEqual(plan.allocations[0].env_vars["CUDA_VISIBLE_DEVICES"], "")
        self.assertTrue(any("No suitable GPU" in warning for warning in plan.warnings))

    def test_cpu_plan_sets_thread_env_and_core_affinity(self):
        plan = rs.plan_allocation(
            self.make_state(gpu_count=0),
            rs.infer_requirement("compile a large project", command="make -j"),
            task_units=1,
        )
        allocation = plan.allocations[0]
        self.assertEqual(allocation.gpu_ids, [])
        self.assertEqual(allocation.cpu_cores, list(range(8)))
        self.assertEqual(allocation.env_vars["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(allocation.env_vars["OMP_NUM_THREADS"], "8")
        self.assertEqual(allocation.env_vars["MKL_NUM_THREADS"], "8")
        self.assertEqual(allocation.env_vars["OPENBLAS_NUM_THREADS"], "8")

    def test_gpu_plan_selects_available_gpus_and_isolates_visibility(self):
        plan = rs.plan_allocation(
            self.make_state(gpu_count=2),
            rs.infer_requirement("batch image inference on gpu", command="python infer.py"),
            task_units=4,
            min_gpu_memory_mb=4096,
        )
        self.assertEqual(len(plan.allocations), 2)
        self.assertEqual(plan.allocations[0].gpu_ids, ["0"])
        self.assertEqual(plan.allocations[0].env_vars["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(plan.allocations[1].gpu_ids, ["1"])
        self.assertEqual(plan.allocations[1].env_vars["CUDA_VISIBLE_DEVICES"], "1")

    def test_build_command_omits_taskset_when_unavailable(self):
        allocation = rs.ResourceAllocation(
            cpu_cores=[0, 1],
            gpu_ids=[],
            env_vars={"OMP_NUM_THREADS": "2"},
            concurrency=1,
            command_prefix=[],
            reason="test",
            warnings=[],
        )
        with mock.patch.object(rs.shutil, "which", return_value=None):
            prepared = rs.prepare_command("python script.py", allocation)
        self.assertEqual(prepared.command, "python script.py")
        self.assertEqual(prepared.env_updates["OMP_NUM_THREADS"], "2")

    def test_plan_to_dict_is_json_serializable(self):
        plan = rs.plan_allocation(
            self.make_state(gpu_count=1),
            rs.infer_requirement("run torch inference", command="python infer.py"),
            task_units=1,
        )
        encoded = json.dumps(plan.to_dict(), sort_keys=True)
        self.assertIn('"primary_resource": "GPU"', encoded)


if __name__ == "__main__":
    unittest.main()
