# Copyright 2026 OptAI UG (haftungsbeschraenkt)
# SPDX-License-Identifier: Apache-2.0

"""Run with torchrun --standalone --nproc-per-node=2 after building the extension."""

import os
import unittest


@unittest.skipUnless(
    os.environ.get("WORLD_SIZE") == "2" and "LOCAL_RANK" in os.environ,
    "requires two ranks launched by torchrun",
)
class TestNativeCollectives(unittest.TestCase):
    def test_launch_ownership_and_overflow(self):
        import torch
        import torch.distributed as dist

        from traceml_ai.instrumentation import collectives

        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        try:
            _, factory = collectives._install()
            self.assertEqual(factory.__module__, "_traceml_collectives")
            first, second = factory(1), factory(2)
            tensor = torch.ones(4096, device="cuda")
            first.phase = "backward"
            work = dist.all_reduce(tensor, async_op=True)
            first.phase = None
            second.phase = "custom"
            work.wait()
            self.assertTrue(torch.all(tensor == 2))
            dist.all_reduce(tensor)
            second.phase = None
            torch.cuda.synchronize()
            factory.poll_pending()
            for batch, phase in [(second, "custom"), (first, "backward")]:
                (result,) = batch.resolve()
                self.assertEqual(result[:2], ("all_reduce", phase))
                self.assertIsNotNone(result[3])
            self.assertTrue(torch.all(tensor == 4))

            # Saturating timing slots must not suppress any user operation.
            full = factory(3)
            full.phase = "unknown"
            for _ in range(collectives._MAX_PENDING + 1):
                tensor.fill_(1)
                dist.all_reduce(tensor)
            full.phase = None
            torch.cuda.synchronize()
            self.assertTrue(torch.all(tensor == 2))
            self.assertEqual(full.dropped, 1)
            self.assertEqual(len(full.resolve()), collectives._MAX_PENDING)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
