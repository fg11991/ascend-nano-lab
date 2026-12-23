"""Two-rank numerical check, independent of vLLM. Use torch.distributed.run."""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist


def create_tp_group(backend):
    # acce5123: utils.create_hccl_pg_options("tp") sets these two fields.
    # The general factory also evaluates DP settings, which need a live
    # VllmConfig. Keep this diagnostic independent of vLLM imports.
    options = None
    if backend == "hccl":
        import torch_npu

        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {"group_name": "tp", "hccl_buffer_size": 200}
    return dist.new_group(ranks=[0, 1], backend=backend, pg_options=options, timeout=timedelta(seconds=90))


def check_collectives(rank, device, sync, group):
    # Each size is the per-rank input for the collective. Run tiny messages
    # as well as one row and a 1024-row batch of Nano hidden activations.
    for dtype, count in [(torch.bfloat16, 3072), (torch.bfloat16, 3072 * 1024), (torch.float32, 1)]:
        label = f"rank={rank} dtype={dtype} count={count}"
        print(f"{label} stage=local_copy", flush=True)
        source = torch.full((count,), rank + 1, dtype=dtype, device=device)
        reduced = source.clone()
        sync()
        if source[0].item() != rank + 1:
            raise AssertionError("local device value mismatch")
        print(f"{label} stage=all_reduce", flush=True)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=group)
        print(f"{label} stage=reduce_sync", flush=True)
        sync()
        if not torch.all(reduced.cpu() == 3).item():
            raise AssertionError("all_reduce sum mismatch")
        print(f"{label} stage=all_gather", flush=True)
        gathered = [torch.empty_like(source) for _ in range(2)]
        dist.all_gather(gathered, source, group=group)
        print(f"{label} stage=gather_sync", flush=True)
        sync()
        if not all(torch.all(x.cpu() == i + 1).item() for i, x in enumerate(gathered)):
            raise AssertionError("all_gather rank order or value mismatch")
        print(f"{label} result=ok", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cpu-test", action="store_true", help="Validate the test harness using Gloo on CPU only"
    )
    parser.add_argument("--default-group", action="store_true", help="Use only the default group as a control")
    args = parser.parse_args()
    cpu = args.cpu_test
    rank = int(os.environ["LOCAL_RANK"])
    if (
        rank not in (0, 1)
        or int(os.environ["RANK"]) != rank
        or os.environ.get("WORLD_SIZE") != "2"
        or os.environ.get("LOCAL_WORLD_SIZE") != "2"
    ):
        raise SystemExit("Requires exactly two ranks on one node")
    if cpu:
        backend, device, sync = "gloo", "cpu", lambda: None
    else:
        if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "0,1":
            raise SystemExit("Requires ASCEND_RT_VISIBLE_DEVICES=0,1 with verified device mapping")
        import torch_npu  # noqa: F401

        print(f"rank={rank} stage=set_device", flush=True)
        torch.npu.set_device(rank)
        backend, device, sync = "hccl", f"npu:{rank}", torch.npu.synchronize
    print(f"rank={rank} stage=local_tensor", flush=True)
    marker = torch.full((1,), rank + 1, dtype=torch.bfloat16, device=device)
    sync()
    if marker.item() != rank + 1:
        raise AssertionError("pre-communication device check failed")
    print(f"rank={rank} backend={backend} stage=init_process_group", flush=True)
    dist.init_process_group(backend, timeout=timedelta(seconds=90))
    try:
        if args.default_group:
            group = dist.group.WORLD
        else:
            print(f"rank={rank} stage=new_tp_group", flush=True)
            group = create_tp_group(backend)
        print(f"rank={rank} group={'default' if args.default_group else 'tp'} stage=group_ready", flush=True)
        check_collectives(rank, device, sync, group)
    finally:
        print(f"rank={rank} stage=destroy_process_group", flush=True)
        dist.destroy_process_group()
    print(f"rank={rank} backend={backend} PASS", flush=True)


if __name__ == "__main__":
    main()
