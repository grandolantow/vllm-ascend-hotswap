"""Standalone TP2 CANN AllGather workaround. No controller dependencies."""
import importlib.abc
import importlib.machinery
import sys
from typing import Any


def _patch_base_device_comm_module(mod: Any) -> None:
    """Workaround CANN 9.2.1 Ascend 950DT UB (Proto=4) HCCL AllGather >~2MB EI0006 hang on world_size >= 2.

    For floating-point NPU tensors >= 1 MiB on world_size >= 2, implements all_gather via
    zero-padded `dist.all_reduce` (0.0 + x == x for BF16/FP16/FP32), avoiding the
    broken AICPU_TS AllGather channel path while keeping small (<1 MiB) tensors on native all_gather.
    """
    cls = getattr(mod, "DeviceCommunicatorBase", None)
    if cls is None or getattr(cls, "_orsi_npu_ag_patched", False):
        return
    orig_all_gather = getattr(cls, "all_gather", None)
    if not callable(orig_all_gather):
        return

    cls._vahs_originals={k:vars(cls).get(k) for k in ("all_gather","reduce_scatter","reduce_scatterv")}
    def _safe_all_gather(self, input_, dim: int = -1):
        import torch
        import torch.distributed as dist

        nbytes = int(input_.numel()) * int(input_.element_size())
        dev_type = str(getattr(input_.device, "type", ""))
        if (
            int(getattr(self, "world_size", 1)) >= 2
            and dev_type in ("npu", "privateuseone")
            and input_.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and nbytes >= 1_000_000
        ):
            if getattr(self, "device_group", None) is None:
                raise RuntimeError("Cannot run guarded TP2 AllGather without device_group")
            # Fail-closed inside collective: NEVER catch & fall back to orig_all_gather
            # (which could cause collective mismatch across ranks or re-enter EI0006 hang).
            if dim < 0:
                dim += input_.dim()
            if dim < 0 or dim >= input_.dim():
                raise IndexError(f"all_gather dim {dim} out of range for shape {tuple(input_.shape)}")
            inp = input_.contiguous()
            input_size = inp.size()
            output_size = (input_size[0] * self.world_size,) + input_size[1:]
            output_tensor = torch.zeros(output_size, dtype=inp.dtype, device=inp.device)
            r0 = int(self.rank_in_group) * input_size[0]
            output_tensor[r0 : r0 + input_size[0]].copy_(inp)
            dist.all_reduce(output_tensor, group=self.device_group)
            output_tensor = output_tensor.reshape((self.world_size,) + input_size)
            output_tensor = output_tensor.movedim(0, dim)
            output_tensor = output_tensor.reshape(
                input_size[:dim]
                + (self.world_size * input_size[dim],)
                + input_size[dim + 1 :]
            )
            return output_tensor
        return orig_all_gather(self, input_, dim=dim)

    setattr(cls, "all_gather", _safe_all_gather)

    orig_reduce_scatter = getattr(cls, "reduce_scatter", None)
    if callable(orig_reduce_scatter):
        def _safe_reduce_scatter(self, input_, dim: int = -1):
            import torch
            import torch.distributed as dist

            nbytes = int(input_.numel()) * int(input_.element_size())
            dev_type = str(getattr(input_.device, "type", ""))
            if (
                int(getattr(self, "world_size", 1)) >= 2
                and dev_type in ("npu", "privateuseone")
                and input_.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and nbytes >= 1_000_000
            ):
                if getattr(self, "device_group", None) is None:
                    raise RuntimeError("Cannot run guarded ReduceScatter without device_group")
                if dim < 0:
                    dim += input_.dim()
                if dim < 0 or dim >= input_.dim():
                    raise IndexError(f"reduce_scatter dim {dim} out of range for shape {tuple(input_.shape)}")
                inp = input_.movedim(dim, 0).contiguous()
                ws = int(self.world_size)
                if inp.shape[0] % ws != 0:
                    raise ValueError(f"reduce_scatter dim0 {inp.shape[0]} not divisible by world_size {ws}")
                buf = inp.clone()
                dist.all_reduce(buf, group=self.device_group)
                chunk = buf.shape[0] // ws
                r0 = int(self.rank_in_group) * chunk
                return buf[r0 : r0 + chunk].movedim(0, dim).contiguous().clone()
            return orig_reduce_scatter(self, input_, dim=dim)

        setattr(cls, "reduce_scatter", _safe_reduce_scatter)

    orig_reduce_scatterv = getattr(cls, "reduce_scatterv", None)
    if callable(orig_reduce_scatterv):
        def _safe_reduce_scatterv(self, input_, dim: int = -1, sizes=None):
            import torch
            import torch.distributed as dist

            if sizes is None:
                return self.reduce_scatter(input_, dim=dim)
            nbytes = int(input_.numel()) * int(input_.element_size())
            dev_type = str(getattr(input_.device, "type", ""))
            if (
                int(getattr(self, "world_size", 1)) >= 2
                and dev_type in ("npu", "privateuseone")
                and input_.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and nbytes >= 1_000_000
            ):
                if getattr(self, "device_group", None) is None:
                    raise RuntimeError("Cannot run guarded ReduceScatterV without device_group")
                if dim < 0:
                    dim += input_.dim()
                if dim < 0 or dim >= input_.dim():
                    raise IndexError(f"reduce_scatterv dim {dim} out of range for shape {tuple(input_.shape)}")
                inp = input_.movedim(dim, 0).contiguous()
                ws = int(self.world_size)
                if (
                    len(sizes) != ws
                    or any(type(s) is not int or s < 0 for s in sizes)
                    or sum(sizes) != inp.shape[0]
                ):
                    raise ValueError(f"invalid reduce_scatterv split sizes {sizes!r} for dim0={inp.shape[0]}, world_size={ws}")
                buf = inp.clone()
                dist.all_reduce(buf, group=self.device_group)
                rank = int(self.rank_in_group)
                r0 = sum(sizes[:rank])
                r1 = r0 + sizes[rank]
                return buf[r0:r1].movedim(0, dim).contiguous().clone()
            return orig_reduce_scatterv(self, input_, dim=dim, sizes=sizes)

        setattr(cls, "reduce_scatterv", _safe_reduce_scatterv)

    setattr(cls, "_orsi_npu_ag_patched", True)


_TARGET = "vllm.distributed.device_communicators.base_device_communicator"


class _Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError(fullname)
        execute = spec.loader.exec_module

        def guarded(module):
            execute(module)
            _patch_base_device_comm_module(module)
            if not getattr(module.DeviceCommunicatorBase, "_orsi_npu_ag_patched", False):
                raise RuntimeError("Cannot install TP2 CANN AllGather guard")

        spec.loader.exec_module = guarded
        return spec


def install():
    if _TARGET in sys.modules:
        _patch_base_device_comm_module(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _Guard())

def uninstall():
    sys.meta_path[:]=[f for f in sys.meta_path if not isinstance(f,_Guard)]
    cls=getattr(sys.modules.get(_TARGET),"DeviceCommunicatorBase",None)
    if hasattr(cls, "_vahs_originals"):
        for k, v in cls._vahs_originals.items():
            if v is not None:
                setattr(cls, k, v)
            elif k in vars(cls):
                delattr(cls, k)
        del cls._vahs_originals, cls._orsi_npu_ag_patched
