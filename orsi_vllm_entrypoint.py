"""Compatibility launcher."""
from vllm_ascend_hotswap.cli import HTTPException, Request, attach_control, main

__all__ = ["HTTPException", "Request", "attach_control", "main"]

if __name__ == "__main__":
    main()
