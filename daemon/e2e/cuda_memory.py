"""Hold and repeatedly verify 64 MiB through the CUDA driver, without PyTorch."""
import ctypes as c
import json
import os
import time

cuda = c.CDLL("libcuda.so.1")

def call(name, types, *args):
    function = getattr(cuda, name)
    function.argtypes = types
    function.restype = c.c_int
    result = function(*args)
    if result:
        raise RuntimeError(f"{name} returned CUDA error {result}")

call("cuInit", [c.c_uint], 0)
device, context, pointer = c.c_int(), c.c_void_p(), c.c_uint64()
call("cuDeviceGet", [c.POINTER(c.c_int), c.c_int], c.byref(device), 0)
call("cuCtxCreate_v2", [c.POINTER(c.c_void_p), c.c_uint, c.c_int], c.byref(context), 0, device)
size = 64 << 20
call("cuMemAlloc_v2", [c.POINTER(c.c_uint64), c.c_size_t], c.byref(pointer), size)
call("cuMemsetD8_v2", [c.c_uint64, c.c_ubyte, c.c_size_t], pointer, 0x5A, size)
buffer = c.create_string_buffer(size)
expected = bytes([0x5A]) * size
iteration = 0
while True:
    call("cuMemcpyDtoH_v2", [c.c_void_p, c.c_uint64, c.c_size_t], buffer, pointer, size)
    if buffer.raw != expected:
        raise RuntimeError("device memory changed across checkpoint/restore")
    iteration += 1
    with open("/tmp/progress.next", "w") as output:
        json.dump({"iteration": iteration, "intact": True, "bytes": size}, output)
    os.replace("/tmp/progress.next", "/tmp/progress.json")
    if iteration == 1:
        print("CUDA memory ready", flush=True)
    time.sleep(1)
