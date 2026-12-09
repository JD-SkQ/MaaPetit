"""Read one Windows process's WASAPI loopback audio as timestamped stereo PCM."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
import sys
import threading
import time
from uuid import UUID

import numpy as np


SAMPLE_RATE = 44100
HRESULT = ct.c_long
Pointer = ct.c_void_p

_IUNKNOWN = UUID("00000000-0000-0000-C000-000000000046").bytes_le
_IAGILE_OBJECT = UUID("94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90").bytes_le
_COMPLETION_HANDLER = UUID("41D949AB-9862-444A-80F6-C261334DA5EB").bytes_le
_AUDIO_CLIENT = UUID("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2").bytes_le
_CAPTURE_CLIENT = UUID("C8ADBD64-E71E-48A0-A4DE-185C395CD317").bytes_le
_pending_activations = set()


class _Blob(ct.Structure):
    _fields_ = [("length", wt.ULONG), ("data", Pointer)]


class _Variant(ct.Structure):
    _fields_ = [("type", wt.USHORT), ("reserved", wt.USHORT * 3), ("blob", _Blob)]


class _WaveFormat(ct.Structure):
    _pack_ = 1
    _fields_ = [
        ("tag", wt.WORD), ("channels", wt.WORD), ("rate", wt.DWORD),
        ("byte_rate", wt.DWORD), ("block_align", wt.WORD),
        ("bits", wt.WORD), ("extra_size", wt.WORD),
    ]


def _check(result: int, action: str) -> None:
    if result < 0:
        raise OSError(f"{action} (0x{result & 0xFFFFFFFF:08X})")


def _method(obj, slot, result_type, *args):
    table = ct.cast(obj, ct.POINTER(ct.POINTER(Pointer))).contents
    return ct.WINFUNCTYPE(result_type, Pointer, *args)(table[slot])


def _release(obj) -> None:
    if obj:
        _method(obj, 2, wt.ULONG)(obj)


class _Activation:
    """Keep COM callbacks alive until the asynchronous activation completes."""

    def __init__(self):
        self.done = threading.Event()
        self.guard = threading.Lock()
        self.client = Pointer()
        self.result = -1
        self.cancelled = False
        self.references = 1

        @ct.WINFUNCTYPE(HRESULT, Pointer, Pointer, ct.POINTER(Pointer))
        def query_interface(this, iid, output):
            if ct.string_at(iid, 16) in (_IUNKNOWN, _IAGILE_OBJECT, _COMPLETION_HANDLER):
                output[0] = this
                add_ref(this)
                return 0
            output[0] = None
            return -2147467262  # E_NOINTERFACE

        @ct.WINFUNCTYPE(wt.ULONG, Pointer)
        def add_ref(_):
            with self.guard:
                self.references += 1
                return self.references

        @ct.WINFUNCTYPE(wt.ULONG, Pointer)
        def release(_):
            with self.guard:
                self.references -= 1
                if self.references == 0:
                    _pending_activations.discard(self)
                return self.references

        @ct.WINFUNCTYPE(HRESULT, Pointer, Pointer)
        def completed(_, operation):
            status = HRESULT()
            client = Pointer()
            get_result = _method(operation, 3, HRESULT, ct.POINTER(HRESULT), ct.POINTER(Pointer))
            result = get_result(operation, ct.byref(status), ct.byref(client))
            with self.guard:
                self.result = result if result < 0 else status.value
                if self.cancelled:
                    _release(client)
                else:
                    self.client = client
                self.done.set()
            return 0

        self.callbacks = (query_interface, add_ref, release, completed)
        self.vtable = (Pointer * 4)(*(ct.cast(callback, Pointer) for callback in self.callbacks))
        self.object = ct.pointer(ct.cast(self.vtable, Pointer))

    def open(self, pid: int):
        # AUDIOCLIENT_ACTIVATION_PARAMS: process loopback, target PID, include process tree.
        params = (wt.DWORD * 3)(1, pid, 0)
        variant = _Variant(65, (wt.USHORT * 3)(), _Blob(ct.sizeof(params), ct.cast(params, Pointer)))
        activate = ct.WinDLL("Mmdevapi").ActivateAudioInterfaceAsync
        activate.argtypes = [wt.LPCWSTR, Pointer, ct.POINTER(_Variant), Pointer, ct.POINTER(Pointer)]
        activate.restype = HRESULT
        operation = Pointer()
        _pending_activations.add(self)
        try:
            _check(activate(
                r"VAD\Process_Loopback", ct.create_string_buffer(_AUDIO_CLIENT),
                ct.byref(variant), ct.cast(self.object, Pointer), ct.byref(operation),
            ), "ActivateAudioInterfaceAsync")
        except Exception:
            _pending_activations.discard(self)
            raise
        try:
            self.done.wait(2.0)
            with self.guard:
                if not self.done.is_set():
                    self.cancelled = True
                    # Keep the callbacks in _pending_activations until Windows calls them.
                    raise OSError("游戏进程音频启动超时")
                _check(self.result, "激活游戏进程音频")
                return self.client
        finally:
            _release(operation)
            self.callbacks[2](None)


class ProcessLoopback:
    """Capture the game process tree without injecting a module or capturing other apps."""

    sample_rate = SAMPLE_RATE

    def __init__(self, hwnd: int):
        self.hwnd = hwnd
        self.client = Pointer()
        self.capture = Pointer()
        self.ole32 = None
        self.uninitialize = False

    def __enter__(self):
        if sys.platform != "win32" or sys.getwindowsversion().build < 20348:
            raise OSError("进程音频监听需要 Windows 10 Build 20348 或更新版本")
        pid = wt.DWORD()
        window_pid = ct.WinDLL("user32").GetWindowThreadProcessId
        window_pid.argtypes = [wt.HWND, ct.POINTER(wt.DWORD)]
        window_pid.restype = wt.DWORD
        if not window_pid(self.hwnd, ct.byref(pid)) or not pid.value:
            raise OSError("无法取得游戏窗口的进程号")

        try:
            self.ole32 = ct.WinDLL("ole32")
            self.ole32.CoInitializeEx.argtypes = [Pointer, wt.DWORD]
            self.ole32.CoInitializeEx.restype = HRESULT
            status = self.ole32.CoInitializeEx(None, 0)
            if status != -2147417850:  # RPC_E_CHANGED_MODE: COM is already initialized.
                _check(status, "CoInitializeEx")
                self.uninitialize = True
            self.client = _Activation().open(pid.value)
            form = _WaveFormat(1, 2, SAMPLE_RATE, SAMPLE_RATE * 4, 4, 16, 0)
            initialize = _method(self.client, 3, HRESULT, wt.DWORD, wt.DWORD, ct.c_int64,
                                 ct.c_int64, ct.POINTER(_WaveFormat), Pointer)
            mask = 0x00020000 | 0x80000000  # LOOPBACK | AUTOCONVERTPCM
            _check(initialize(self.client, 0, mask, 0, 0, ct.byref(form), None), "初始化游戏音频")
            get_service = _method(self.client, 14, HRESULT, Pointer, ct.POINTER(Pointer))
            _check(get_service(self.client, ct.create_string_buffer(_CAPTURE_CLIENT),
                               ct.byref(self.capture)), "读取游戏音频捕获接口")
            _check(_method(self.client, 10, HRESULT)(self.client), "启动游戏音频监听")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.client:
            _method(self.client, 11, HRESULT)(self.client)
        _release(self.capture)
        _release(self.client)
        self.capture = self.client = Pointer()
        if self.uninitialize:
            self.ole32.CoUninitialize()
            self.uninitialize = False

    def packets(self):
        """Yield (perf_counter timestamp, int16 frames) without blocking on missing audio."""
        size = wt.UINT()
        next_size = _method(self.capture, 5, HRESULT, ct.POINTER(wt.UINT))
        get_buffer = _method(
            self.capture, 3, HRESULT, ct.POINTER(Pointer), ct.POINTER(wt.UINT),
            ct.POINTER(wt.DWORD), ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64),
        )
        release_buffer = _method(self.capture, 4, HRESULT, wt.UINT)
        while True:
            _check(next_size(self.capture, ct.byref(size)), "查询游戏音频数据")
            if size.value == 0:
                return
            buffer, frames, flags, position, qpc = Pointer(), wt.UINT(), wt.DWORD(), ct.c_uint64(), ct.c_uint64()
            status = get_buffer(self.capture, ct.byref(buffer), ct.byref(frames),
                                ct.byref(flags), ct.byref(position), ct.byref(qpc))
            _check(status, "读取游戏音频数据")
            if not frames.value:
                return
            try:
                samples = (np.zeros((frames.value, 2), dtype=np.int16) if flags.value & 2 else
                           np.frombuffer(ct.string_at(buffer, frames.value * 4), dtype="<i2").reshape(-1, 2))
                stamp = qpc.value / 10_000_000.0
                now = time.perf_counter()
                if flags.value & 4 or not 0.0 <= now - stamp <= 2.0:
                    stamp = now - frames.value / SAMPLE_RATE
            finally:
                _check(release_buffer(self.capture, frames.value), "释放游戏音频缓冲区")
            yield stamp, samples
