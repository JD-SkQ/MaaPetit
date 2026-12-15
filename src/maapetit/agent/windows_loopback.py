"""Windows WASAPI loopback for the connected game's process tree only."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack
import ctypes as ct
from functools import cache
import sys
import threading
import time
from uuid import UUID

import numpy as np

from maapetit.agent.img_types import I16Array


SAMPLE_RATE = 44_100
_UINT = ct.c_uint32
_HRESULT = ct.c_int32
_P = ct.c_void_p
_IUNKNOWN = UUID("00000000-0000-0000-C000-000000000046").bytes_le
_IAGILE_OBJECT = UUID("94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90").bytes_le
_COMPLETION_HANDLER = UUID("41D949AB-9862-444A-80F6-C261334DA5EB").bytes_le
_AUDIO_CLIENT = UUID("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2").bytes_le
_CAPTURE_CLIENT = UUID("C8ADBD64-E71E-48A0-A4DE-185C395CD317").bytes_le
_LOOPBACK = 0x00020000
_AUTOCONVERTPCM = 0x80000000
_DISCONTINUITY = 1
_SILENT = 2
_TIMESTAMP_ERROR = 4
_MAX_BATCH = 8
_RPC_E_CHANGED_MODE = -2147417850


class _Blob(ct.Structure):
    _fields_ = [("length", _UINT), ("data", _P)]


class _Variant(ct.Structure):
    _fields_ = [("type", ct.c_uint16), ("reserved", ct.c_uint16 * 3), ("blob", _Blob)]


class _WaveFormat(ct.Structure):
    _pack_ = 1
    _fields_ = [
        ("tag", ct.c_uint16), ("channels", ct.c_uint16), ("rate", _UINT),
        ("byte_rate", _UINT), ("block_align", ct.c_uint16),
        ("bits", ct.c_uint16), ("extra_size", ct.c_uint16),
    ]


def _check(result: int, action: str) -> None:
    if result < 0:
        raise OSError(f"{action} (0x{result & 0xFFFFFFFF:08X})")


def _method(obj: _P, slot: int, *args) -> Callable[..., int]:
    """Bind one Win32 COM method, with the interface pointer as its first argument."""
    if not obj:
        raise OSError("游戏音频接口不可用")
    table = ct.cast(obj, ct.POINTER(ct.POINTER(_P))).contents
    address = table[slot]
    if not address:
        raise OSError("游戏音频接口缺少方法")
    return ct.WINFUNCTYPE(_HRESULT, _P, *args)(address)


def _release(obj: _P) -> None:
    if obj:
        _method(obj, 2)(obj)  # IUnknown::Release


# Windows retains the handler across asynchronous completion, including after a
# cancelled wait. Keep its COM identity alive through the final IUnknown::Release.
_handlers: dict[int, _Completion] = {}
_handler_lock = threading.Lock()


class _Completion:
    def __init__(self) -> None:
        self.done = threading.Event()
        self.references = 1
        self.vtable = ct.cast(_handler_table(), _P)
        self.address = ct.addressof(self.vtable)
        with _handler_lock:
            _handlers[self.address] = self


def _add_ref(this: int) -> int:
    with _handler_lock:
        handler = _handlers[this]
        handler.references += 1
        return handler.references


def _drop_ref(this: int) -> int:
    with _handler_lock:
        handler = _handlers[this]
        handler.references -= 1
        if not handler.references:
            del _handlers[this]
        return handler.references


@cache
def _handler_table() -> ct.Array[_P]:
    """One process-lifetime vtable so a late Release never frees its own callback."""
    def query(this, iid, output):
        if not output:
            return -2147467261  # E_POINTER
        output[0] = None
        if not iid or ct.string_at(iid, 16) not in (_IUNKNOWN, _IAGILE_OBJECT, _COMPLETION_HANDLER):
            return -2147467262  # E_NOINTERFACE
        _add_ref(this)
        output[0] = this
        return 0

    def completed(this: int, _operation: int) -> int:
        with _handler_lock:
            handler = _handlers[this]
        handler.done.set()
        return 0

    callbacks = (
        ct.WINFUNCTYPE(_HRESULT, _P, _P, ct.POINTER(_P))(query),
        ct.WINFUNCTYPE(_UINT, _P)(_add_ref),
        ct.WINFUNCTYPE(_UINT, _P)(_drop_ref),
        ct.WINFUNCTYPE(_HRESULT, _P, _P)(completed),
    )
    return (_P * 4)(*(ct.cast(callback, _P) for callback in callbacks))


def _check_stop(is_stopped: Callable[[], bool]) -> None:
    if is_stopped():
        from maapetit.agent.task_control import TaskStopped
        raise TaskStopped()


def _activate(pid: int, is_stopped: Callable[[], bool]) -> _P:
    # AUDIOCLIENT_ACTIVATION_PARAMS: process loopback, PID, include process tree.
    params = (_UINT * 3)(1, pid, 0)
    variant = _Variant(65, (ct.c_uint16 * 3)(), _Blob(ct.sizeof(params), ct.cast(params, _P)))
    activate = ct.WinDLL("Mmdevapi").ActivateAudioInterfaceAsync
    activate.argtypes = [ct.c_wchar_p, _P, ct.POINTER(_Variant), _P, ct.POINTER(_P)]
    activate.restype = _HRESULT
    operation = _P()
    handler = _Completion()
    try:
        _check(activate(
            r"VAD\Process_Loopback", ct.create_string_buffer(_AUDIO_CLIENT),
            ct.byref(variant), handler.address, ct.byref(operation),
        ), "ActivateAudioInterfaceAsync")
        deadline = time.perf_counter() + 2.0
        while not handler.done.wait(0.025):
            _check_stop(is_stopped)
            if time.perf_counter() >= deadline:
                raise OSError("游戏进程音频启动超时")
        _check_stop(is_stopped)
        # Acquire the result on the audio thread. A cancelled wait never takes
        # ownership of a client delivered by a later completion callback.
        status, client = _HRESULT(), _P()
        get_result = _method(operation, 3, ct.POINTER(_HRESULT), ct.POINTER(_P))
        result = get_result(operation, ct.byref(status), ct.byref(client))
        if result < 0 or status.value < 0:
            _release(client)
        _check(result, "GetActivateResult")
        _check(status.value, "激活游戏进程音频")
        return client
    finally:
        try:
            _release(operation)
        finally:
            _drop_ref(handler.address)


def _game_pid(hwnd: int) -> int:
    if sys.platform != "win32" or sys.getwindowsversion().build < 20348:
        raise OSError("进程音频监听需要 Windows 10 Build 20348 或更新版本")
    if not hwnd:
        raise OSError("缺少游戏窗口")
    pid = _UINT()
    window_pid = ct.WinDLL("user32").GetWindowThreadProcessId
    window_pid.argtypes = [_P, ct.POINTER(_UINT)]
    window_pid.restype = _UINT
    if not window_pid(hwnd, ct.byref(pid)) or not pid.value:
        raise OSError("无法取得游戏窗口的进程号")
    return pid.value


class ProcessLoopback:
    """Read a bounded batch of stereo PCM in the caller's COM apartment."""

    sample_rate = SAMPLE_RATE

    def __init__(self, hwnd: int, *, is_stopped: Callable[[], bool] = lambda: False):
        self.hwnd = hwnd
        self._is_stopped = is_stopped
        self._resources = ExitStack()
        self._capture = _P()
        self._owner: int | None = None
        self._previous_end: float | None = None
        self._pending: deque[tuple[float, I16Array]] = deque()

    def __enter__(self) -> ProcessLoopback:
        if self._owner is not None:
            raise RuntimeError("游戏音频监听已启动")
        _check_stop(self._is_stopped)
        pid = _game_pid(self.hwnd)
        ole32 = ct.WinDLL("ole32")
        ole32.CoInitializeEx.argtypes = [_P, _UINT]
        ole32.CoInitializeEx.restype = _HRESULT
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None
        # Balance S_OK/S_FALSE, but do not tear down an existing STA. The
        # completion callback is agile and only signals an Event.
        status = ole32.CoInitializeEx(None, 0)
        if status != _RPC_E_CHANGED_MODE:
            _check(status, "CoInitializeEx")
            self._resources.callback(ole32.CoUninitialize)
        self._owner = threading.get_ident()
        self._previous_end = None
        try:
            client = _activate(pid, self._is_stopped)
            self._resources.callback(_release, client)
            form = _WaveFormat(1, 2, SAMPLE_RATE, SAMPLE_RATE * 4, 4, 16, 0)
            initialize = _method(client, 3, _UINT, _UINT, ct.c_int64,
                                 ct.c_int64, ct.POINTER(_WaveFormat), _P)
            _check(initialize(client, 0, _LOOPBACK | _AUTOCONVERTPCM, 0, 0,
                              ct.byref(form), None), "初始化游戏音频")
            get_service = _method(client, 14, _P, ct.POINTER(_P))
            _check(get_service(client, ct.create_string_buffer(_CAPTURE_CLIENT),
                               ct.byref(self._capture)), "读取游戏音频捕获接口")
            if not self._capture:
                raise OSError("游戏音频捕获接口不可用")
            self._resources.callback(_release, self._capture)
            stop = _method(client, 11)
            _check(_method(client, 10)(client), "启动游戏音频监听")
            self._resources.callback(stop, client)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_) -> None:
        if self._owner is None:
            return
        self._check_thread()
        self._owner = None
        self._capture = _P()
        self._pending.clear()
        self._resources.close()

    def _check_thread(self) -> None:
        if self._owner != threading.get_ident():
            raise RuntimeError("只能在启动游戏音频监听的线程内读取和释放")

    def _read_batch(self, capture: _P) -> None:
        batch: list[tuple[float | None, I16Array]] = []
        get_buffer = _method(capture, 3, ct.POINTER(_P), ct.POINTER(_UINT),
                             ct.POINTER(_UINT), _P, ct.POINTER(ct.c_uint64))
        release_buffer = _method(capture, 4, _UINT)
        for _ in range(_MAX_BATCH):
            data, frames, flags, qpc = _P(), _UINT(), _UINT(), ct.c_uint64()
            result = get_buffer(capture, ct.byref(data), ct.byref(frames),
                                ct.byref(flags), None, ct.byref(qpc))
            _check(result, "读取游戏音频数据")
            if not frames.value:  # AUDCLNT_S_BUFFER_EMPTY
                break
            try:
                # WASAPI may flag the first packet. A later gap invalidates the current bar.
                if flags.value & _DISCONTINUITY and (batch or self._previous_end is not None):
                    raise OSError("游戏音频流不连续")
                if frames.value > SAMPLE_RATE:
                    raise OSError("游戏音频数据包长度异常")
                if flags.value & _SILENT:
                    samples = np.zeros((frames.value, 2), dtype=np.int16)
                elif not data:
                    raise OSError("游戏音频缓冲区为空")
                else:
                    payload = ct.string_at(data, frames.value * 4)
                    samples = np.frombuffer(payload, dtype=np.int16).reshape(-1, 2)
            finally:
                _check(release_buffer(capture, frames.value), "释放游戏音频缓冲区")
            # GetBuffer's QPC refers to the first sample, in 100 ns units.
            stamp = qpc.value / 10_000_000
            valid = qpc.value and not (flags.value & _TIMESTAMP_ERROR) and 0 <= time.perf_counter() - stamp <= 2
            batch.append((stamp if valid else None, samples))

        if not batch:
            return
        # Backdate an untimed prefix from the next trusted QPC, or the end of
        # this poll. Never assign several buffered packets the same wall time.
        now = time.perf_counter()
        anchor = now
        missing = 0
        for timestamp, samples in batch:
            if timestamp is not None:
                anchor = timestamp
                break
            missing += len(samples)
        expected = anchor - missing / SAMPLE_RATE
        if self._previous_end is not None and expected - self._previous_end < 0.065:
            expected = self._previous_end
        pending: deque[tuple[float, I16Array]] = deque()
        for timestamp, samples in batch:
            # Repeated or regressing QPCs must not rewind the sample clock.
            if timestamp is not None and timestamp < expected - 0.065:
                raise OSError("游戏音频时间戳不连续")
            timestamp = expected if timestamp is None else max(expected, timestamp)
            if timestamp > now:
                raise OSError("游戏音频时间戳异常")
            pending.append((timestamp, samples))
            expected = timestamp + len(samples) / SAMPLE_RATE
        self._pending = pending
        self._previous_end = expected

    def packets(self) -> Iterator[tuple[float, I16Array]]:
        """Keep any unread packets when the caller interrupts a batch for a key deadline."""
        self._check_thread()
        capture = self._capture
        if not self._pending:
            self._read_batch(capture)
        while self._pending and self._capture is capture:
            self._check_thread()
            yield self._pending.popleft()
