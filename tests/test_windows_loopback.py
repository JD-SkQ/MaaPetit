"""Offline WASAPI boundary tests. No audio device or game is opened."""

from __future__ import annotations

import ctypes as ct
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from maapetit.agent import windows_loopback as loop
from maapetit.agent.task_control import TaskStopped


class ActivationTests(unittest.TestCase):
    def test_unsupported_platform_never_opens_audio_devices(self):
        with (patch.object(loop.sys, "platform", "linux"),
              patch.object(ct, "WinDLL", create=True) as load):
            with self.assertRaises(OSError), loop.ProcessLoopback(123):
                self.fail()
            load.assert_not_called()

    def test_cancelled_activation_keeps_late_callback_alive_until_release(self):
        # Simulate the system holding its own reference across a stop request.
        dll = Mock()
        saved = []

        def activate(path, iid, params, handler, operation):
            self.assertEqual(path, r"VAD\Process_Loopback")
            blob = params._obj.blob
            self.assertEqual((params._obj.type, blob.length), (65, 12))
            self.assertEqual(tuple((ct.c_uint32 * 3).from_address(blob.data)), (1, 321, 0))
            loop._add_ref(handler)
            saved.append(handler)
            operation._obj.value = 1
            return 0

        dll.ActivateAudioInterfaceAsync.side_effect = activate
        with (patch.object(ct, "WinDLL", return_value=dll, create=True),
              patch.object(ct, "WINFUNCTYPE", getattr(ct, "WINFUNCTYPE", ct.CFUNCTYPE), create=True),
              patch.object(loop, "_release") as release):
            with self.assertRaises(TaskStopped):
                loop._activate(321, lambda: True)
            self.assertEqual(release.call_args.args[0].value, 1)
            address, = saved
            handler = loop._handlers[address]
            self.assertEqual(handler.references, 1)
            self.assertFalse(handler.done.is_set())
            callback = loop._method(ct.c_void_p(address), 3, ct.c_void_p)
            self.assertEqual(callback(address, 1), 0)
            self.assertTrue(handler.done.is_set())
            self.assertEqual(loop._drop_ref(address), 0)
            self.assertNotIn(address, loop._handlers)

    def test_existing_sta_is_not_uninitialized_on_activation_failure(self):
        ole = Mock()
        ole.CoInitializeEx.return_value = loop._RPC_E_CHANGED_MODE
        with (patch.object(loop, "_game_pid", return_value=123),
              patch.object(ct, "WinDLL", return_value=ole, create=True),
              patch.object(loop, "_activate", side_effect=OSError("unavailable"))):
            with self.assertRaisesRegex(OSError, "unavailable"), loop.ProcessLoopback(123):
                self.fail()
            ole.CoUninitialize.assert_not_called()

    def test_failed_start_releases_both_interfaces_and_balances_com(self):
        ole = Mock()
        ole.CoInitializeEx.return_value = 1  # S_FALSE still requires CoUninitialize
        events = []
        ole.CoUninitialize.side_effect = lambda: events.append("uninit")

        def bind(_obj, slot, *_args):
            def invoke(*args):
                if slot == 14:  # GetService
                    args[-1]._obj.value = 2
                if slot == 2:
                    events.append(args[0].value)
                if slot == 11:
                    events.append("stop")
                return -1 if slot == 10 else 0
            return invoke

        with (patch.object(loop, "_game_pid", return_value=123),
              patch.object(ct, "WinDLL", return_value=ole, create=True),
              patch.object(loop, "_activate", return_value=ct.c_void_p(1)),
              patch.object(loop, "_method", side_effect=bind)):
            stream = loop.ProcessLoopback(123)
            with self.assertRaisesRegex(OSError, "0xFFFFFFFF"), stream:
                self.fail()
            stream.__exit__(None, None, None)
        self.assertEqual(events, [2, 1, "uninit"])


class PacketTests(unittest.TestCase):
    def setUp(self):
        self.stream = loop.ProcessLoopback(123)
        self.stream._owner = threading.get_ident()
        self.stream._capture = ct.c_void_p(2)
        self.read = Mock()
        self.release = Mock(return_value=0)
        methods = {3: self.read, 4: self.release}
        self.enterContext(patch.object(loop, "_method", side_effect=lambda _, slot, *_args: methods[slot]))

    def test_packet_copied_and_released_before_yield(self):
        pcm = (ct.c_int16 * 4)(1, -2, 4, -8)

        def get_buffer(_, data, count, flags, position, qpc):
            if self.read.call_count > 1:
                return 0x08890001
            data._obj.value = ct.addressof(pcm)
            count._obj.value = 2
            qpc._obj.value = 123_456_789
            return 0

        def release_buffer(*_):
            ct.memset(pcm, 0, ct.sizeof(pcm))
            return 0

        self.read.side_effect = get_buffer
        self.release.side_effect = release_buffer
        with patch.object(loop.time, "perf_counter", return_value=12.35):
            stamp, samples = next(self.stream.packets())
        self.assertAlmostEqual(stamp, 12.3456789)
        self.release.assert_called_once_with(self.stream._capture, 2)
        self.assertEqual(samples.dtype, np.int16)
        np.testing.assert_array_equal(samples, [[1, -2], [4, -8]])

    def test_silent_packets_use_sample_clock_and_bounded_drain(self):
        def get_buffer(_, data, count, flags, position, qpc):
            count._obj.value = 441
            flags._obj.value = loop._SILENT | loop._TIMESTAMP_ERROR
            return 0

        self.read.side_effect = get_buffer
        with patch.object(loop.time, "perf_counter", return_value=20.0):
            packets = list(self.stream.packets())
        self.assertEqual(len(packets), loop._MAX_BATCH)
        self.assertEqual(self.release.call_count, len(packets))
        for i, (stamp, _) in enumerate(packets):
            self.assertAlmostEqual(stamp, 20.0 - (len(packets) - i) * 0.01)
        self.assertFalse(packets[0][1].any())

    def _set_packets(self, *packets):
        entries = iter(packets)

        def get_buffer(_, data, count, flags, position, qpc):
            frames, bits, stamp = next(entries, (0, 0, 0))
            count._obj.value = frames
            flags._obj.value = loop._SILENT | bits
            qpc._obj.value = stamp
            return 0 if frames else 0x08890001

        self.read.side_effect = get_buffer

    def test_backfill_to_valid_qpc_keeps_unread_packets_across_polls(self):
        self._set_packets(
            (882, loop._DISCONTINUITY | loop._TIMESTAMP_ERROR, 199_900_000),
            (441, 0, 0),
            (441, 0, 199_700_000),
            (441, loop._TIMESTAMP_ERROR, 0),
        )
        with patch.object(loop.time, "perf_counter", return_value=20.0):
            first = next(self.stream.packets())
            pending = list(self.stream.packets())
        self.assertEqual(self.read.call_count, 5)
        self.assertEqual(self.release.call_count, 4)
        stamps = [stamp for stamp, _ in [first, *pending]]
        np.testing.assert_allclose(stamps, [19.94, 19.96, 19.97, 19.98], atol=1e-8, rtol=0)

    def test_untimed_packets_use_sample_clock_across_polls(self):
        self._set_packets((441, loop._DISCONTINUITY, 0))
        with patch.object(loop.time, "perf_counter", return_value=20.0):
            first, = self.stream.packets()
        self._set_packets((441, loop._TIMESTAMP_ERROR, 0))
        with patch.object(loop.time, "perf_counter", return_value=20.016):
            second, = self.stream.packets()
        self.assertAlmostEqual(second[0] - first[0], 0.01)

    def test_repeated_and_regressing_qpc_never_rewinds_the_sample_clock(self):
        self._set_packets((441, 0, 199_500_000), (441, 0, 199_500_000), (441, 0, 199_400_000))
        with patch.object(loop.time, "perf_counter", return_value=20.0):
            stamps = [stamp for stamp, _ in self.stream.packets()]
        np.testing.assert_allclose(stamps, [19.95, 19.96, 19.97], atol=1e-8, rtol=0)

    def test_impossible_clock_does_not_return_a_partial_batch(self):
        self._set_packets((441, 0, 199_900_000), (441, loop._TIMESTAMP_ERROR, 0), (441, 0, 0))
        with patch.object(loop.time, "perf_counter", return_value=20.0):
            with self.assertRaisesRegex(OSError, "时间戳"):
                list(self.stream.packets())
        self.assertFalse(self.stream._pending)
        self.assertEqual(self.release.call_count, 3)

    def test_midstream_gap_releases_buffer_and_aborts_instead_of_splicing(self):
        self._set_packets((441, loop._DISCONTINUITY, 0), (441, loop._DISCONTINUITY, 0))
        with self.assertRaisesRegex(OSError, "不连续"):
            list(self.stream.packets())
        self.assertEqual(self.release.call_count, 2)

    def test_close_discards_partially_consumed_batch(self):
        self._set_packets((441, 0, 0), (441, 0, 0))
        packets = self.stream.packets()
        next(packets)
        self.stream.__exit__(None, None, None)
        self.assertFalse(self.stream._pending)
        self.assertEqual(list(packets), [])

    def test_empty_and_failed_reads_do_not_release_an_unavailable_packet(self):
        self.read.return_value = 0x08890001  # AUDCLNT_S_BUFFER_EMPTY
        self.assertEqual(list(self.stream.packets()), [])
        self.read.return_value = -1
        with self.assertRaises(OSError):
            next(self.stream.packets())
        self.release.assert_not_called()

    def test_missing_data_releases_the_packet_on_error(self):
        def get_buffer(_, data, count, flags, position, qpc):
            count._obj.value = 12
            return 0

        self.read.side_effect = get_buffer
        with self.assertRaises(OSError):
            next(self.stream.packets())
        self.release.assert_called_once_with(self.stream._capture, 12)

    def test_non_owner_never_calls_wasapi(self):
        self.stream._owner = -1
        with self.assertRaises(RuntimeError):
            next(self.stream.packets())
        self.read.assert_not_called()
