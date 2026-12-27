"""Identify the local owner of a failed IPv4 UDP bind on Windows."""

from __future__ import annotations

import ctypes
import ntpath
import socket
import struct
import sys


def _udp_pids(local, port):
    # GetExtendedUdpTable(AF_INET, UDP_TABLE_OWNER_PID). Addresses are four
    # network-order bytes, ports occupy the low word of a DWORD in network order.
    get_table = ctypes.WinDLL("iphlpapi").GetExtendedUdpTable
    dword = ctypes.c_uint32
    get_table.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(dword),
        ctypes.c_int,
        dword,
        ctypes.c_int,
        dword,
    )
    get_table.restype = dword
    length = dword()
    data = None
    for _ in range(3):
        result = get_table(data, ctypes.byref(length), False, socket.AF_INET, 1, 0)
        if result == 122:  # ERROR_INSUFFICIENT_BUFFER, including a changing table
            data = ctypes.create_string_buffer(length.value)
            continue
        if result or data is None:
            return set()
        count = struct.unpack_from("=I", data)[0]
        addresses = {socket.inet_aton(local), bytes(4)}
        row = struct.Struct("=4sII")
        pids = set()
        for i in range(count):
            addr, raw_port, pid = row.unpack_from(data, 4 + i * row.size)
            if addr in addresses and socket.ntohs(raw_port & 0xFFFF) == port:
                pids.add(pid)
        return pids
    return set()


def _process_name(pid):
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    query = kernel.QueryFullProcessImageNameW
    query.argtypes = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_wchar_p,
        ctypes.POINTER(ctypes.c_uint32),
    )
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        size = ctypes.c_uint32(32768)
        path = ctypes.create_unicode_buffer(size.value)
        if query(handle, 0, path, ctypes.byref(size)):
            return ntpath.basename(path.value)
    finally:
        kernel.CloseHandle(handle)
    return ""


def port_owner(local, port):
    """Best effort only. Never assume that access denied means a port conflict."""
    if sys.platform != "win32":
        return ""
    try:
        pids = _udp_pids(local, port)
        if not pids:
            return ""
        pid = min(pids)
        name = _process_name(pid)
        owner = f"{name} (PID {pid})" if name else f"PID {pid}"
        return owner if len(pids) == 1 else f"{owner} ほか{len(pids) - 1}件"
    except (OSError, AttributeError, struct.error):
        return ""
