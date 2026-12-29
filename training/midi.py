"""Minimal MIDI reader: returns [(start_seconds, end_seconds, note)] using only the standard library."""
import struct

def notes(path):
    d = open(path, "rb").read()
    assert d[:4] == b"MThd"
    _, _, division = struct.unpack(">HHH", d[8:14])
    assert division < 0x8000
    pos, events = 14, []
    while pos + 8 <= len(d):
        kind, size = d[pos:pos + 4], struct.unpack(">I", d[pos + 4:pos + 8])[0]
        i, end, tick, status = pos + 8, pos + 8 + size, 0, 0
        pos = end
        if kind != b"MTrk":
            continue
        def number():
            nonlocal i
            v = 0
            while True:
                b = d[i]; i += 1
                v = v << 7 | b & 0x7F
                if b < 0x80:
                    return v
        while i < end:
            tick += number()
            if d[i] >= 0x80:
                status = d[i]; i += 1
            if status == 0xFF:
                meta = d[i]; i += 1
                n = number()
                if meta == 0x51:
                    events.append((tick, 0, int.from_bytes(d[i:i + 3], "big"), 0))
                i += n
            elif status in (0xF0, 0xF7):
                i += number()
            elif status & 0xF0 in (0xC0, 0xD0):
                i += 1
            else:
                a, b = d[i], d[i + 1]; i += 2
                if status & 0xF0 == 0x90 and b:
                    events.append((tick, 2, a, status & 15))
                elif status & 0xF0 in (0x80, 0x90):
                    events.append((tick, 1, a, status & 15))
    events.sort()
    out, on, tempo, last, now = [], {}, 500000, 0, 0.0
    for tick, what, value, channel in events:
        now += (tick - last) * tempo / 1e6 / division
        last = tick
        if what == 0:
            tempo = value
        elif what == 2:
            on[(channel, value)] = now
        elif (channel, value) in on:
            out.append((on.pop((channel, value)), now, value))
    return sorted(out)
