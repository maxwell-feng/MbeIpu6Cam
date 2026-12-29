#!/usr/bin/env python3
"""P0: 30fps continuous-stream baseline for mbeipu_camd.

Connects to /var/run/mbeipu_camd.sock, sends kMbeCamCmdStartStream, reads
MbeCamFrameHdr + NV12 frames for N seconds and reports fpsX10 / seq gaps /
exposure / gain / VCM / mean Y.  Read-only: does not change any settings.
"""
import argparse
import json
import socket
import statistics
import struct
import time

MAGIC = 0x4D42434D
FMAGIC = 0x4D424652
CMD = struct.Struct("<8I")          # MbeCamClientCmd
HDR = struct.Struct("<12IQ")        # MbeCamFrameHdr (12 uint32 + uint64)
SOCK = "/var/run/mbeipu_camd.sock"


def recvall(s, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = s.recv_into(view[got:], n - got)
        if r == 0:
            raise EOFError("socket closed")
        got += r
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0, help="0=Rear GC8034, 1=Front GC5035")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(a.seconds + 10.0)
    s.connect(SOCK)
    s.sendall(CMD.pack(MAGIC, 1, a.cam, a.width, a.height, 0xFFFFFFFF, 0, 0))

    t0 = time.monotonic()
    rows = []
    ymeans = []
    while time.monotonic() - t0 < a.seconds:
        b = recvall(s, HDR.size)
        (magic, cam, w, h, sy, suv, nbytes, seq, exp, gain, vcm, fpsx10, tsns) = HDR.unpack(b)
        if magic != FMAGIC or nbytes == 0 or nbytes > 1920 * 1080 * 2:
            raise SystemExit("bad frame hdr: %r" % (magic,))
        data = recvall(s, nbytes)
        rows.append(dict(t=time.monotonic() - t0, seq=seq, fpsx10=fpsx10,
                         exp=exp, gain=gain, vcm=vcm, tsns=tsns, w=w, h=h))
        # mean Y from the first plane, sparse sample (~1/256 pixels)
        if len(rows) % 10 == 1:
            yplane = data[: w * h]
            ymeans.append(sum(yplane[::256]) / max(1, len(yplane[::256])))

    try:
        s.sendall(CMD.pack(MAGIC, 2, a.cam, 0, 0, 0, 0, 0))  # StopStream
    except OSError:
        pass
    s.close()
    dur = time.monotonic() - t0
    n = len(rows)
    if n < 2:
        raise SystemExit("no frames received: %d" % n)

    seq_breaks = sum(1 for x, y in zip(rows, rows[1:]) if y["seq"] != x["seq"] + 1)
    fps10 = [r["fpsx10"] for r in rows if r["fpsx10"]]
    summ = dict(cam=a.cam, width=a.width, height=a.height, requested_s=a.seconds,
                duration_s=round(dur, 3), frames=n,
                avg_fps=round((n - 1) / (rows[-1]["t"] - rows[0]["t"]), 3),
                seq_min=min(r["seq"] for r in rows), seq_max=max(r["seq"] for r in rows),
                seq_breaks=seq_breaks,
                fpsx10_min=min(fps10) if fps10 else None,
                fpsx10_median=statistics.median(fps10) if fps10 else None,
                fpsx10_max=max(fps10) if fps10 else None,
                exp_min=min(r["exp"] for r in rows), exp_max=max(r["exp"] for r in rows),
                gain_min=min(r["gain"] for r in rows), gain_max=max(r["gain"] for r in rows),
                vcm_min=min(r["vcm"] for r in rows), vcm_max=max(r["vcm"] for r in rows),
                ymean_avg=round(sum(ymeans) / len(ymeans), 1) if ymeans else None,
                first_5=rows[:5], last_5=rows[-5:])
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(summary=summ, frames=rows), f)


if __name__ == "__main__":
    main()
