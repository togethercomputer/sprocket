"""What runs between pods: Tailscale in userspace mode, and the mirrors that carry every TCP flow of a pair over it.

Userspace mode needs no tunnel device: tailscaled delivers incoming tailnet connections to the same port on
127.0.0.1, and outgoing ones go through its local proxy. Engines don't use that proxy. Instead each pod listens on
the partner engine's loopback alias for every port the partner listens on, and tunnels each connection to the
partner's launcher, which connects to its engine.
"""

import asyncio
import contextlib
import json
import os

from pod import log, stop_process

TUNNEL_PORT = 7401  # mirrored engine ports, over the tailnet
TS_PROXY_PORT = 1055  # tailscaled's outbound proxy, on loopback
TS_DIR = "/tmp/pd-ts"
TS = ["tailscale", f"--socket={TS_DIR}/sock"]


class Tailscale:
    def __init__(self, hostname: str):
        self.hostname = hostname
        self.proc: asyncio.subprocess.Process | None = None

    async def start(self):
        os.makedirs(TS_DIR, exist_ok=True)
        logfile = open(f"{TS_DIR}/tailscaled.log", "ab")
        self.proc = await asyncio.create_subprocess_exec(
            "tailscaled", "--tun=userspace-networking", "--state=mem:", f"--statedir={TS_DIR}",
            f"--socket={TS_DIR}/sock", f"--outbound-http-proxy-listen=127.0.0.1:{TS_PROXY_PORT}",
            stdout=logfile, stderr=logfile, start_new_session=True,
        )  # fmt: skip
        key_file = f"{TS_DIR}/authkey"
        with open(os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            f.write(os.environ.pop("TS_AUTHKEY"))  # the frontend and engine never see it
        up = [*TS, "up", f"--auth-key=file:{key_file}", f"--hostname={self.hostname}", "--accept-dns=false",
              "--timeout=10s"]  # fmt: skip
        if server := os.environ.get("TS_LOGIN_SERVER"):
            up.append(f"--login-server={server}")
        for attempt in range(30):
            proc = await asyncio.create_subprocess_exec(
                *up, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
            )
            out, _ = await proc.communicate()
            if proc.returncode == 0:
                break
            if attempt == 29:
                raise RuntimeError(f"tailscale up failed: {out.decode()[-500:]}")
            await asyncio.sleep(1)
        os.remove(key_file)
        log(f"tailnet up as {self.hostname} ({(await self.run('ip', '-4')).strip()})")

    async def run(self, *args: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            *TS, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        out, _ = await proc.communicate()
        return out.decode()

    async def peers(self, prefix: str) -> dict[str, str]:
        """Tailnet IP -> WireGuard path (the peer's address when direct, else its relay) of each online peer whose
        hostname starts with prefix."""
        status = json.loads(await self.run("status", "--json") or "{}")
        return {
            p["TailscaleIPs"][0]: p.get("CurAddr") or f"relay {p.get('Relay')}"
            for p in (status.get("Peer") or {}).values()
            if p.get("HostName", "").startswith(prefix) and p.get("Online") and p.get("TailscaleIPs")
        }

    async def stop(self):
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.run("logout"), 5)  # an ephemeral node leaves the tailnet at once
        await stop_process(self.proc, 5)


async def splice(
    r1: asyncio.StreamReader, w1: asyncio.StreamWriter, r2: asyncio.StreamReader, w2: asyncio.StreamWriter
):
    async def pipe(r, w):
        try:
            while data := await r.read(1 << 16):
                w.write(data)
                await w.drain()
            if w.can_write_eof():
                w.write_eof()
        except (ConnectionError, OSError):
            w.close()  # so the other direction ends too

    try:
        await asyncio.gather(pipe(r1, w2), pipe(r2, w1))
    finally:
        for w in (w1, w2):
            w.close()


class Mirrors:
    """Listens on the partner's alias for each port its engine listens on, and tunnels to it over the tailnet."""

    def __init__(self):
        self.servers: dict[int, asyncio.Server] = {}
        self.target: tuple[str, str] | None = None  # (partner tailnet IP, partner alias)
        self.failed: set[int] = set()

    async def sync(self, ip: str, alias: str, ports: set[int]):
        if self.target != (ip, alias):
            await self.close()
            self.target = (ip, alias)
        for port in set(self.servers) - ports:
            self.servers.pop(port).close()
        for port in ports - set(self.servers) - self.failed:
            try:
                self.servers[port] = await asyncio.start_server(lambda r, w, p=port: self.forward(r, w, p), alias, port)
            except OSError as e:
                self.failed.add(port)
                log(f"cannot mirror {alias}:{port}: {e}")

    async def forward(self, reader, writer, port: int):
        """Opens a CONNECT through tailscaled's proxy to the partner's tunnel port and names the port to reach."""
        ip, _ = self.target
        w = None
        try:
            r, w = await asyncio.open_connection("127.0.0.1", TS_PROXY_PORT)
            w.write(f"CONNECT {ip}:{TUNNEL_PORT} HTTP/1.1\r\nHost: {ip}:{TUNNEL_PORT}\r\n\r\n".encode())
            status = (await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 10)).split(b"\r\n", 1)[0].decode()
            if " 200 " not in status + " ":
                raise ConnectionError(status)
        except (OSError, ConnectionError, asyncio.TimeoutError, asyncio.IncompleteReadError) as e:
            log(f"tunnel to {ip} for port {port}: {e!r}")
            for open_writer in (writer, w):
                if open_writer:
                    open_writer.close()
            return
        w.write(f"{port}\n".encode())
        await splice(reader, writer, r, w)

    async def close(self):
        for server in self.servers.values():
            server.close()
        self.servers, self.target, self.failed = {}, None, set()


async def serve_tunnel(lookup):
    """The receiving end of the partner's mirrors. lookup(port) gives the local engine address for a port the
    engine listens on, or None, so the tunnel reaches nothing else in the pod."""

    async def handle(reader, writer):
        try:
            address = lookup(int((await asyncio.wait_for(reader.readline(), 10)).strip()))
            r, w = await asyncio.open_connection(*address) if address else (None, None)
        except (ValueError, OSError, asyncio.TimeoutError):
            r = None
        if r is None:
            writer.close()
            return
        await splice(reader, writer, r, w)

    # Tailscale delivers inbound tailnet connections to loopback, so this is reachable only over the tailnet.
    return await asyncio.start_server(handle, "127.0.0.1", TUNNEL_PORT)
