#!/usr/bin/env python3
"""Pairs the pods of one deployment into prefill/decode pairs, or serves on its own.

Every pod runs the same image: this launcher, Tailscale in userspace mode, the SMG frontend on the deployment
port, and one SGLang engine. Pods find each other on the tailnet and pair up inside a cluster; an odd pod out
serves aggregated. The two pods of a pair send their requests and the engines' control traffic to each other
through WireGuard (tailnet.py), and the KV cache over RDMA.

This file is the pairing protocol. pod.py runs the engine and SMG; tailnet.py connects the pods.
"""

import asyncio
import contextlib
import hashlib
import os
import re
import secrets
import signal
import socket
import sys
import time
from dataclasses import dataclass

import aiohttp
from aiohttp import web

from pod import (AGGREGATED, ALIAS, DECODE, OTHER, PREFILL, Engine, Frontend, exposed_listeners, log, memlock,
                 raise_memlock, rdma_ports, rdma_problem)  # fmt: skip
from tailnet import TS_PROXY_PORT, Mirrors, Tailscale, serve_tunnel

COORD_PORT = 7400  # pairing state, over the tailnet
PROBE_PORT = 7402  # same-cluster check, on the pod network
TICK = 2
LOST_AFTER = 15  # seconds without an answer before a peer counts as gone
PAIR_WAIT = int(os.environ.get("PAIR_WAIT", 120))  # seconds an unpaired pod waits for a partner before serving alone

POD = os.environ.get("POD_NAME") or socket.gethostname()
GROUP_PREFIX = f"pd-{hashlib.sha256(os.environ.get('TOGETHER_DEPLOYMENT_ID', 'pd').encode()).hexdigest()[:8]}-"
KEY = f"{POD}/{secrets.token_hex(4)}"  # a restarted container is a new peer
PROBE_NONCE = secrets.token_hex(16)
# The same for every pod of one revision. Any change to the pod spec, such as a new image or model mount, makes a
# new revision, so old and new pods never pair during a rollout; scaling keeps it.
VERSION = os.environ.get("TOGETHER_DEPLOYMENT_REVISION_ID", "")


# ---------------------------------------------------------------- pairing decisions (pure)


def plan_pairs(candidates: dict[str, str | None]) -> list[tuple[str, str]]:
    """Pairs unpaired pods, given key -> engine mode. The first key of each pair proposes.

    Prefill and decode pods that lost their partners pair first, since neither has to restart. Pods that
    serve on their own come last, so they only restart when no idle pod is left to pair with.
    """
    prefill = sorted(k for k, m in candidates.items() if m == PREFILL)
    decode = sorted(k for k, m in candidates.items() if m == DECODE)
    pairs = list(zip(prefill, decode))
    paired = {k for pair in pairs for k in pair}
    rest = sorted((k for k in candidates if k not in paired), key=lambda k: (candidates[k] == AGGREGATED, k))
    pairs += [(rest[i], rest[i + 1]) for i in range(0, len(rest) - 1, 2)]
    return [(min(a, b), max(a, b)) for a, b in pairs]


def assign_roles(a_mode: str | None, b_mode: str | None) -> tuple[str, str]:
    """Roles for a pair a < b. An engine already running as prefill or decode keeps its role (a's, if both do)."""
    if a_mode in OTHER:
        return a_mode, OTHER[a_mode]
    if b_mode in OTHER:
        return OTHER[b_mode], b_mode
    return PREFILL, DECODE


def may_restart(my_key: str, my_mode: str | None, my_ready: bool, partner: dict) -> bool:
    """Whether an engine in the wrong mode for its new role may restart now.

    One that serves on its own keeps serving until its partner is ready in its role. When both serve on
    their own, the later key restarts first.
    """
    if my_mode != AGGREGATED or not my_ready:
        return True
    if partner["mode"] == partner["role"] and partner["ready"]:
        return True
    return partner["mode"] == AGGREGATED and my_key > partner["key"]


# ---------------------------------------------------------------- the launcher


@dataclass
class Peer:
    ip: str  # tailnet IP
    state: dict  # its /state
    seen: float
    local: bool | None = None  # same cluster, by the probe
    path: str = ""  # how WireGuard reaches it


class Launcher:
    def __init__(self):
        self.ts = Tailscale(hostname=(GROUP_PREFIX + re.sub(r"[^a-z0-9-]", "-", POD.lower()))[:63].rstrip("-"))
        self.engine = Engine(self.engine_exited)
        self.frontend = Frontend()
        self.mirrors = Mirrors()
        self.peers: dict[str, Peer] = {}
        self.probed: dict[str, float] = {}  # key -> when a failed probe may be retried
        self.partner: str | None = None
        self.role: str | None = None
        self.unpaired_since = time.monotonic()
        self.disowned_since: float | None = None
        self.proposing = False
        self.transition: asyncio.Task | None = None
        self.stopping = asyncio.Event()
        self.exit_code = 0
        self.pod_ip = socket.gethostbyname(socket.gethostname())
        # A pod that can't move the KV cache never pairs: every request of its pair would fail.
        self.rdma_problem = rdma_problem()
        self.http: aiohttp.ClientSession  # to the local engine; both sessions open in run(), inside the event loop
        self.tailnet: aiohttp.ClientSession  # to peers, through tailscaled

    # -------------------------------------------------- what pods exchange

    def state(self) -> dict:
        return {
            "key": KEY, "version": VERSION, "pod_ip": self.pod_ip, "probe": PROBE_NONCE,
            "mode": self.engine.mode, "role": self.role, "partner": self.partner, "ports": sorted(self.engine.ports),
            # A stopping pod is no longer ready, so its partner stops sending requests through it at once.
            "ready": self.engine.ready and not self.stopping.is_set(), "rdma": self.rdma_problem is None,
        }  # fmt: skip

    async def handle_state(self, _request):
        return web.json_response(self.state())

    async def handle_propose(self, request):
        body = await request.json()
        # Nothing below awaits, so a tick or another proposal can't interleave between the checks and set_partner.
        sender = body["from"]
        if self.partner == sender:
            return web.json_response({"ok": True})
        peer = self.peers.get(sender)
        busy = self.partner or self.proposing or self.transition or self.rdma_problem
        if busy or self.engine.mode != body["your_mode"] or not (peer and self.pairable(peer)):
            return web.json_response({"ok": False})
        self.set_partner(sender, body["your_role"])
        return web.json_response({"ok": True})

    async def handle_probe(self, _reader, writer):
        writer.write(PROBE_NONCE.encode())
        await writer.drain()
        writer.close()

    def tunnel_target(self, port: int) -> tuple[str, int] | None:
        return (ALIAS[self.engine.mode], port) if self.engine.mode and port in self.engine.ports else None

    async def handle_debug(self, _request):
        """For operators: the peers this pod sees and how WireGuard reaches them, why it won't pair if it won't,
        its RDMA ports and locked-memory limits, and its TCP listeners off loopback."""
        peers = {k: {"local": p.local, "path": p.path, "mode": p.state["mode"]} for k, p in self.peers.items()}
        rdma = {"problem": self.rdma_problem, "memlock": memlock(), "ports": rdma_ports()}
        return web.json_response({"peers": peers, "rdma": rdma, "listeners": exposed_listeners()})

    # -------------------------------------------------- pairing

    def set_partner(self, key: str | None, role: str | None):
        if key:
            log(f"paired with {key} as {role}")
        elif self.partner:
            log(f"unpaired from {self.partner}")
            self.unpaired_since = time.monotonic()
        self.partner, self.role, self.disowned_since = key, role, None

    @staticmethod
    def pairable(peer: Peer) -> bool:
        return bool(peer.local) and peer.state["rdma"]

    async def refresh_peers(self):
        paths = await self.ts.peers(GROUP_PREFIX)

        async def fetch(ip):
            with contextlib.suppress(Exception):
                async with self.tailnet.get(f"http://{ip}:{COORD_PORT}/state") as r:
                    return ip, await r.json()
            return ip, None

        now = time.monotonic()
        for ip, state in await asyncio.gather(*map(fetch, paths)):
            if not state or state.get("key") == KEY or state.get("version") != VERSION:
                continue
            peer = self.peers.setdefault(state["key"], Peer(ip, state, now))
            peer.ip, peer.state, peer.seen, peer.path = ip, state, now, paths[ip]
        unprobed = [p for k, p in self.peers.items() if p.local is None and now >= self.probed.get(k, 0)]
        for peer, local in zip(unprobed, await asyncio.gather(*(self.same_cluster(p.state) for p in unprobed))):
            if local:
                peer.local = True
                log(f"found {peer.state['key']} in this cluster")
            else:
                self.probed[peer.state["key"]] = now + 30
        for key in [k for k, p in self.peers.items() if now - p.seen > LOST_AFTER]:
            del self.peers[key]
            self.probed.pop(key, None)

    async def same_cluster(self, state: dict) -> bool:
        """Pods of one cluster reach each other's pod IPs, and no others do. The nonce rules out a reused IP."""
        try:
            r, w = await asyncio.wait_for(asyncio.open_connection(state["pod_ip"], PROBE_PORT), 2)
            nonce = await asyncio.wait_for(r.read(64), 2)
            w.close()
            return nonce.decode() == state["probe"]
        except (OSError, asyncio.TimeoutError, UnicodeDecodeError):
            return False

    def check_partner(self):
        peer = self.peers.get(self.partner)
        if peer is None or peer.state["partner"] not in (KEY, None):  # gone, or paired with another pod
            return self.set_partner(None, None)
        if peer.state["partner"] == KEY:
            self.disowned_since = None
            return
        # It may not have heard that it is paired with us yet.
        self.disowned_since = self.disowned_since or time.monotonic()
        if time.monotonic() - self.disowned_since > LOST_AFTER:
            self.set_partner(None, None)

    async def try_pair(self):
        if self.partner or self.proposing or self.transition or self.rdma_problem:
            return
        local = {k: p for k, p in self.peers.items() if self.pairable(p)}
        # A peer that holds us as its partner accepted a proposal whose answer we never got.
        for key, peer in local.items():
            if peer.state["partner"] == KEY and peer.state["role"] in OTHER:
                return self.set_partner(key, OTHER[peer.state["role"]])
        candidates = {k: p.state["mode"] for k, p in local.items() if p.state["partner"] is None}
        candidates[KEY] = self.engine.mode
        target = next((b for a, b in plan_pairs(candidates) if a == KEY), None)
        if target is None:
            return
        self.proposing = True  # until the answer, handle_propose turns other proposals down
        try:
            peer = local[target]
            mine, theirs = assign_roles(self.engine.mode, peer.state["mode"])
            body = {"from": KEY, "your_role": theirs, "your_mode": peer.state["mode"]}
            async with self.tailnet.post(f"http://{peer.ip}:{COORD_PORT}/propose", json=body) as r:
                if (await r.json()).get("ok"):
                    self.set_partner(target, mine)
        except Exception as e:
            log(f"proposal to {target} failed: {e!r}")
        finally:
            self.proposing = False

    # -------------------------------------------------- bringing the engine, SMG and mirrors in line

    async def converge(self):
        await self.engine.refresh(self.http)
        if self.transition:
            return
        mode = self.engine.mode
        if self.partner is None:
            await self.mirrors.close()
            waited = time.monotonic() - self.unpaired_since >= PAIR_WAIT or self.rdma_problem is not None
            if mode == AGGREGATED and self.engine.ready:
                await self.frontend.ensure(AGGREGATED)
            elif mode != AGGREGATED:
                await self.frontend.stop()  # a prefill or decode engine can't serve alone
                if waited and self.partner is None:  # a proposal may have been accepted meanwhile
                    self.begin(self.switch(AGGREGATED))
            return
        partner = self.peers[self.partner].state
        if partner["partner"] != KEY:
            return  # until the partner confirms the pairing
        if mode != self.role:
            if may_restart(KEY, mode, self.engine.ready, partner):
                self.begin(self.switch(self.role))
            return
        if partner["mode"] == OTHER[self.role]:
            await self.mirrors.sync(self.peers[self.partner].ip, ALIAS[partner["mode"]], set(partner["ports"]))
        else:
            await self.mirrors.close()
        if self.engine.ready and partner["mode"] == OTHER[self.role] and partner["ready"]:
            await self.frontend.ensure("pd")
        elif self.frontend.config:
            # The partner is stopping or its engine restarted: the pair can't serve, so stop taking requests here.
            self.begin(self.frontend.stop(drain=True))

    def begin(self, coro):
        self.transition = asyncio.create_task(coro)
        self.transition.add_done_callback(self.end)

    def end(self, task: asyncio.Task):
        self.transition = None
        if not task.cancelled() and task.exception():
            self.fail(f"transition failed: {task.exception()!r}")

    async def switch(self, mode: str):
        """Restarts the engine in mode, draining SMG first if it serves."""
        if self.frontend.config:
            log(f"draining before restarting as {mode}")
            await self.frontend.stop(drain=True)
        await self.engine.stop()
        await self.engine.start(mode)

    def engine_exited(self, code: int):
        self.fail(f"engine exited with {code}")

    def fail(self, reason: str):
        """Stops the launcher with an error, so the platform restarts the container and reports it."""
        log(reason)
        self.exit_code = 1
        self.stopping.set()

    # -------------------------------------------------- main

    async def run(self):
        # Weights under your own KMS key: decrypt them here, once per pod; an engine that restarts in a new role
        # reads the decrypted copy again (see the top-level README).
        raise_memlock()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self.stopping.set)
        await self.ts.start()
        app = web.Application()
        app.add_routes([
            web.get("/state", self.handle_state), web.post("/propose", self.handle_propose),
            web.get("/debug", self.handle_debug),
        ])  # fmt: skip
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        # Tailscale delivers inbound tailnet connections to loopback, so this is reachable only over the tailnet.
        await web.TCPSite(runner, "127.0.0.1", COORD_PORT).start()
        tunnel = await serve_tunnel(self.tunnel_target)
        probe = await asyncio.start_server(self.handle_probe, "0.0.0.0", PROBE_PORT)
        if self.rdma_problem:
            log(f"serving alone, never pairing: {self.rdma_problem}")
        else:
            log(f"group {GROUP_PREFIX} version {VERSION} key {KEY}; waiting up to {PAIR_WAIT}s for a partner")
        self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5))
        self.tailnet = aiohttp.ClientSession(proxy=f"http://127.0.0.1:{TS_PROXY_PORT}", timeout=self.http.timeout)
        async with self.http, self.tailnet:
            while not self.stopping.is_set():
                if self.ts.proc.returncode is not None:
                    self.fail("tailscaled exited")
                    break
                try:
                    await self.refresh_peers()
                    if self.partner:
                        self.check_partner()
                    if not self.partner:
                        await self.try_pair()
                    await self.converge()
                except Exception as e:
                    log(f"tick failed: {e!r}")
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self.stopping.wait(), TICK)
        log("stopping")
        if self.transition:  # let a drain in progress finish
            await asyncio.gather(self.transition, return_exceptions=True)
        await self.frontend.stop(drain=True)
        # The partner saw this pod stop being ready and stopped sending requests; its in-flight ones finish here.
        await self.engine.stop()
        tunnel.close()
        probe.close()
        await runner.cleanup()
        await self.ts.stop()
        return self.exit_code


if __name__ == "__main__":
    sys.exit(asyncio.run(Launcher().run()))
