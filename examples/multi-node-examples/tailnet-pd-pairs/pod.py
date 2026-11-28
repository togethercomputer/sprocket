"""What runs inside one pod: the SGLang engine and the SMG frontend, and what the pod can tell about itself."""

import asyncio
import contextlib
import os
import re
import resource
import shlex
import signal
import socket
import time

import aiohttp

PREFILL, DECODE, AGGREGATED = "prefill", "decode", "aggregated"
OTHER = {PREFILL: DECODE, DECODE: PREFILL}
# Each engine binds the loopback alias of its mode. Linux routes all of 127/8 to lo, so binding one needs no
# privileges, and the two pods of a pair never use the same alias, so a mirror never collides with the local engine.
ALIAS = {PREFILL: "127.77.0.1", DECODE: "127.77.0.2", AGGREGATED: "127.77.0.3"}
# Mooncake binds its handshake listener on all interfaces, so the two roles draw its port from disjoint ranges.
MOONCAKE_PORTS = {PREFILL: (15000, 15999), DECODE: (16000, 16999)}
API_PORT = 30000  # the deployment's port, served by SMG
ENGINE_PORT = 30001
BOOTSTRAP_PORT = 8998
ADMIN_PORT = 7403  # SMG control plane, loopback only
MIN_MEMLOCK = 1 << 30  # bytes; queue pairs failed with 8 MiB and worked unlimited

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_ARGS = os.path.join(HERE, "engine.args")
FRONTEND_ARGS = os.path.join(HERE, "frontend.args")
# Seconds in-flight requests get when SMG or an engine stops. Stopping a pod drains SMG, then the engine, within the
# deployment's termination grace period, which the platform passes in; each drain gets 40% of it, and the rest is
# for leaving the tailnet. A restart into a pair drains the same way.
DRAIN = int(os.environ.get("TERMINATION_GRACE_PERIOD_SECONDS", 300)) * 2 // 5
# The platform stops routing to a pod within 30 s of its readiness failing (3 probes, 10 s apart), so a draining
# SMG keeps accepting requests that long before it closes its port.
SETTLE = 30


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S"), "[pd]", *parts, flush=True)


def read_args(path: str) -> list[str]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return shlex.split(f.read(), comments=True)


async def stop_process(proc: asyncio.subprocess.Process | None, timeout: float):
    """SIGTERM to the process, which lets SGLang and SMG drain; after timeout, SIGKILL to its whole session."""
    if proc is None or proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout)
    except asyncio.TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()


class Engine:
    """The SGLang engine, in one mode at a time. Its unexpected exit ends the launcher, so the platform sees it."""

    def __init__(self, on_exit):
        self.mode: str | None = None
        self.proc: asyncio.subprocess.Process | None = None
        self.ready = False
        self.ports: set[int] = set()  # what it listens on, for the partner to mirror
        self.on_exit = on_exit

    async def start(self, mode: str):
        args = [*read_args(ENGINE_ARGS), "--host", ALIAS[mode], "--port", str(ENGINE_PORT)]
        # SGLang advertises SGLANG_HOST_IP to the other side, so the partner reaches this engine through its mirror.
        env = {**os.environ, "SGLANG_HOST_IP": ALIAS[mode]}
        if mode in MOONCAKE_PORTS:
            args += ["--disaggregation-mode", mode, "--disaggregation-bootstrap-port", str(BOOTSTRAP_PORT)]
            low, high = MOONCAKE_PORTS[mode]
            env.update(MC_MIN_RPC_PORT=str(low), MC_MAX_RPC_PORT=str(high))
        # The engine's own collectives never leave the pod, so their bootstrap sockets stay off the pod network.
        for name in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"):
            env.setdefault(name, "lo")
        log(f"engine starting as {mode}")
        self.mode, self.ready, self.ports = mode, False, set()
        self.proc = await asyncio.create_subprocess_exec(*args, env=env, start_new_session=True)
        asyncio.create_task(self.watch(self.proc))

    async def watch(self, proc):
        code = await proc.wait()
        if proc is self.proc:
            self.on_exit(code)

    async def stop(self):
        """SGLang finishes the requests it accepted, the partner's included, then exits. It keeps its mode and ports
        meanwhile, so the partner's mirrors stay up for those requests."""
        proc, self.proc, self.ready = self.proc, None, False
        await stop_process(proc, DRAIN)
        self.mode, self.ports = None, set()

    async def refresh(self, http: aiohttp.ClientSession):
        if self.proc is None:
            return
        if not self.ready:
            with contextlib.suppress(Exception):
                async with http.get(f"http://{ALIAS[self.mode]}:{ENGINE_PORT}/health") as r:
                    if r.status == 200:
                        self.ready = True
                        log(f"engine ready as {self.mode}")
        if self.ready:
            self.ports = listening_ports(self.proc.pid, ALIAS[self.mode])


class Frontend:
    """SMG on the deployment's port. Its /readiness is the platform's health check."""

    def __init__(self):
        self.proc: asyncio.subprocess.Process | None = None
        self.config: str | None = None

    async def ensure(self, config: str):
        if self.config == config and self.proc and self.proc.returncode is None:
            return
        await self.stop()
        url = f"http://{{}}:{ENGINE_PORT}"
        if config == AGGREGATED:
            workers = ["--worker-urls", url.format(ALIAS[AGGREGATED])]
        else:
            # Identical on both pods of a pair: the bootstrap host SMG hands the decode engine is the prefill
            # URL's host, which is the prefill engine on its own pod and a mirror of it on the other.
            workers = ["--pd-disaggregation", "--prefill", url.format(ALIAS[PREFILL]), str(BOOTSTRAP_PORT),
                       "--decode", url.format(ALIAS[DECODE])]  # fmt: skip
        # Only the deployment port is off loopback: the control plane and metrics stay inside the pod.
        args = ["smg", "launch", "--host", "0.0.0.0", "--port", str(API_PORT), "--admin-host", "127.0.0.1",
                "--admin-port", str(ADMIN_PORT), "--prometheus-host", "127.0.0.1",
                "--shutdown-grace-period-secs", str(DRAIN), "--shutdown-settle-secs", str(SETTLE),
                *workers, *read_args(FRONTEND_ARGS)]  # fmt: skip
        log(f"frontend starting ({config})")
        self.config = config
        self.proc = await asyncio.create_subprocess_exec(*args, start_new_session=True)

    async def stop(self, drain: bool = False):
        """Stops SMG. On SIGTERM it fails /readiness, so the platform stops routing here, keeps accepting for SETTLE
        seconds, and exits once its in-flight requests finish. Without drain, for a pair that can't serve anyway,
        it gets 5 s."""
        if self.proc and self.proc.returncode is None:
            log("frontend draining" if drain else "frontend stopping")
        proc, self.proc, self.config = self.proc, None, None
        await stop_process(proc, DRAIN + 10 if drain else 5)


# ---------------------------------------------------------------- what the pod can tell about itself


def socket_owners() -> dict[str, tuple[int, str]]:
    """Socket inode -> (session ID, command name) of the process holding it."""
    owners = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/stat") as f:
                stat = f.read()
            session, comm = int(stat.rsplit(")", 1)[1].split()[3]), stat.split("(", 1)[1].rsplit(")", 1)[0]
            for fd in os.listdir(f"/proc/{pid}/fd"):
                target = os.readlink(f"/proc/{pid}/fd/{fd}")
                if target.startswith("socket:["):
                    owners[target[8:-1]] = (session, comm)
        except (OSError, IndexError, ValueError):
            continue
    return owners


def tcp_listeners() -> list[tuple[str, int, str]]:
    """(address, port, socket inode) of every TCP socket in LISTEN; IPv6 addresses as raw hex, "::" for any."""
    listeners = []
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        with contextlib.suppress(OSError), open(table) as f:
            for line in f.readlines()[1:]:
                fields = line.split()
                address, port = fields[1].split(":")
                if fields[3] != "0A":
                    continue
                if len(address) == 8:
                    address = socket.inet_ntoa(bytes.fromhex(address)[::-1])
                elif set(address) == {"0"}:
                    address = "::"
                listeners.append((address, int(port, 16), fields[9]))
    return listeners


def listening_ports(session_id: int, address: str) -> set[int]:
    """TCP ports in LISTEN owned by processes of a session, bound to address or to all interfaces."""
    owners = socket_owners()
    return {
        port
        for bound, port, inode in tcp_listeners()
        if owners.get(inode, (None,))[0] == session_id and bound in (address, "0.0.0.0", "::")
    }


def exposed_listeners() -> list[str]:
    """Every TCP listener not confined to loopback, with its process: what the pod network can reach."""
    owners = socket_owners()
    return sorted(
        f"{bound}:{port} {owners.get(inode, (0, '?'))[1]}"
        for bound, port, inode in tcp_listeners()
        if not bound.startswith("127.") and bound != "00000000000000000000000001000000"  # ::1
    )


def rdma_ports() -> list[dict]:
    """The pod's RDMA ports from sysfs: device, port, link layer (InfiniBand or Ethernet for RoCE) and state."""
    ports = []
    root = "/sys/class/infiniband"
    for device in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        for port in sorted(os.listdir(f"{root}/{device}/ports")):
            info = {"device": device, "port": port}
            for field in ("link_layer", "state", "rate"):
                with contextlib.suppress(OSError), open(f"{root}/{device}/ports/{port}/{field}") as f:
                    info[field] = f.read().strip()
            ports.append(info)
    return ports


def memlock() -> dict:
    """Locked-memory limits and CAP_IPC_LOCK. RDMA queue pairs need locked memory, and a low limit fails them with
    ENOMEM."""
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    with open("/proc/self/status") as f:
        caps = int(re.search(r"^CapEff:\s+(\w+)$", f.read(), re.M).group(1), 16)
    unlimited = resource.RLIM_INFINITY
    return {
        "soft": "unlimited" if soft == unlimited else soft,
        "hard": "unlimited" if hard == unlimited else hard,
        "cap_ipc_lock": bool(caps >> 14 & 1),
    }


def rdma_problem() -> str | None:
    """Why this pod can't move a KV cache over RDMA, or None if it can."""
    if not any(p.get("state", "").endswith("ACTIVE") for p in rdma_ports()):
        return "no active RDMA port"
    lock = memlock()
    if not lock["cap_ipc_lock"] and lock["hard"] != "unlimited" and lock["hard"] < MIN_MEMLOCK:
        return f"locked memory is limited to {lock['hard']} bytes without CAP_IPC_LOCK, too little for RDMA queue pairs"
    return None


def raise_memlock():
    """The engine inherits this. Mooncake's queue pairs need locked memory, and only the soft limit is ours to raise."""
    _, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
