#!/usr/bin/env python3
"""Runs one of three deployments that together serve prefill/decode disaggregation: the router, prefill or decode.

Prefill and decode are separate deployments, so each autoscales on its own metric and can use its own GPU type.
Each prefill and decode pod registers its address with the router as soon as its engine is healthy, and again
every few seconds in case the router restarted. When the platform stops a pod, for a rollout or a scale-down, the
pod leaves the router and its engine finishes the requests it accepted before it exits.
"""

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

PORT = 30000  # every deployment's port
BOOTSTRAP_PORT = 8998  # prefill's rendezvous for decode
REFRESH = 5  # seconds between registrations, so a restarted router soon knows every pod again
HERE = os.path.dirname(os.path.abspath(__file__))
ROLE = os.environ["PD_ROLE"]  # router | prefill | decode
ROUTER_KEY = os.environ.pop("ROUTER_KEY")  # guards the router's /workers, on the public port; the engine never sees it


def router():
    """SMG with no workers: the pods register themselves. /workers needs the key; metrics stay on loopback. A pod
    that dies without leaving is dropped after two failed health checks, 5 s apart. SMG counts a failed request
    against both the prefill and the decode pod, so one dead decode pod opens the prefill's circuit too; a 10 s
    circuit timeout keeps that from blocking every request for the default minute."""
    keys = "/tmp/router-keys"
    with open(os.open(keys, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        f.write(f"pd:workers:admin:{ROUTER_KEY}\n")
    os.execvp("smg", ["smg", "launch", "--pd-disaggregation", "--host", "0.0.0.0", "--port", str(PORT),
                      "--prometheus-host", "127.0.0.1", "--control-plane-api-keys-file", keys,
                      "--health-check-interval-secs", "5", "--health-failure-threshold", "2",
                      "--cb-timeout-duration-secs", "10",
                      "--remove-unhealthy-workers"])  # fmt: skip


def call_router(method: str, path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"{os.environ['PD_ROUTER_URL']}{path}",
        json.dumps(body).encode() if body else None,
        {"Content-Type": "application/json", "Authorization": f"Bearer {ROUTER_KEY}"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=5) as r:
        return json.loads(r.read() or b"{}")


def register(worker: dict, stopping: threading.Event):
    """Adds this pod to the router once its engine is healthy, then again every REFRESH seconds."""
    while not stopping.is_set():
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
        except Exception:
            stopping.wait(2)  # the engine is still loading
            continue
        try:
            call_router("POST", "/workers", worker)
        except urllib.error.HTTPError as e:
            if e.code != 409:  # 409: already registered, which a refresh expects
                print(f"register: {e}", flush=True)
        except Exception as e:
            print(f"register: {e}", flush=True)
        stopping.wait(REFRESH)


def leave(url: str):
    """Removes this pod from the router once another pod of its role is ready there, so a rollout doesn't take
    away the last one. On a scale-down the others are already there; in a rollout it waits for the replacement, at
    most a minute."""
    deadline = time.monotonic() + 60
    try:
        while True:
            workers = call_router("GET", "/workers")["workers"]
            peers = [w for w in workers if w["worker_type"] == ROLE and w["url"] != url and w.get("status") == "ready"]
            if peers or time.monotonic() > deadline:
                break
            time.sleep(2)
        for w in workers:
            if w["url"] == url:
                call_router("DELETE", f"/workers/{w['id']}")
    except Exception as e:
        print(f"leave: {e}", flush=True)


def main():
    if ROLE == "router":
        router()
    with open(os.path.join(HERE, "engine.args")) as f:
        args = shlex.split(f.read(), comments=True)
    args += ["--disaggregation-mode", ROLE, "--disaggregation-bootstrap-port", str(BOOTSTRAP_PORT),
             "--host", "0.0.0.0", "--port", str(PORT)]  # fmt: skip
    # Weights under your own KMS key: decrypt them here, before the engine starts (see the top-level README).
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    engine = subprocess.Popen(args)
    url = f"http://{socket.gethostbyname(socket.gethostname())}:{PORT}"
    worker = {"url": url, "worker_type": ROLE}
    if ROLE == "prefill":
        worker["bootstrap_port"] = BOOTSTRAP_PORT
    registration = threading.Thread(target=register, args=(worker, stopping), daemon=True)
    registration.start()
    while engine.poll() is None and not stopping.wait(1):
        pass
    if stopping.is_set():
        # The platform is stopping this pod, for a rollout or a scale-down. Leave the router, so it sends nothing new
        # here; then SGLang finishes every request it accepted and exits. The grace period bounds both.
        registration.join()
        leave(url)
        engine.terminate()
        engine.wait()  # SGLang ends its shutdown by killing itself, so its exit status means nothing here
        sys.exit(0)
    sys.exit(engine.wait())


if __name__ == "__main__":
    main()
