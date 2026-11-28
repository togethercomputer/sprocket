#!/usr/bin/env python3
"""Runs one rank of a model that spans several pods.

With replica_size = N, the platform starts each replica as N pods named <replica>-0 to <replica>-(N-1) in one
cluster, restarts all of them if one fails, and routes requests only to rank 0, once every pod is ready. Each pod
runs this launcher, which becomes its rank of the engine.
"""

import os
import shlex
import signal
import socket

API_PORT = 30000  # the deployment's port: rank 0 serves the API there, and every rank its /health
DIST_PORT = 20000  # rank 0's rendezvous for the engine's process group
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    replica, rank = socket.gethostname().rsplit("-", 1)
    # Rank 0's name resolves before any pod is ready, so the ranks need no rendezvous service of their own.
    leader = f"{replica}-0.{replica}"
    with open(os.path.join(HERE, "engine.args")) as f:
        args = shlex.split(f.read(), comments=True)
    args += ["--node-rank", rank, "--dist-init-addr", f"{leader}:{DIST_PORT}"]
    args += ["--host", "0.0.0.0", "--port", str(API_PORT)]
    if rank != "0":
        # When the platform stops a replica, every pod gets SIGTERM. Rank 0 finishes its requests, which need every
        # rank, then stops the others itself, so they ignore it. An ignored signal stays ignored across exec.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # Weights under your own KMS key: decrypt them here, before the engine starts (see the top-level README).
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
