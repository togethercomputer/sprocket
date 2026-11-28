# One model across several pods on DCI (replica_size)

When one copy of a model needs more GPUs than one node has, set `replica_size`: each replica becomes a group of
pods that the platform places, starts, restarts and routes to as one unit. This example runs Qwen 2 1.5B with
tensor parallelism across two pods, one B200 each. A larger model spreads across 8-GPU nodes the same way.

## What the platform does

- **Placement:** all pods of a replica land in one cluster with InfiniBand, on separate nodes. `min_replicas` and
  `max_replicas` count whole replicas.
- **Network:** every pod gets RDMA, and the pods of the deployment can reach each other over the pod network.
- **Names:** rank `k` of a replica is the pod `<replica>-<k>`, and rank 0 answers at `<replica>-0.<replica>` before
  any pod is ready, so the ranks find each other without a rendezvous service.
- **Failures:** if any pod of a replica crashes, or can't be scheduled for 10 minutes, the whole replica restarts
  together. SGLang's watchdog crashes a rank whose step stalls for 5 minutes (`--watchdog-timeout`).
- **Rollouts:** whole replicas are replaced one at a time, while the others serve. With one replica, the old one
  stops before the new one starts, so nothing serves until the new one is ready.
- **Traffic:** requests go only to rank 0, and only while every pod of its replica is ready.

## What the launcher does

`launch.py` reads its rank from its hostname and becomes its rank of the engine, pointing it at rank 0. Every
rank answers the readiness probe on the deployment port with SGLang's `/health`: the other ranks once they have
loaded, rank 0 once the model is warmed up. Rank 0 also serves the API there, and its `/health` fails while the
replica is stopping, so the platform routes nothing new to it.

When the platform stops a replica, every pod gets SIGTERM. Rank 0 finishes its in-flight requests, which need
every rank, then stops the other ranks; they ignore the signal. `termination_grace_period_seconds` bounds how
long that takes.

Rank 0 sends the other ranks each step's requests over the pod network, and the ranks exchange activations over
InfiniBand. Neither is encrypted at the application or container level; to keep traffic between pods inside
WireGuard, see `tailnet-pd-pairs`.

## Files

| File | |
|---|---|
| `launch.py` | Becomes this pod's rank of the engine. |
| `engine.args` | The engine command and flags. `--nnodes` must equal `replica_size`. The launcher adds `--node-rank`, `--dist-init-addr`, `--host` and `--port`. |
| `Dockerfile` | `lmsysorg/sglang`, tini and the launcher. `NCCL_NET=IB` makes NCCL fail rather than fall back to TCP. |
| `jig.toml` | The deployment: `replica_size = 2`, one B200 per pod, the grace period, and the model mount. |

## Deploy

Requirements: together CLI 3.4.0 or later.

```bash
together beta jig deploy
together beta jig status            # Ready once every pod of the replica is
curl https://dci.aws.api.together.ai/v1/deployment-request/tensor-parallel/v1/chat/completions \
  -H "Authorization: Bearer $TOGETHER_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"/models","messages":[{"role":"user","content":"Hi"}]}'
together beta jig destroy           # when you're done
```

To serve your model, put its model ID in `jig.toml`, set `gpu_count` to the GPUs per pod, and put its parallel
layout in `engine.args`, with `--nnodes` equal to `replica_size`.

## Good to know

- `replica_size` can't change after the deployment is created; create a new deployment instead.
- One replica bills as `replica_size` pods.
- In the API, each replica appears once in `replica_events`, Running only when every pod is.

## Tested on DCI

SGLang v0.5.16 with Qwen 2 1.5B, tensor parallelism across two B200 pods of one replica:

- Ready 3 minutes after `together beta jig deploy` (the platform preloaded the weights in 4 s, and each rank
  loaded its half in under a second), and 16-token completions in about 0.5 s.
- A rollout under four streams of load cut none of them. Rank 0 finished its four in-flight requests in 6 s, and
  both ranks had exited 9 s after SIGTERM. With one replica, requests got 503 for the 100 s until the new replica
  was ready.
