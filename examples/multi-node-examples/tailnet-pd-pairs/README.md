# Prefill/decode pairs on DCI, over WireGuard

One deployment, one image, and no gang scheduling. Each pod holds the whole model. Pods find each other on a
tailnet, pair up inside a cluster, and each pair runs prefill/decode disaggregation: one pod prefills, the other
decodes, and the KV cache moves between them over RDMA. If a cluster has an odd number of pods, the one
left over serves on its own (aggregated). The two pods of a pair send each other requests and the engines'
control traffic through WireGuard, and the engine flags never leave the image.

## How it works

Every pod runs `launch.py`. It starts Tailscale in userspace mode, the SMG frontend on the deployment port, and
one SGLang engine. Then, every 2 s:

1. **Discovery.** It lists the tailnet peers of its deployment, reads each one's state over the tailnet, and
   checks which of them are in its own cluster. Pods of one cluster reach each other's pod IPs and no others
   do, so it connects to the peer's pod IP and compares a random value the peer published over the tailnet.
2. **Pairing.** Unpaired pods in a cluster sort themselves and pair off. The lower pod of each pair proposes,
   and a pod accepts only while it is idle, so no pod ends up with two partners even when pods see different
   peer lists. Roles stick: a prefill or decode pod whose partner left keeps its role and pairs with a
   newcomer, without restarting. Pods pair only within one revision of the deployment, so old and new pods
   never pair during a rollout.
3. **Waiting.** A pod with no partner waits `PAIR_WAIT` seconds, then serves on its own. A pod that can't use
   RDMA serves on its own from the start and never pairs (see Deploy).
4. **Restarting into a pair.** A pod serving on its own that gets a partner keeps serving until its partner's
   engine is ready. Then it drains, and restarts its engine in its new role. When two pods that both serve alone
   pair up, one restarts at a time.

Both pods of a pair are ready and take traffic. Each one's SMG sends every request to the prefill engine and
the decode engine, one local and one on the partner, and returns the decode engine's response. At the DCI
endpoint each pod is a replica, so requests with one `together-affinity-key` reach one pair's prefix cache.

**Draining.** SMG answers 503 on `/readiness`, keeps accepting requests for 30 s while the platform stops
routing to the pod, then waits for its in-flight requests. A pod drains before its engine restarts into a pair,
and when the platform stops it. A stopping pod reports over the tailnet that it is no longer ready, so its
partner drains too; then its engine finishes the requests it accepted from both pods, and it leaves the
tailnet. A partner that disappears without reporting is dropped after 15 s. Either way, the pod left behind
serves on its own after `PAIR_WAIT`, unless it pairs again first. SMG, then the engine, each give in-flight
requests up to 40% of the deployment's `termination_grace_period_seconds`: 2 minutes at the 300 s in `jig.toml`.

If the engine or Tailscale exits, or a restart fails, the launcher exits, so the platform restarts the
container and reports it.

### What goes where

| Flow | Path |
|---|---|
| Discovery, pairing state | Tailnet, launcher port 7400 |
| SMG → partner engine (the request) | Tailnet, launcher port 7401 |
| Prefill/decode bootstrap, SGLang control messages (ZMQ), Mooncake handshake | Tailnet, launcher port 7401 |
| KV cache | InfiniBand RDMA, not encrypted at the application or container level |
| Same-cluster check | Pod network, port 7402 (a random value, nothing else) |
| WireGuard itself | Pod network inside a cluster (UDP, direct); DERP relays between clusters |
| Client requests from the platform | Pod network, port 30000 |

The engines never use the pod IP. Each engine binds a loopback alias for its role: 127.77.0.1 for prefill,
127.77.0.2 for decode, 127.77.0.3 alone. That works without privileges because Linux treats all of 127/8 as
local. SGLang advertises that alias (`SGLANG_HOST_IP`) in everything it hands the other side. On each pod, the
launcher listens on the partner's alias for every port the partner's engine listens on, and tunnels each
connection over the tailnet to the partner's launcher, which connects to the engine locally. The two pods'
SMGs therefore have identical configs, and the tailnet only needs to allow ports 7400–7401.

## Files

| File | |
|---|---|
| `launch.py` | The pairing protocol and the loop that runs it. Start here. Python 3.10+, needs `aiohttp` (in the SGLang image). |
| `pod.py` | Inside one pod: starting and stopping the engine and SMG, and what the pod knows about its RDMA and sockets. |
| `tailnet.py` | Between pods: Tailscale, and the mirrors and tunnel that carry a pair's TCP flows. |
| `engine.args` | Your engine command and flags. Private: it's inside the image. The launcher adds `--host`, `--port`, and in a pair `--disaggregation-mode` and `--disaggregation-bootstrap-port`. |
| `frontend.args` | Extra SMG flags (`smg launch --help`), for example routing policy or an API key. |
| `Dockerfile` | `lmsysorg/sglang` (v0.5.16 or later, for `SGLANG_HOST_IP`), tini, Tailscale and SMG, and the engine's environment (`ENV`). |
| `jig.toml` | The deployment. It sets no command, so the image's runs, and the weights come from a model mount. |

## Deploy

Requirements:

- Pod-to-pod networking (for the same-cluster check, and direct WireGuard inside a cluster) and RDMA. Both are
  available by request.
- RDMA the pod can use: an active port, and either `CAP_IPC_LOCK` or a locked-memory limit of at least 1 GiB for
  Mooncake's queue pairs. The launcher checks this at start; a pod that fails it serves on its own and never
  pairs, and its `/debug` says why. Pods on RoCE clusters fail it, so keep the deployment to regions with
  InfiniBand clusters.
- A tailnet. Either:
  - **Tailscale:** give the pods a tag, allow the tag to reach itself on ports 7400–7401, and make a
    reusable, ephemeral auth key with that tag:

    ```jsonc
    "tagOwners": { "tag:dci-pd": ["autogroup:admin"] },
    "grants": [{ "src": ["tag:dci-pd"], "dst": ["tag:dci-pd"], "ip": ["tcp:7400-7401"] }]
    ```

  - **Headscale**, if you'd rather not depend on Tailscale's control plane: run it where the pods can reach it,
    set `TS_LOGIN_SERVER` to its URL, and make a reusable, ephemeral pre-auth key.

The tailnet policy is what guards each pod's loopback. In userspace mode Tailscale delivers an incoming tailnet
connection to the same port on 127.0.0.1, so a tailnet device the policy lets in can reach everything there:
the launcher's state, SMG's admin API (7403) and metrics (29000). Keep the pods' grant to 7400–7401 and to the
pods' own tag. A device you grant more, such as an admin laptop, can read two pages on port 7400. `/state` is
what pods exchange: mode, role, partner, readiness, and the ports the engine listens on. `/debug` is for you: the
peers this pod sees, whether each is in its cluster and how WireGuard reaches it, why the pod won't pair if it
won't, its RDMA ports and locked-memory limits, and its TCP listeners off loopback.

Then:

```bash
together beta jig secrets set TS_AUTHKEY "$KEY"
together beta jig deploy
together beta jig status            # Ready once the pods have paired and their engines are up
curl https://dci.aws.api.together.ai/v1/deployment-request/tailnet-pd-pairs/v1/chat/completions \
  -H "Authorization: Bearer $TOGETHER_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"/models","messages":[{"role":"user","content":"Hi"}]}'
together beta jig destroy           # when you're done
```

The example serves a small public model, Qwen 2 1.5B, on one B200 per pod. To serve yours, put its model ID in
`jig.toml` and its engine flags in `engine.args`.

### Settings (environment)

| Variable | Default | |
|---|---|---|
| `TS_AUTHKEY` | | Tailnet auth key. Set it as a secret. The launcher removes it from its environment once Tailscale has it. |
| `TS_LOGIN_SERVER` | Tailscale | Control server URL, for Headscale. |
| `PAIR_WAIT` | 120 | Seconds an unpaired pod waits for a partner before serving on its own. |

## Listening on the pod network

On a DCI pod running SGLang v0.5.16, these TCP listeners are off loopback (from `/debug`):

| Port | Process | |
|---|---|---|
| 30000 | SMG | The deployment port, for the platform. |
| 7402 | launcher | The same-cluster check. It sends a random value and closes. |
| 15000–16999 | engine | Mooncake's handshake, prefill and decode only. Mooncake always binds all interfaces. |
| random, on `::` | engine | One socket from SGLang's scheduler. |
| random | tailscaled | Tailscale's peer API. In a local test it refused connections from outside the tailnet. |

WireGuard's UDP port is the only other one. The launcher defaults `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to
`lo`, since the engine's collectives stay inside the pod; without that, SGLang's scheduler opens three more
listeners on the pod IP. Everything else is on loopback. With pod-to-pod networking, your project's pods can
reach these ports; other tenants' pods can't.

## Cold starts and load on the cluster

- **Weights load from local disk.** The model mount has the platform preload the weights onto each node from its
  cache, so pods don't download them, and `HF_HUB_OFFLINE=1` makes any Hugging Face access fail instead of every
  pod fetching the model. An engine restarted into a new role reads the same local copy again.
- **A restart into a pair costs one engine load.** For a large model that is minutes, during which that pod
  doesn't serve (see Limits).
- **A pod with no partner starts nothing for `PAIR_WAIT`.** Pods that start together pair within seconds and
  load their engines in parallel, but an odd pod out waits 120 s before it loads. Lower `PAIR_WAIT` if your pods
  usually come up one at a time.
- **The launcher's own load is small.** Every 2 s each pod runs `tailscale status` and fetches each peer's
  `/state` over the tailnet. It probes each new peer's pod IP, and retries a peer in another cluster every 30 s.
  Nothing calls the cluster's own services. Tailscale's control plane and relays are outside the cluster.

## Limits

- **Going from one pod to a pair is a gap.** A pod that serves alone keeps serving until its new partner is
  ready, but its own restart leaves the pair without capacity. With three or more pods, the others keep
  serving.
- **Scale-down breaks pairs.** The platform doesn't know about pairs, so it stops one pod of a pair. Both pods
  drain, and the other one restarts to serve alone or re-pairs, which is another engine load. In our rollouts the
  platform replaced every pod at once, so this didn't happen there.
- **The KV cache isn't encrypted at the application or container level.** WireGuard covers TCP only; encrypting
  the KV cache needs GPU-side encryption in the KV transfer.
- **Mirrors can collide.** If a port the partner's engine listens on is also bound on all interfaces locally,
  the mirror can't bind, and the launcher logs `cannot mirror`. Mooncake's listeners can't collide (the roles
  use disjoint port ranges), but other wildcard sockets can, rarely.
- **SGLang only.** The launcher relies on `SGLANG_HOST_IP` and SGLang's disaggregation flags.
- **Pods can land in several clusters.** They pair within each one, so a cluster with a single pod serves it
  alone. `placement_group` co-locates deployments with each other; it didn't keep one deployment's pods in a
  single cluster in our tests.

## Tested on DCI

SGLang v0.5.16 with small Qwen models, one B200 per pod, up to five pods, which landed in two clusters:

- Two fresh pods were serving as a pair 2.5 minutes after `together beta jig deploy`. The platform preloaded the
  weights in 16 s, the pods paired 5 s after starting, the engines read the weights from local disk in under a
  second, and SGLang's start-up took about 70 s.
- Pods paired within each cluster and never across. A pair's WireGuard ran direct over the pod network.
- Both pods of a pair answered through their own SMG, with the same output as a pod serving alone, streaming
  included.
- A fifth pod paired with a pod that was serving alone. That pod kept serving until its partner was ready, then
  drained and restarted as decode; the pair served three minutes after the newcomer paired.
- New revisions paired only with each other during rollouts. In a rollout under four streams of load, the old
  pair reported itself not ready as soon as the platform stopped it, and was gone 50 s later. Of 1,715 streams,
  1,714 completed. One, sent as the new pair took over, got no response within 5 minutes; neither pair logged an
  error, and both old engines finished with no requests left.
- The prefill step took 12.8 ms whether SMG reached the prefill engine locally or through the tunnel, so the
  WireGuard hop adds well under a millisecond there. On a model this small, disaggregation itself adds 7 ms to a
  one-token request over a pod serving alone.
