# Prefill and decode that autoscale independently on DCI

Prefill and decode run as separate deployments, so each scales on its own metric, can use its own GPU type, and
rolls out on its own. A third deployment, the router, takes client requests and sends each one to a prefill pod
and a decode pod; the KV cache moves between them over InfiniBand. All three share one image.

## How it works

`launch.py` reads `PD_ROLE` and becomes one of three things:

- **Router:** SMG in prefill/decode mode, with no workers configured. Pods add themselves through its
  `/workers` API, which needs `ROUTER_KEY` because it sits on the public port. It checks every worker every 5 s
  and drops one after two failed checks.
- **Prefill or decode:** the SGLang engine in that mode, on the deployment port. As soon as the engine is healthy
  the launcher registers the pod's address with the router, and again every 5 s in case the router restarted.
  When the platform stops the pod, for a rollout or a scale-down, the launcher waits until another pod of its
  role is ready in the router (at most a minute), removes this pod from the router, and lets SGLang finish every
  request it accepted before it exits. `termination_grace_period_seconds` bounds all of it.

Each prefill and decode deployment autoscales on an SGLang metric the platform scrapes from its pods: prefill on
waiting requests, decode on running requests. The platform's metrics store names them `sglang_num_queue_reqs` and
`sglang_num_running_reqs`; SGLang itself calls them `sglang:num_queue_reqs` and `sglang:num_running_reqs`.

Over the pod network, prefill and decode register with the router using `ROUTER_KEY`, the router sends them each
request, and they exchange bootstrap and control messages. The KV cache moves over InfiniBand. None of it is
encrypted at the application or container level; to keep the traffic between pods inside WireGuard, see
`tailnet-pd-pairs`.

## Placement: one cluster

The router, prefill and decode must share a cluster. A shared `placement_group` puts replica *i* of each
deployment in the same cluster, but replicas beyond the others' count can land in another cluster of the
region, where no router reaches them. Keep the three in a region with one cluster for your GPU type; we can tell
you which.

## Files

| File | |
|---|---|
| `launch.py` | The router, or a prefill or decode pod that registers, drains and stops cleanly. |
| `engine.args` | The engine command and flags. `--enable-metrics` serves the metrics autoscaling reads. |
| `Dockerfile` | `lmsysorg/sglang`, tini and SMG. |
| `router.toml`, `prefill.toml`, `decode.toml` | The three deployments. |

## Deploy

Requirements: pod-to-pod networking and RDMA, available by request.

```bash
KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
for d in router prefill decode; do together beta jig secrets set ROUTER_KEY "$KEY" --config $d.toml; done
together beta jig deploy --config router.toml
together beta jig status --config router.toml        # note its id
# put http://deploy-<router id>:30000 in PD_ROUTER_URL in prefill.toml and decode.toml, then:
together beta jig deploy --config prefill.toml
together beta jig deploy --config decode.toml
curl https://dci.aws.api.together.ai/v1/deployment-request/pd-router/v1/chat/completions \
  -H "Authorization: Bearer $TOGETHER_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"/models","messages":[{"role":"user","content":"Hi"}]}'
for d in decode prefill router; do together beta jig destroy --config $d.toml; done   # when you're done
```

The router answers 503 until at least one prefill and one decode pod have registered.

## Good to know

- **The router's health check is `/health`, not `/readiness`.** Pods register through the router's Service,
  which only routes to a ready pod, and `/readiness` waits for registered workers: the two would wait on each
  other forever.
- **Keep the router at one replica.** Each pod registers with whichever router replica its request reaches, so
  with more than one, no router knows every pod. A new router knows no pods until they re-register, within 5 s;
  requests in that window get 503. The DCI endpoint's affinity headers choose only among router replicas; SMG
  picks the prefill and decode pods.
- **Prefill and decode report ready once warmed up.** Their health check is SGLang's `/health`, which
  `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` answers from the engine's state, within the probe's 1 s timeout,
  rather than by generating a token. In a rollout, the platform stops an old pod only once its replacement is
  warmed up.

## Tested on DCI

SGLang v0.5.16 with Qwen 2 1.5B, one B200 per prefill and decode pod, all three deployments in one cluster. For
the test, decode scaled at 2 running requests per pod, up to two pods, and prefill stayed at one pod:

- All three deployments were ready about 2 minutes after `together beta jig deploy`.
- Under 16 concurrent streams, decode scaled from one pod to two in about 2 minutes on
  `sglang_num_running_reqs`, and the router spread requests across both decode pods.
- During that load we rolled out decode, then prefill, then the router. Of 6,389 streams, none was cut. Four
  got a 503 in the seconds after the new router started, before the pods had registered with it.
