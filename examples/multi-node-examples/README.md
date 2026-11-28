# Multi-node examples for DCI

Three ways to run a model across several pods on DCI, each built on different platform features.

| Example | Built on | Use it when |
|---|---|---|
| [`tensor-parallel`](tensor-parallel) | `replica_size`: the platform places, starts, restarts and routes to a group of pods as one replica | One copy of the model needs more GPUs than one node has |
| [`tailnet-pd-pairs`](tailnet-pd-pairs) | Pod-to-pod networking and RDMA, plus your own tailnet: the pods of one deployment find each other and pair up for prefill/decode disaggregation | The model fits on one node, and every TCP flow between pods should go through WireGuard |
| [`pd-autoscale`](pd-autoscale) | Separate deployments in one placement group that serve together, each autoscaling on its own metric | Prefill and decode should scale independently, or run on different GPU types |

Each example serves a small public model, Qwen 2 1.5B, on two B200s, and answers within a few minutes of
`together beta jig deploy`. Deploying one, sending it requests for a few minutes and destroying it uses about 10
B200-minutes. The READMEs call deployments at DCI's endpoint,
`https://dci.aws.api.together.ai/v1/deployment-request/<name>`, which also routes by replica: requests with the
same `together-affinity-key` header go to the same replica, and `together-replica: <replica id>` pins one.

To serve your own model, put its ID in the example's `jig.toml` and your engine flags in its `engine.args`. The
platform records each deployment's command and environment, and the image's entrypoint and command, so a file
inside the image is what keeps the flags private. The weights come from a model mount or a volume, which the
platform stages onto each node.

## Weights under your own key

To keep the weights encrypted under your own AWS KMS key, put the ciphertext in a volume and mount it in place of
the model, set `ENABLE_OIDC = "true"`, `AWS_ROLE_ARN` and `AWS_REGION` in the deployment's environment, and decrypt
where each launcher marks the spot, before the engine starts. With those set, boto3 (add it to the Dockerfile)
assumes your role with the platform's OIDC token:

```python
import boto3

key = boto3.client("kms").decrypt(
    CiphertextBlob=open("/weights/data-key.enc", "rb").read(),  # the data key from kms:GenerateDataKey
    EncryptionContext={"purpose": "weights"},
)["Plaintext"]
# Decrypt the weights in /weights with key into /dev/shm/model, in parallel for a large model, and point
# --model-path in engine.args there. /dev/shm counts against the pod's memory.
```

## Traffic between pods

| | `tensor-parallel` | `tailnet-pd-pairs` | `pd-autoscale` |
|---|---|---|---|
| Requests and control | pod network | WireGuard | pod network |
| Bulk data | activations, over InfiniBand | KV cache, over InfiniBand | KV cache, over InfiniBand |

Traffic on the pod network and over InfiniBand isn't encrypted at the application or container level. Other
tenants' pods can't reach your pods. With pod-to-pod networking, your project's pods can reach each other;
without it, only the pods of a `replica_size` deployment can.

## Requirements

- B200s on an InfiniBand cluster. RDMA over RoCE needs the rail's network interface inside the pod, which DCI pods
  don't get.
- For `tailnet-pd-pairs` and `pd-autoscale`, pod-to-pod networking and RDMA, available by request. The pods of a
  `tensor-parallel` replica get both automatically.
