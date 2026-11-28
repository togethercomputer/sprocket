# One image for every rank, following jig's Dockerfile template.
FROM lmsysorg/sglang:v0.5.16@sha256:7b6a35df9839fd593a94a1eaee82d7777f472225d9f3ad1f8a2e0cb2bd1785d0
# Tini runs as PID 1: it passes the platform's SIGTERM on to the engine and reaps orphaned processes.
COPY --from=krallin/ubuntu-tini@sha256:fe681211bc1e1c55caa631a379189d728b0239a2bb580ed1c59f513dd2c28f05 \
     /usr/local/bin/tini /tini
# The weights come from the model mount, so nothing should reach Hugging Face; offline mode makes an attempt fail
# fast. NCCL_NET=IB makes NCCL fail rather than fall back to TCP. Over the pod network (Gloo), the ranks bootstrap
# and rank 0 hands the others each step's requests.
# /health answers from the engine's state instead of generating a token, so it fits the probe's 1 s timeout.
ENV HF_HUB_OFFLINE=1 NCCL_NET=IB NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0 \
    SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
COPY launch.py engine.args /opt/tensor-parallel/
ENTRYPOINT ["/tini", "--"]
CMD ["python3", "/opt/tensor-parallel/launch.py"]
