# One image for the router, prefill and decode, following jig's Dockerfile template.
FROM lmsysorg/sglang:v0.5.16@sha256:7b6a35df9839fd593a94a1eaee82d7777f472225d9f3ad1f8a2e0cb2bd1785d0
# Tini runs as PID 1: it passes the platform's SIGTERM on to the launcher and reaps orphaned processes.
COPY --from=krallin/ubuntu-tini@sha256:fe681211bc1e1c55caa631a379189d728b0239a2bb580ed1c59f513dd2c28f05 \
     /usr/local/bin/tini /tini
RUN pip install --no-cache-dir smg==1.15.0
# No nvidia-peermem on the hosts: Mooncake registers GPU memory as dma-buf. The weights come from the model mount,
# so offline mode makes any Hugging Face access fail fast. The engine's collectives stay inside the pod. /health
# answers from the engine's state instead of generating a token: fast for the probe and the router's checks.
ENV WITH_NVIDIA_PEERMEM=0 HF_HUB_OFFLINE=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo \
    SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
COPY launch.py engine.args /opt/pd/
ENTRYPOINT ["/tini", "--"]
CMD ["python3", "/opt/pd/launch.py"]
