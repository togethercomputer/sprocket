# One image for every pod: launcher, Tailscale, the SMG frontend and SGLang, following jig's Dockerfile template.
FROM lmsysorg/sglang:v0.5.16@sha256:7b6a35df9839fd593a94a1eaee82d7777f472225d9f3ad1f8a2e0cb2bd1785d0
# Tini runs as PID 1: it passes the platform's SIGTERM on to the launcher and reaps orphaned processes.
COPY --from=krallin/ubuntu-tini@sha256:fe681211bc1e1c55caa631a379189d728b0239a2bb580ed1c59f513dd2c28f05 \
     /usr/local/bin/tini /tini
COPY --from=tailscale/tailscale:v1.104.7@sha256:72c1e19e0aedca96b8533bbb0b4368564410ff20b17e53b804eb6c1f04a31be4 \
     /usr/local/bin/tailscale /usr/local/bin/tailscaled /usr/local/bin/
RUN pip install --no-cache-dir smg==1.15.0
# The engine's environment. No nvidia-peermem on the hosts: Mooncake registers GPU memory as dma-buf. The weights
# come from the model mount, so nothing should reach Hugging Face; offline mode makes an attempt fail fast. /health
# answers from the engine's state instead of generating a token, so SMG's and the launcher's checks are fast.
ENV WITH_NVIDIA_PEERMEM=0 HF_HUB_OFFLINE=1 SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
COPY launch.py pod.py tailnet.py engine.args frontend.args /opt/pd/
ENTRYPOINT ["/tini", "--"]
CMD ["python3", "/opt/pd/launch.py"]
