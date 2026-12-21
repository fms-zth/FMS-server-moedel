ARG BASE
FROM ${BASE}
COPY --chmod=0555 serve.py /opt/fms/serve.py
COPY --chmod=0444 ds-c54.json /opt/fms/ds-c54.json
ENV PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
WORKDIR /opt/fms
ENTRYPOINT ["python3", "-B", "/opt/fms/serve.py"]
