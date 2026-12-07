# Separate CPU verifier skeleton. No candidate code or solution is baked in.
# A trusted measurement/collection channel is still required before acceptance.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
COPY . /tests
RUN python -m pip install --require-hashes --no-deps --index-url https://pypi.org/simple \
    -r /tests/scorer-requirements.lock
RUN python -I /tests/fetch_verifier_tokenizer.py
RUN cd /tests && python check_reward_scorer.py
RUN chown -R root:root /tests && chmod -R go-rwx /tests
WORKDIR /app
