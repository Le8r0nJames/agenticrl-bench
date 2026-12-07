# Agent visibility policy (image acceptance pending)

Agent input is instruction.md plus the final candidate image filesystem.
Do not mount the task repository, build context, Docker socket, builder cache,
solution directory, tests or maintainer reports into the agent container.
PUBLIC-STATUS.md is maintainer documentation, not a required agent artifact.

The final image uses an explicit COPY allowlist. Asset download uses asset-pins.json,
not provenance.json. Historical PR/source comparison identities remain available
to maintainers in provenance.json and solution/, never in /opt/benchmark.
AReaL and mbridge are exported from fixed commits in a separate build stage;
only source archives, not .git databases or remotes, enter the final stage.
Do not publish intermediate builder stages as agent images.

Static tests check instruction text, local COPY inputs, context allowlist and
stage separation. Actual image inspection is still required after building:
inspect /app, /opt/benchmark, environment variables, installed metadata and image
history for leaked comparison identifiers or reference artifacts. Source code
and dependency pins themselves can fingerprint a public project; this policy
does not claim to prevent all prior knowledge or external benchmark contamination.
The runtime must enforce the declared no-network policy.
