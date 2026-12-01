ARG AGENT_IMAGE=ghcr.io/wseaton/snapshotd/snapshot-agent@sha256:c26d4d4c158ed1c47c4a6bef6a6fd67bae57bb25a52064902c7ebaa0f3884be3

FROM ${AGENT_IMAGE} AS src

FROM busybox:1.37
COPY --from=src /snapshot-binaries /snapshot-binaries
