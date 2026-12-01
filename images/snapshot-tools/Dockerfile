ARG AGENT_IMAGE=ghcr.io/wseaton/snapshotd/snapshot-agent@sha256:c26d4d4c158ed1c47c4a6bef6a6fd67bae57bb25a52064902c7ebaa0f3884be3

FROM ${AGENT_IMAGE} AS agent

# Build CRIU on AlmaLinux 9 (glibc 2.34) so the binary and its bundled shared
# libraries run inside both RHEL/UBI 9 (glibc 2.34) and Ubuntu 22.04+/Fedora
# workload pods.
FROM almalinux:9 AS criu
RUN dnf install -y dnf-plugins-core epel-release \
    && dnf config-manager --set-enabled crb \
    && dnf install -y --setopt=install_weak_deps=False \
        gcc make pkgconf-pkg-config git-core binutils \
        libbsd-devel libcap-devel libnet-devel libnl3-devel \
        protobuf-c-devel protobuf-devel protobuf-compiler \
        gnutls-devel nftables-devel libuuid-devel libselinux-devel \
        python3 perl \
    && dnf clean all
COPY upstream.tsv /src/upstream.tsv
COPY patches/criu /src/patches/criu
RUN set -eux; \
    git init -q /src/criu; cd /src/criu; \
    git fetch -q --depth 1 $(awk '$1 == "criu" { print $2, $3 }' /src/upstream.tsv); \
    git checkout -q FETCH_HEAD; \
    git apply /src/patches/criu/*.patch; \
    make -j"$(nproc)" criu; \
    ldd criu/criu | grep -q libselinux; \
    mkdir -p /out/lib; \
    cp criu/criu /out/criu; \
    ldd criu/criu | awk '/=> \// { print $3 }' | sort -u | while read -r lib; do \
        base=$(basename "$lib"); \
        case "$base" in \
            libc.so.*|libm.so.*|libpthread.so.*|libdl.so.*|librt.so.*|libresolv.so.*|ld-linux*) ;; \
            *) cp -L "$lib" "/out/lib/$base" ;; \
        esac; \
    done; \
    for f in /out/criu /out/lib/*.so*; do \
        max=$(objdump -T "$f" 2>/dev/null | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1 || true); \
        if [ -n "$max" ] && [ "$(printf '%s\n' "$max" GLIBC_2.34 | sort -V | tail -1)" != "GLIBC_2.34" ]; then \
            echo "ERROR: $f requires $max (> GLIBC_2.34)" >&2; exit 1; \
        fi; \
    done

FROM busybox:1.37
COPY --from=agent /snapshot-binaries /snapshot-binaries
RUN rm -rf /snapshot-binaries/criu /snapshot-binaries/lib /snapshot-binaries/libc
COPY --from=criu /out/criu /snapshot-binaries/criu
COPY --from=criu /out/lib /snapshot-binaries/lib
