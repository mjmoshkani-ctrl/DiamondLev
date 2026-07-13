#!/usr/bin/env bash
set -euo pipefail

STAGING_DIR="${1:-/root/diamondlev-staging}"
INSTALL_ROOT=/opt/diamondlev
RELEASES_DIR="$INSTALL_ROOT/releases"
CURRENT_LINK="$INSTALL_ROOT/current"
SERVICE_NAME=diamondlev-server.service
SERVICE_FILE=/etc/systemd/system/$SERVICE_NAME
PORT=2222
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RELEASE_DIR="$RELEASES_DIR/$STAMP"
UNIT_BACKUP="$INSTALL_ROOT/backups/$SERVICE_NAME.$STAMP"

for required in diamondlev_server.c Makefile diamondlev-server.service; do
    if [[ ! -f "$STAGING_DIR/$required" ]]; then
        echo "Missing $STAGING_DIR/$required" >&2
        exit 2
    fi
done

mkdir -p "$RELEASES_DIR" "$INSTALL_ROOT/backups"

# Build before touching the running installation.
make -C "$STAGING_DIR" clean all
test -x "$STAGING_DIR/diamondlev_server"

mkdir -p "$RELEASE_DIR"
install -m 0755 "$STAGING_DIR/diamondlev_server" "$RELEASE_DIR/diamondlev_server"
install -m 0644 "$STAGING_DIR/diamondlev_server.c" "$RELEASE_DIR/diamondlev_server.c"
install -m 0644 "$STAGING_DIR/Makefile" "$RELEASE_DIR/Makefile"

PREVIOUS_RELEASE=""
if [[ -L "$CURRENT_LINK" ]]; then
    PREVIOUS_RELEASE="$(readlink -f "$CURRENT_LINK" || true)"
fi

HAD_UNIT=0
if [[ -f "$SERVICE_FILE" ]]; then
    HAD_UNIT=1
    cp -a "$SERVICE_FILE" "$UNIT_BACKUP"
fi

WAS_ACTIVE=0
if systemctl is-active --quiet "$SERVICE_NAME"; then
    WAS_ACTIVE=1
fi

atomic_link() {
    local target="$1"
    ln -sfn "$target" "$CURRENT_LINK.next"
    mv -Tf "$CURRENT_LINK.next" "$CURRENT_LINK"
}

rollback() {
    echo "Health check failed; restoring previous DiamondLev server." >&2
    systemctl stop "$SERVICE_NAME" 2>/dev/null || true

    if [[ -n "$PREVIOUS_RELEASE" && -d "$PREVIOUS_RELEASE" ]]; then
        atomic_link "$PREVIOUS_RELEASE"
    else
        rm -f "$CURRENT_LINK"
    fi

    if [[ "$HAD_UNIT" -eq 1 ]]; then
        cp -a "$UNIT_BACKUP" "$SERVICE_FILE"
    else
        rm -f "$SERVICE_FILE"
    fi
    systemctl daemon-reload

    if [[ "$WAS_ACTIVE" -eq 1 ]]; then
        systemctl start "$SERVICE_NAME" || true
    fi
}

ping_server() {
    local reply
    reply="$(timeout 2 bash -c \
        'exec 3<>/dev/tcp/127.0.0.1/'"$PORT"'; printf "PING\n" >&3; IFS= read -r line <&3; printf "%s" "$line"' \
        2>/dev/null || true)"
    [[ "$reply" == "PONG" ]]
}

systemctl stop "$SERVICE_NAME" 2>/dev/null || true
atomic_link "$RELEASE_DIR"
install -m 0644 "$STAGING_DIR/diamondlev-server.service" "$SERVICE_FILE"
systemctl daemon-reload

if ! systemctl start "$SERVICE_NAME"; then
    rollback
    exit 1
fi

healthy=0
for _ in $(seq 1 15); do
    if ping_server; then
        healthy=1
        break
    fi
    sleep 1
done

if [[ "$healthy" -ne 1 ]]; then
    journalctl -u "$SERVICE_NAME" -n 30 --no-pager || true
    rollback
    exit 1
fi

systemctl enable "$SERVICE_NAME"
echo "Installed $RELEASE_DIR"
echo "Health check: PONG on 127.0.0.1:$PORT"
echo "Network and stock Red Pitaya services were not modified."
