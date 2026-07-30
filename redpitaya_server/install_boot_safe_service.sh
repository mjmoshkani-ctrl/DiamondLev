#!/bin/sh
set -eu

echo "Stopping and disabling the old DiamondLev boot service..."
systemctl stop diamondlev-server.service 2>/dev/null || true
systemctl disable diamondlev-server.service 2>/dev/null || true

mkdir -p /opt/diamondlev/redpitaya_server
cp /root/redpitaya_server/diamondlev_server /opt/diamondlev/redpitaya_server/diamondlev_server
chmod 755 /opt/diamondlev/redpitaya_server/diamondlev_server

cp /root/redpitaya_server/diamondlev-server.service /etc/systemd/system/diamondlev-server.service
systemctl daemon-reload

echo
echo "Installed boot-safe service, but intentionally left it DISABLED."
echo "Start manually with:"
echo "  systemctl start diamondlev-server.service"
echo
echo "After manual testing, enable delayed boot startup with:"
echo "  systemctl enable diamondlev-server.service"
