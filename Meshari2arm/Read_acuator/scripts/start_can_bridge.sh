#!/usr/bin/env bash
# Turns the NUCLEO-L432KC (STM32_CAN_Bridge firmware) into the SocketCAN interface can0 at 1 Mbit/s.
#   Read_acuator/scripts/start_can_bridge.sh [/dev/ttyACM0] [can0] [921600]
# Needs can-utils (sudo apt install can-utils) and sudo. Stop with: sudo pkill slcand
set -euo pipefail
TTY="${1:-/dev/ttyACM0}"
IFACE="${2:-can0}"
BAUD="${3:-921600}"

command -v slcand >/dev/null || { echo "slcand not found: sudo apt install can-utils"; exit 1; }
[ -e "$TTY" ] || { echo "$TTY not found - is the Nucleo plugged in? (ls /dev/ttyACM*)"; exit 1; }

if ip link show "$IFACE" >/dev/null 2>&1; then
  echo "$IFACE already exists - restarting it"
  sudo ip link set "$IFACE" down || true
  sudo pkill -f "slcand.*$IFACE" || true
  sleep 0.5
fi
sudo slcand -o -c -s8 -S "$BAUD" "$TTY" "$IFACE"     # -s8 = 1 Mbit/s CAN (RobStride), -S = serial baud
sleep 0.5
sudo ip link set "$IFACE" up
ip -details link show "$IFACE" | head -3
echo "ready: candump $IFACE   /   ros2 launch read_acuator read_actuators.launch.py"
