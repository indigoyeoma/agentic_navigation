#!/usr/bin/env bash
# Stops the navigation core and Track Fly's nodes (both user services of this project; nothing else).
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bash "$here/stop_nav.sh" || true
if systemctl --user is-active --quiet agentic-nav-spine; then
    systemctl --user stop agentic-nav-spine && echo "agentic-nav-spine stopped"
else
    echo "agentic-nav-spine was not running"
fi
