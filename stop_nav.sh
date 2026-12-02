#!/usr/bin/env bash
# Stops the navigation stack (a running mission is aborted and its summary written first).
systemctl --user stop agentic-nav 2>/dev/null && echo "agentic-nav stopped" || echo "agentic-nav was not running"
systemctl --user reset-failed agentic-nav 2>/dev/null || true
