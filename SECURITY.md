# Security Policy

## Supported versions

Only the latest commit on the `main` branch is supported with security updates.

## Reporting a vulnerability

Please **do not** open a public issue for a security vulnerability.

Use GitHub's private vulnerability reporting:

1. Open the repository's **Security** tab.
2. Select **Report a vulnerability**.
3. Include a description, reproduction steps, and the affected version or
   commit.

If private reporting is unavailable, contact the maintainer through GitHub at
[@NurlanSHM](https://github.com/NurlanSHM) and ask for a private channel.

## Scope

This project loads PyTorch checkpoints, downloads public EMNIST data, runs a
local loopback JSON bridge, and opens a native macOS SwiftUI app. Relevant
reports include:

- unsafe checkpoint or dataset handling
- path traversal or unexpected file writes
- dependency vulnerabilities with a practical impact
- code execution or data exposure through the desktop app or CLI

General model quality issues, incorrect predictions, and missing features are
not security vulnerabilities; please use the issue tracker for those.

## Disclosure

Please allow reasonable time for a fix before public disclosure. Credit will be
given to reporters who wish to be acknowledged.
