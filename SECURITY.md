# Security and deployment scope

This developer preview is for local research. Keep the server on loopback. Do not expose a learning-enabled instance to untrusted clients. Use immutable, trusted model files and run experiments with synthetic data in an isolated environment.

Bearer authentication is available for frozen serving. It does not establish trusted training data, permission to retain prompts or isolation between processes. Keep credentials outside the repository. Inspect outputs and logs before sharing them.

Report suspected vulnerabilities privately to the repository owner. Use GitHub private vulnerability reporting if enabled. Exclude secrets, personal information and model files from reports. Supply the revision, environment, observed behavior and a minimal synthetic example where possible.
