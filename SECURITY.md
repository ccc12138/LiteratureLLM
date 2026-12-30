# Security and sensitive-data reports

Please do not open a public issue containing credentials, private corpora, unpublished evaluation cases, private model outputs, or identifying local paths. Contact the repository maintainers through the private vulnerability-reporting channel configured in the hosting service. If that channel is unavailable, ask a maintainer for a private contact method without posting the sensitive material.

When reporting a security issue, include the affected version or commit, the impacted command or workflow, a concise description of the impact, and reproduction steps that use synthetic data. Redact tokens, local usernames, private file contents, and public cloud links that grant access.

LiteratureLLM does not need credentials for local corpus validation. Optional integrations may require provider credentials. Supply secrets through the provider's secret manager or the runtime's secret store, never through committed notebooks, shell history included in artifacts, configuration files, or issue reports.

If sensitive data is committed accidentally, stop distributing the affected artifact and contact the maintainers privately. Removing a file in a later commit does not erase it from repository history or existing clones.
