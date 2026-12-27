# Security

Report a security problem as a [GitHub issue](https://github.com/cmacnichol/ModelKnots/issues/new). There is no private channel: everyone can read the report at once, also before there is a fix.

- Say which version you run (`modelknots --version`), what somebody could do, and how to repeat it.
- Leave out real keys, passwords, tokens, host names and addresses. Replace a key that was exposed before you report.
- Fixes are made on `main` and come with the next release. Earlier releases are not patched.

ModelKnots is meant for a network you trust. Its web app has one password and no user accounts, and speaks plain HTTP. Whoever has the password can unload every model of your providers and decide where the keys of the providers are sent. What it checks, and what it leaves to you, is in the README under ["The web app"](README.md#the-web-app).

The passwords in `docker/temporary-servers.yml` are examples for servers that answer on their own computer only. They are public on purpose and not a problem to report.
