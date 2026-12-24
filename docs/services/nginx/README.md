# Nginx Gateway

API gateway / reverse proxy in front of the agent, TTS, and STT services.

## Purpose

- API gateway and reverse proxy
- TLS termination and forwarding over the private API network
- WebSocket, speech, model, firmware and MCP routing

## Configuration

[nginx.conf](../../../services/nginx/nginx.conf) serves the same routes
on ports 80 and 443. Paired clients require trusted HTTPS. The dashboard
and [Permissions](../../companion-pairing.md#dashboard-permissions) have
no login. Restrict the gateway and direct service ports to trusted clients.

| Route | Destination |
|---|---|
| `/health` | Static gateway response |
| `/v1/chat/completions`, `/ws/` and the dashboard | `agent:6002` |
| `/api/` | `api-agent:6002` over the internal `api_proxy` network |
| `/v1/models` | `vllm:8000` |
| `/v2/chat/completions`, `/v2/completions` | Direct vLLM equivalents under `/v1/`, bypassing the agent |
| `/v1/audio/speech` | Active `text-to-speech:6005` alias |
| `/v1/audio/transcriptions`, `/v1/audio/translations` | `speech-to-text:6001` |
| `/ntfy` | Redirect to port 8585 |

Docker DNS resolves variable upstreams for the agent, speech synthesis
and MCP host with a ten-second cache. vLLM and STT use static upstreams.
If their container IP changes, reload nginx after verifying configuration.
Keep the nginx address on `api_proxy` in sync with the agent's
`FORWARDED_ALLOW_IPS`. nginx replaces the forwarded scheme and client
address on agent requests.

The more specific `/api/companion/pairing/` location disables access
logging, buffering and upstream retries. It allows up to 24 MiB per
request. Keep these settings for [speaker uploads](../../companion-pairing.md#speaker-playback-hc-13)
and private device requests. The agent also filters these paths from
its access log. The same rules cover `/api/cameras/` subpaths, including
individual dashboard snapshots. The location still matches
`/api/camera-visits`, which the agent stopped serving on 2026-12-24.
Mobile image jobs use the general `/api/` location.
Follow the [credential-free checks](../../troubleshooting.md#android-companion-and-kiosk)
after proxy changes.

The `/mcp/` location uses the same lazy-DNS pattern to reach the
[`mcp-tools` service](../mcp-tools/README.md) (`mcp-tools:6010`), with
`proxy_buffering off`, `gzip off`, and hour-long read/send timeouts —
MCP Streamable HTTP responses are long-lived SSE streams that buffering
would stall.

## TLS termination (`selene.renman.wtf`)

nginx terminates TLS itself on port 443 — there is no separate proxy in
front of it. Both listeners use the same `server` block. Port 80 stays
available without a redirect for satellite OTA, legacy clients and ntfy.
The agent requires HTTPS for [companion pairing](../../companion-pairing.md#https-prerequisite)
and mobile image jobs.

`selene.renman.wtf` has no public DNS record — it resolves only on the
LAN, where the local DNS server must point it at the Docker host. The
certificate is therefore issued with a **Cloudflare DNS-01 challenge**
(the `renman.wtf` zone is on Cloudflare), which needs no port-forward
and no public A record. A `certbot` compose service
(`certbot/dns-cloudflare`) owns issuance and renewal. Certs live in
`./volumes/letsencrypt/` on the host (gitignored), bind-mounted
read-only into nginx at `/etc/letsencrypt`.

### Credentials

`./volumes/letsencrypt/cloudflare.ini`, mode `0600`, gitignored:

```ini
dns_cloudflare_api_token = <token>
```

The token is a Cloudflare API token scoped to Zone → DNS → Edit on the
`renman.wtf` zone only (dashboard → My Profile → API Tokens → "Edit
zone DNS" template).

### First issuance (one-off)

nginx **fails to start while the cert files are missing**, so on a
fresh host issue the cert before bringing nginx up. Note the
`--entrypoint` override — without it, `compose run` keeps the service's
renew-loop entrypoint and silently ignores the `certonly` arguments
(the container just sits in its 12 h sleep loop):

```bash
docker compose run --rm --entrypoint certbot certbot certonly \
  --dns-cloudflare \
  --dns-cloudflare-credentials /etc/letsencrypt/cloudflare.ini \
  --dns-cloudflare-propagation-seconds 30 \
  -d selene.renman.wtf \
  --register-unsafely-without-email --agree-tos --non-interactive
```

The account is registered without an email on purpose — Let's Encrypt
stopped sending expiry notices in 2025, and renewal is automated below.
A deployment that doesn't want TLS at all can instead comment out the
`listen 443 ssl` / `http2` / `ssl_*` lines in `nginx.conf` and the
`"443:443"` port in `compose.yaml`.

### Renewal

Two independent loops, no cross-container hooks:

- The `certbot` service runs `certbot renew` every 12 h; certs renew
  ~30 days before expiry.
- nginx's compose `command` wraps the normal `nginx -g "daemon off;"`
  in a 6 h `nginx -s reload` loop, so a renewed cert is picked up
  within 6 h of landing — harmless given the 30-day head start.

Verify the renewal path end to end with:

```bash
docker compose exec -T certbot certbot renew --dry-run
```

## Satellite OTA firmware (`/firmware/`)

Nginx also static-serves satellite firmware blobs at `http://<host>/firmware/`,
on the same gateway port the satellite already uses for `/api/chat`,
`/v1/audio/transcriptions`, `/v1/audio/speech`, and `/api/status`. Plain HTTP,
no auth, no signing — LAN-only, matching the rest of the API surface.

| URL | Content-Type | Purpose |
|-----|--------------|---------|
| `GET /firmware/satellite.bin`  | `application/octet-stream` | Whole-file firmware blob streamed into `esp_https_ota` on the device |
| `GET /firmware/satellite.json` | `application/json`         | Optional version sidecar (`{"version", "size", "sha256"}`); satellite-side version-skip logic is future work |

Range requests aren't required (the device does whole-file GETs); `gzip` is
explicitly off (the firmware client doesn't decompress). Bare `/firmware/`
returns 403 — `autoindex` is disabled so the directory contents aren't
enumerable.

### Host-side layout

Blobs live on the host at:

```
./volumes/firmware/satellite.bin
./volumes/firmware/satellite.json   (optional)
```

…bind-mounted read-only into the nginx container at
`/usr/share/havencore/firmware`. The directory is owned by the host user
(uid 1000 in the default deployment); the `volumes/**/*` gitignore rule
keeps the blobs out of git.

### Uploading from a build host (the perms gotcha)

The nginx worker inside the container runs as `nginx` (uid 101). On the
bind mount that uid is "other" relative to the host owner, so files
arriving with mode `0600` will return **403 Forbidden** even though the
route is wired correctly. Files need to be at least `0644` (or
group-readable with the right group).

`scp` ships the source file's mode bits literally, so a build host that
writes its manifest under a restrictive umask will trip this on every
upload. Use `rsync --chmod` to normalize perms in flight regardless of
source mode:

```bash
rsync -av --chmod=F644 satellite.bin satellite.json \
    matt@<host>:~/code/havencore/volumes/firmware/
```

Plain `scp` works too if the publish script `chmod 644`s before transfer
or runs a remote `chmod 644` after. Pick whichever fits the build flow.

> **Note**: this is a single-tenant dev setup. In a multi-user
> deployment the route would need at least an allowlist or a token, and
> the upload path/owner would need to be parameterized rather than
> hard-coded to the user's home.

## Features

- **WebSockets and streaming** use dedicated proxy settings.
- **Health** at `/health` checks nginx alone. Verify backend readiness separately.
- **Browser origins** are checked by the agent.

- **SSL/TLS**: Terminates TLS for `selene.renman.wtf` on 443 (see [TLS termination](#tls-termination-selenerenmanwtf))

## Monitoring

```bash
# Check Nginx status
docker compose exec nginx nginx -t

# View access logs
docker compose logs nginx

# Test configuration
curl -I http://localhost/health
```

## Customization

Common customizations in `nginx.conf`:

```nginx
# Rate limiting
limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;
limit_req zone=api burst=20 nodelay;

# Custom headers
add_header X-Frame-Options DENY;
add_header X-Content-Type-Options nosniff;
```

### Upload size caps

Per-location `client_max_body_size` overrides nginx's 1 MB default:

| Location | Cap | Why |
|----------|-----|-----|
| `/v1/audio/speech` | 10 MB | TTS request bodies are small text payloads. |
| `/v1/audio/transcriptions` / `/v1/audio/translations` | 25 MB | STT accepts uploaded audio files (Whisper). |
| `/api/companion/pairing/` | 24 MiB | Paired requests including direct speaker and Android audio uploads. |
| `/api/` | 300 MB | Agent REST surface — `/api/vision/ask` accepts both phone-camera JPEGs (5–15 MB) and short video clips (a 3-min 1080p H.264 clip is ~150–200 MB; phone footage at 10–15 Mbps can hit ~340 MB). 300 MB covers ~3 min of typical 1080p phone video with margin. **Bind-mount inode pitfall:** atomic-save editors change the inode, so the running container sees the OLD file until `docker compose up -d --force-recreate nginx`; `restart` is not enough. |

Other locations inherit the default 1 MB.
