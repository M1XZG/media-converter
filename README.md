# Media Converter

A self-hosted web application for converting video files between formats and extracting audio from video files. Built with Python/Flask and powered by FFmpeg.

---

## Table of Contents

- [Features](#features)
- [Quick Start](#quick-start)
- [Supported download sites](#supported-download-sites)
- [Installing FFmpeg](#installing-ffmpeg)
- [GPU Acceleration](#gpu-acceleration)
- [Configuration](#configuration)
- [Supported Formats](#supported-formats)
- [Project Structure](#project-structure)
- [Security](#security)
- [License](#license)

---

## Features

- **Video Format Conversion** — Convert between popular video formats (MP4, AVI, MKV, MOV, WMV, FLV, WebM)
- **Audio Extraction** — Extract audio tracks from video files (MP3, AAC, WAV, FLAC, OGG)
- **Social Media Downloader** - Download media from the supported sites below with video/audio selection, quality presets and abort support
- **Media Library Page** — Browse `converted/` and `downloads/` in a simple web file browser with selectable multi-file download
- **Resolution Scaling** — Upscale or downscale video (480p, 720p, 1080p, 1440p, 4K) with high-quality Lanczos filtering
- **GPU Acceleration** — Automatically uses hardware encoding (NVIDIA NVENC, AMD AMF, Intel QSV, VA-API) when available, with seamless CPU fallback
- **Real-time Progress** — Live progress bar with speed and ETA during conversion
- **Abort Support** — Cancel in-progress conversions with automatic cleanup
- **No File Size Limits** — Upload files of any size
- **Automatic Cleanup** — Temporary uploads and converted files are automatically deleted after 24 hours
- **Persistent Downloads** — Downloaded media is stored under `downloads/<service>/` and is never auto-deleted
- **Dark/Light Mode** - Follows your system theme until you choose a saved preference; the media library uses the same theme
- **Installable Web App** — Install it from supported desktop and mobile browsers for app-like launching
- **Clipboard Paste** — Fill the downloader URL from the latest clipboard text with one tap
- **Docker Ready** — Run with GPU support via Docker Compose in one command
- **Self-Contained** — Runs in a Python virtual environment with minimal dependencies

---

## Quick Start

<details>
<summary><strong>🐳 Docker (recommended)</strong></summary>

```bash
git clone https://github.com/M1XZG/media-converter.git
cd media-converter
docker compose up -d
```

Open **http://localhost:5000**. GPU acceleration works automatically if you have an NVIDIA GPU and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed.

> **Driver compatibility:** the image is based on `nvidia/cuda:12.6.3`. The NVIDIA Container Toolkit will refuse to start a CUDA image that is newer than your host driver supports, so if GPU startup fails with a `cuda>=...` requirement error, either update your NVIDIA driver or pin the `FROM` line in the `Dockerfile` to a CUDA version your driver supports.

**Without GPU support:**

Remove the `gpus: all` line (and the `NVIDIA_*` environment variables) from `docker-compose.yml`, or run directly:

```bash
docker build -t media-converter .
docker run -d -p 5000:5000 --name media-converter media-converter
```

</details>

<details>
<summary><strong>📥 Downloader-only instance</strong></summary>

You can split the app so a public instance only exposes the **downloader** and can't be used to convert large video files on your server. Set the `ENABLE_CONVERTER` feature flag to `false` (both halves are enabled by default):

```bash
git clone https://github.com/M1XZG/media-converter.git
cd media-converter
ENABLE_CONVERTER=false docker compose up -d
```

Or run directly without the converter:

```bash
docker build -t media-converter .
docker run -d -p 5000:5000 \
  -e ENABLE_CONVERTER=false \
  -e ENABLE_FILE_MANAGER=false \
  -v "$(pwd)/downloads:/app/downloads" \
  --name media-downloader media-converter
```

When the converter is disabled, its UI **and** its HTTP routes are turned off (disabled endpoints return `403`). To run a **converter-only** instance instead, set `ENABLE_DOWNLOADER=false`. For a public server, also set `ENABLE_FILE_MANAGER=false` so visitors can't browse what others have downloaded. See [Configuration](#configuration) for the full list of deployment combinations.

</details>

<details>
<summary><strong>🪟 Windows</strong></summary>

**Prerequisites:** Python 3.11+ and [FFmpeg](#installing-ffmpeg) on your PATH.

```bash
git clone https://github.com/M1XZG/media-converter.git
cd media-converter
setup.bat
```

</details>

<details>
<summary><strong>🐧 Linux / macOS</strong></summary>

**Prerequisites:** Python 3.11+ and [FFmpeg](#installing-ffmpeg) on your PATH.

```bash
git clone https://github.com/M1XZG/media-converter.git
cd media-converter
chmod +x setup.sh
./setup.sh
```

</details>

<details>
<summary><strong>⚙️ Manual Setup</strong></summary>

**Prerequisites:** Python 3.11+ and [FFmpeg](#installing-ffmpeg) on your PATH.

```bash
# Create and activate virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies and run
pip install -r requirements.txt
python app.py
```

</details>

Then open your browser to **http://localhost:5000**

Media Library page: **http://localhost:5000/files**

## Supported download sites

Paste a link to a single public post or recording, not a profile or home page.
Choose **Video** to save an MP4 or **Audio** to extract MP3 or AAC. Spotify
supports audio only. Only download media you own or have permission to save.

Downloads are named after what you saved rather than a random ID. Audio files
also get artist and title tags plus the thumbnail as cover art, so music apps
show the song. YouTube Music links (`music.youtube.com`) give the cleanest song,
artist and album details. For ordinary videos the app splits titles such as
"Artist - Song (Official Video)" into artist and song, and falls back to the
channel name when there's no artist. Video files take the post's title.
Douyin and RedNote downloads keep their job ID.

| Site | Accepted domains and common share links | What to paste |
|---|---|---|
| YouTube | `youtube.com`, `music.youtube.com`, `youtu.be` | Video, Short or YouTube Music track |
| Instagram | `instagram.com` | Reel or video post |
| TikTok | `tiktok.com`, `vt.tiktok.com`, `vm.tiktok.com` | Video or share link |
| [Douyin](#douyin) | `www.douyin.com`, `v.douyin.com`, `www.iesdouyin.com` | Public video or share link with the browser helper enabled |
| [RedNote](#rednote) (Xiaohongshu) | `xhslink.com`, `xiaohongshu.com`, `rednote.com` | Public video post or short share link |
| X/Twitter | `x.com`, `twitter.com` | Post containing media |
| Reddit | `reddit.com`, `redd.it`, `v.redd.it` | Video post or direct Reddit video |
| Facebook | `facebook.com`, `fb.watch` | Video or Reel |
| Twitch | `twitch.tv`, `clips.twitch.tv` | Clip or recorded stream |
| Vimeo | `vimeo.com`, `player.vimeo.com` | Video or player link |
| Bluesky | `bsky.app` | Video post |
| Dailymotion | `dailymotion.com`, `dai.ly` | Video or share link |
| Pinterest | `pinterest.com`, `pinterest.co.uk`, `pin.it` | Video Pin |
| Streamable | `streamable.com` | Video |
| PornHub | `pornhub.com` | Public video (not shown in the site list on the download page) |
| Spotify | `open.spotify.com`, `spotify.com` | Track (audio only, matched on YouTube by spotDL) |

Private, members-only, region-restricted and live content may not work.
Download support can change when sites update their players. FLAC is only
available for local file conversion because converting a compressed audio
stream to FLAC cannot restore the lost detail.

### Douyin

Both Docker Compose configurations include Douyin for public video posts.
Paste a `v.douyin.com` share link or a `www.douyin.com/video/…` link.
Best keeps the video served by the public player. Lower presets cap its
height. MP3 and AAC extraction are also available.

Compose starts a separate, non-root browser service on the project network.
It has no published port or shared files. It opens a fresh, signed-out browser
for each post and rejects recommendations, login-only posts and unsupported
links.

Use Docker Compose 2.20.0 or later for `include`. For a non-Compose installation,
the Douyin tile is hidden unless `DOUYIN_HOST` points to the private helper
on port 8080. Do not expose that port publicly.

### RedNote

Copy the link from **Share** in RedNote and paste it as it is. The downloader
follows `xhslink.com` shortcuts to the matching Xiaohongshu or RedNote post.
It also accepts `/explore/` and `/discovery/item/` links. Keep the full link:
removing the share parameters can prevent the video from opening.

Choose **Best** for the MP4 offered by the public share page, a lower video
quality to limit its height, or **Audio** for MP3 or AAC. Photo-only notes
and posts that require a login aren't supported. No browser helper is needed.

The RedNote mark is the [Xiaohongshu icon from Simple Icons](https://simpleicons.org/?q=xiaohongshu) (CC0).

### Screenshots

The downloader has a labelled URL field with inline validation. Uploads work
with the keyboard through Browse files, and selected modes and progress are
announced to screen readers. Controls have visible focus indicators and respect
reduced-motion preferences. On small screens, library tables scroll without
hiding file details.

Captured on 26 November 2026. Converter and library examples use sample data.

![Downloader in dark mode with the supported-sites panel](docs/screenshots/downloader-dark-2026-11-26.png)

![Downloader in light mode with the supported-sites panel](docs/screenshots/downloader-light-2026-11-26.png)

![Video conversion options in light mode](docs/screenshots/converter-light-2026-11-26.png)

![Media library with sample files in light mode](docs/screenshots/library-light-2026-11-26.png)

---

## Installing FFmpeg

FFmpeg must be installed and available on your system PATH (not required for Docker — it's included in the image).
yt-dlp and its EJS challenge-solver package are installed automatically via
pip from requirements and are used for all supported sites except Spotify, Douyin and RedNote.
The minimum yt-dlp release is 2026.11.23, which requires Python 3.11 or newer.
The Docker image also installs Deno, yt-dlp's recommended
JavaScript runtime, so YouTube signatures and challenges can be solved
reliably. Direct installations must provide Deno 2.3.0 or newer on `PATH`.
spotdl is installed automatically via pip from requirements and is used for Spotify downloads. Because Spotify streams are DRM-protected, spotdl reads the track metadata and fetches the matching audio from YouTube, so Spotify links are always saved as audio.

Public posts generally work best. Some Instagram or X/Twitter links may require authentication or cookies depending on upstream site restrictions.

The Paste button uses the browser Clipboard API. Clipboard reads require HTTPS
or localhost and must be started by the user, so the app does not read the
clipboard silently in the background.

<details>
<summary><strong>Windows</strong></summary>

```bash
# Via winget
winget install FFmpeg

# Or via Chocolatey
choco install ffmpeg
```

</details>

<details>
<summary><strong>macOS</strong></summary>

```bash
brew install ffmpeg
```

</details>

<details>
<summary><strong>Ubuntu / Debian</strong></summary>

```bash
sudo apt update && sudo apt install ffmpeg
```

</details>

---

## GPU Acceleration

The application automatically detects and uses GPU hardware encoders when available. On startup, the console and the web UI will show whether GPU acceleration is active.

GPU encoding is used for **MP4, MKV, and MOV** output. Other formats and audio extraction use CPU encoding.

<details>
<summary><strong>Supported GPU encoders</strong></summary>

| GPU Vendor | Encoder | Requirements |
|---|---|---|
| NVIDIA | NVENC | NVIDIA GPU + driver 470+, FFmpeg built with `--enable-nvenc` |
| AMD | AMF | AMD GPU + Adrenalin driver, FFmpeg built with `--enable-amf` |
| Intel | QSV | Intel iGPU/dGPU + media driver, FFmpeg built with `--enable-libmfx` or `--enable-libvpl` |
| Linux (generic) | VA-API | VA-API capable GPU + `libva`, FFmpeg built with `--enable-vaapi` |

When upscaling, quality settings are automatically increased (lower QP/CRF, slower presets) and a post-processing filter chain is applied (sharpening + denoising) for the best possible output.

</details>

---

## Configuration

Environment variables can be set in a `.env` file or exported:

| Variable | Default | Description |
|---|---|---|
| `FLASK_HOST` | `0.0.0.0` | Host to bind to |
| `FLASK_PORT` | `5000` | Port to listen on |
| `MAX_CONTENT_LENGTH` | `0` (unlimited) | Max upload size in bytes (0 = no limit) |
| `CLEANUP_HOURS` | `24` | Hours before uploaded/converted temp files are auto-deleted |
| `DOWNLOADS_CLEANUP_MINUTES` | `30` | Minutes before downloaded files are auto-deleted (`0`/`off`/`disabled` = keep forever) |
| `ENABLE_CONVERTER` | `true` | Enable the video converter / audio extractor / GIF maker |
| `ENABLE_DOWNLOADER` | `true` | Enable the social-media downloader |
| `ENABLE_FILE_MANAGER` | `true` | Enable the "Media Library" file browser at `/files` (list/download/delete) |
| `LOG_LEVEL` | `INFO` | Application log level. Use `DEBUG` to record every yt-dlp/spotdl output line |
| `DOWNLOAD_LOG_TAIL_LINES` | `100` | Number of recent yt-dlp/spotdl output lines included in failure logs (10-1000) |

Cleanup applies to `uploads/` and `converted/` (after `CLEANUP_HOURS`) and to
`downloads/` (after `DOWNLOADS_CLEANUP_MINUTES`). The downloads timer effectively
starts when a download finishes — files still being written keep a fresh
timestamp and are never removed mid-download. Set `DOWNLOADS_CLEANUP_MINUTES=0`
to keep downloaded files indefinitely.

Downloader logs include the job ID, submitted URL, service, selected options,
tool exit code, completion details, and a bounded tail of yt-dlp or spotdl
output when a job fails. Query parameters with credential-like names are
redacted. Set `LOG_LEVEL=DEBUG` temporarily when line-by-line tool output is
needed for troubleshooting.

### Splitting the app (converter vs. downloader)

Out of the box both halves are enabled and the app works exactly as before.
You can split the functionality using the two feature flags above — useful for
hosting a public, **downloader-only** instance that can't be used to convert
large video files on your server:

| Deployment | Settings |
|---|---|
| Full app (default) | `ENABLE_CONVERTER=true`, `ENABLE_DOWNLOADER=true` |
| Downloader only | `ENABLE_CONVERTER=false`, `ENABLE_DOWNLOADER=true` |
| Converter only | `ENABLE_CONVERTER=true`, `ENABLE_DOWNLOADER=false` |

When a half is disabled, both its UI and its HTTP routes are turned off — the
disabled endpoints return `403`, so the feature can't be triggered by hand-crafted
requests. If both flags are set to `false`, the app falls back to full functionality.

### Locking down the file manager (public instances)

The **Media Library** at `/files` lets anyone browse, download, and delete
*every* file on the server. On a public instance you usually don't want visitors
to see what others have downloaded, so set:

```
ENABLE_FILE_MANAGER=false
```

When disabled, the `/files` page **and** all `/files/*` endpoints return `403`,
the "Media Library" link is removed from the UI, and no browser file retrieval is
offered anywhere (downloaded files are saved to the server only). Converter output
is still delivered through its own `/download/<id>` link.

Example — spin up a standalone downloader on another server:

```yaml
# docker-compose.yml (public downloader-only instance)
services:
  media-downloader:
    build: .
    ports:
      - "5000:5000"
    environment:
      - ENABLE_CONVERTER=false
      - ENABLE_DOWNLOADER=true
      - ENABLE_FILE_MANAGER=false
    volumes:
      - ./downloads:/app/downloads
    restart: unless-stopped
```

---

## Supported Formats

<details>
<summary><strong>Video output formats</strong></summary>

| Format | Extension |
|---|---|
| MP4 | `.mp4` |
| AVI | `.avi` |
| MKV | `.mkv` |
| MOV | `.mov` |
| WMV | `.wmv` |
| FLV | `.flv` |
| WebM | `.webm` |

</details>

<details>
<summary><strong>Audio output formats</strong></summary>

| Format | Extension |
|---|---|
| MP3 | `.mp3` |
| AAC | `.aac` |
| WAV | `.wav` |
| FLAC | `.flac` |
| OGG | `.ogg` |

</details>

<details>
<summary><strong>Supported input formats</strong></summary>

MP4, AVI, MKV, MOV, WMV, FLV, WebM, M4V, MPEG, MPG, 3GP, OGV, TS, VOB

</details>

---

## Project Structure

```
media-converter/
├── app.py              # Flask application
├── rednote.py          # Public RedNote post and share link resolver
├── cleanup.py          # File cleanup utility
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker image definition
├── docker-compose.yml  # Docker Compose with GPU support
├── .dockerignore       # Docker build exclusions
├── setup.bat           # Windows setup script
├── setup.sh            # Linux/macOS setup script
├── .gitignore
├── README.md
├── templates/
│   ├── index.html      # Main web UI
│   └── files.html      # Simple media library browser
├── uploads/            # Temporary upload storage (auto-created)
├── converted/          # Temporary converted file storage (auto-created)
└── downloads/
    ├── youtube/         # Persistent YouTube downloads (not auto-cleaned)
    ├── instagram/       # Persistent Instagram downloads (not auto-cleaned)
    ├── tiktok/          # Persistent TikTok downloads (not auto-cleaned)
    ├── douyin/          # Douyin videos and extracted audio
    ├── rednote/         # RedNote videos and extracted audio
    ├── twitter/         # Persistent X/Twitter downloads (not auto-cleaned)
    └── spotify/         # Persistent Spotify downloads (not auto-cleaned)
```

---

## Security

Media Converter is designed as a **self-hosted tool for a trusted network** (your own
machine or LAN). Please read this before exposing it to the internet.

- **There is no authentication.** Anyone who can reach the port can upload, convert,
  download media, browse the library, and delete files. Do not expose the app directly to
  the public internet. If you need remote access, put it behind a reverse proxy (nginx,
  Caddy, Traefik) that enforces authentication and TLS, or restrict access with a VPN or
  firewall rules.
- **It binds to `0.0.0.0` by default** so it is reachable from other machines on your
  network. Set `FLASK_HOST=127.0.0.1` to restrict it to the local machine only.
- **Uploads are unlimited by default** (`MAX_CONTENT_LENGTH=0`). On a shared or exposed
  host this allows disk-fill denial of service. Set `MAX_CONTENT_LENGTH` (in bytes) to cap
  upload size, for example `MAX_CONTENT_LENGTH=2147483648` for a 2 GB limit.
- **The `downloads/` folder is never auto-cleaned.** Downloaded media persists until you
  delete it, so monitor disk usage if you use the downloader heavily.
- **FFmpeg and yt-dlp process untrusted media and URLs.** Keep them up to date so you pick
  up upstream security fixes (`pip install -U -r requirements.txt`, and update FFmpeg via
  your package manager or the Docker base image).

To report a security vulnerability, please use GitHub's private vulnerability reporting
(see [SECURITY.md](SECURITY.md)). Do not open a public issue for security problems.

---

## License

MIT License
