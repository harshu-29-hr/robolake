# 15 — The public website on Google Cloud Run

robolake's web app runs at **https://robolake-594756710231.us-central1.run.app**. Anyone can paste a public Hugging
Face robot dataset or upload an MCAP recording, with nothing installed.

## How it is deployed

- **Container:** the `Dockerfile` installs robolake with its `web` extra (no PyTorch, no LeRobot) into a slim
  Python 3.12 image that runs as a non-root user. `.dockerignore` lets in only `pyproject.toml`, `uv.lock`,
  `README.md`, `LICENSE` and `src/`, so recordings and datasets can never end up in the image. CI builds the image
  and checks that the page answers on every push.
- **Cloud Run:** Google builds the image from source and serves it:

```bash
gcloud run deploy robolake --source . --region us-central1 \
  --allow-unauthenticated --max-instances 1 --cpu 1 --memory 2Gi \
  --timeout 300 --concurrency 10 \
  --update-secrets ROBOLAKE_HF_TOKEN=robolake-hf-token:latest
```

| Setting | Why |
|---|---|
| `--max-instances 1` | never more than one copy running: the hard limit on cost |
| `--cpu 1 --memory 2Gi` | enough for 100 MB MCAP episodes |
| `--timeout 300` | just above robolake's own 4-minute scan limit |
| scale to zero (default) | no visitors, no instance, no cost; the first visit after a quiet spell takes a few seconds |

## Keeping it free

- The project runs on the Google Cloud **Free Trial**, which cannot charge the card unless it is manually upgraded,
  and normal use stays inside Cloud Run's monthly free allowance.
- **Max 1 instance** plus robolake's own limits (one check at a time, 15 episodes, 500 MB, 4 minutes) cap how much
  compute the site can ever use.
- An Artifact Registry **cleanup policy** keeps only the 2 newest images, so stored images stay under the free 0.5 GB.
- Before the trial ends, the choice is to upgrade with a **spend cap** budget on Cloud Run (it pauses the service at
  the cap) or let the site stop. Code, docs and the PyPI package are unaffected either way.

## What went wrong first: Hugging Face rate limits

The first deploy failed every scan with `429 Too Many Requests … 0/500 requests remaining`. Hugging Face limits
anonymous requests per IP address, and Cloud Run's outgoing address is shared with many other Google Cloud users,
who had already used that address's allowance. On a laptop, with its own address, the same code worked.

The fix: `HubSource` reads an optional `ROBOLAKE_HF_TOKEN`. When a server sets it, its requests count against its
own account instead of the shared address. The token is a **read-only** Hugging Face token stored in Google
**Secret Manager** and given to the service as an environment variable, so it is never in the code, the image or
GitHub. Without it — on a laptop, or for anyone who installs robolake from PyPI — access stays anonymous, and
private and gated datasets are refused either way. A rate-limit answer now reaches the page as "Hugging Face is
limiting requests right now. Please try again in a minute." instead of a generic error.