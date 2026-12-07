# 14 — The web app

`robolake serve` runs a small website: paste the name of a public Hugging Face robot dataset, or upload one MCAP
recording, and get the same report and charts as `scan` and `validate`, in the browser.

```bash
pip install "robolake[web]"
robolake serve                 # http://127.0.0.1:8000
```

A link like `http://127.0.0.1:8000/?dataset=lerobot/pusht` runs that check as soon as the page opens, so a report
can be shared as a URL.

## What the page shows

- **The sample strip**: one slot per sampled episode, filling with ✓ (pass), ! (warning) or ✕ (fail or unreadable)
  while the check runs. Progress is streamed from the server as it happens, not shown only at the end.
- **The report**: the dataset's license, how much was read, the problems across the sample, the checks grid, and
  each episode as a row that opens to its problems, stream timeline and joint trajectories.
- **Download the report as JSON**: the same JSON as `scan --report-dir`.

## Built for a small free server

| Limit | Value | Why |
|---|---|---|
| Checks at a time | 1 | a free-tier server has one small CPU; a second visitor is asked to try again in a minute |
| Episodes per check | 15 (default 10) | a sample is enough to judge a dataset |
| Download per check | 500 MB | MCAP episodes are downloaded one at a time and deleted after each check |
| Episode size | 100 MB | larger episodes are left out before sampling |
| Upload | 30 MB | Cloud Run refuses request bodies over 32 MiB |
| Time per check | 4 minutes | after that no new episode is started; the rest are listed as not checked |

LeRobot datasets read only their numeric columns, so they stay far under these limits (Push-T: 914 KB for 10
episodes). On ABC-130k the download budget ends the sample at 8 episodes.

## Safety

- Only **public, openly licensed** datasets are read, anonymously (no token), exactly as with `scan`.
- An upload must start with the MCAP file signature, not just end in `.mcap`. It is saved under a fixed name in a
  temporary folder (never the visitor's file name) and deleted when the check ends.
- Everything that comes from a dataset — names, topics, messages, errors — is escaped before it goes into the page.
  A test feeds a `<script>` tag through a dataset name and checks that it comes out as text.
- Oversized uploads are refused from their headers, before the body is read.

## How it is built

- `robolake/serve/app.py`: a FastAPI app. `GET /api/scan` runs `scan_dataset` in a worker thread and streams
  `status`, `start`, `done` and finally `report` as server-sent events; `POST /api/validate` checks one upload;
  `GET /api/limits` and `GET /healthz` serve the page and the host.
- `robolake/serve/render.py`: turns a `DatasetReport` or `QualityReport` into HTML, with the SVG charts inline.
- `robolake/serve/static/index.html`: the page, one file, no build step and no JavaScript framework.

The tests (`tests/test_serve.py`) run the app against a fake Hugging Face Hub: progress events, the episode cap,
closed datasets, one check at a time, uploads (real, wrong type, too large), markup injection and the time limit.

Phase 15 puts this on a public URL.