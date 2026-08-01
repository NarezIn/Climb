# climb-web

The web MVP: upload a route photo, click the holds and mark start/finish,
calibrate the pixel-to-centimetre scale by dragging a line, enter your body
stats, and animate a 2D stick figure through the planned beta.

FastAPI backend plus a single canvas page — no frontend framework, matching
the Stage 1 review UI.

```bash
uv run python apps/web/scripts/serve.py     # http://127.0.0.1:8100
```
