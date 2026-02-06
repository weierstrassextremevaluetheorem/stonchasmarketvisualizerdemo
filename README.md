# Market Geometry Workbench

Interactive stock analysis for QQQ + S&P 500 with live volatility, technical indicators, Ricci-style network geometry, and an ML ranking engine for connected assets (Gold, Silver, US Dollar, Kalshi overlays).

## What is included

- **Backend (`backend/`)**
  - FastAPI service with REST + WebSocket live feed
  - Data connectors: yfinance, FRED (public CSV endpoint), Finnhub (optional), Kalshi (optional)
  - Analytics: rolling volatility curves, RSI/MACD/Bollinger bands, correlation graph, curvature scoring
  - ML: Random Forest connectivity ranking (with heuristic fallback)
  - Backtesting lab: composite signal strategy with horizon edge metrics (1/5/10/20)
  - Persistent cache: filesystem cache by default, optional Redis cache when `REDIS_URL` is set
- **Frontend (`frontend/`)**
  - React + TypeScript + Vite dashboard
  - Interactive 3D correlation graph
  - 3D volatility-correlation-curvature terrain
  - Live mode using WebSocket streaming
  - Backtesting tab with equity curve and forward-horizon hit rates
  - Backtest settings panel (RSI bands, composite threshold, fee/slippage, horizons)
  - Kalshi event/theme overlays with keyword focus controls

## Quick start

### 1) Backend

```bash
cd backend
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Optional (true Ollivier-Ricci library):

```bash
python -m pip install -r requirements-optional.txt
```

If optional install fails (common on newer Python versions), the app uses a built-in proxy curvature fallback.

### 2) Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend defaults to `http://localhost:8000`. Override with `frontend/.env`:

```env
VITE_API_BASE_URL=http://localhost:8000
VITE_WS_BASE_URL=ws://localhost:8000
```

Backend optional cache settings (`backend/.env`):

```env
CACHE_DIR=.cache/market-geometry
CACHE_TTL_SECONDS=300
REDIS_URL=
```

## API overview

- `GET /api/health`
- `GET /api/defaults`
- `POST /api/analyze`
- `WS /ws/live`

## Notes on optimization

- Plotly + 3D graph libs are large; this app already lazy-loads both views.
- For production, consider replacing Plotly terrain with Three.js custom shaders or deck.gl for a smaller bundle.
- Cache is already enabled for yfinance/FRED/Finnhub/Kalshi fetches; tune TTL based on your use case.
