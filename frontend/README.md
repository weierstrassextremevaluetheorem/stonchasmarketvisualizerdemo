# Frontend - Market Geometry Workbench

## Run

```bash
npm install
npm run dev
```

## Build

```bash
npm run build
npm run lint
```

## Environment

Create `.env` from `.env.example` if backend is not at localhost:8000.

```env
VITE_API_BASE_URL=http://localhost:8000
VITE_WS_BASE_URL=ws://localhost:8000
```

## Dashboard modules

- Live volatility curve
- Technical indicator stack (price, Bollinger, RSI, MACD)
- 3D Ricci/correlation network
- 3D curvature terrain scatter
- Backtesting lab (equity curve + horizon stats)
- Kalshi event/theme overlays with custom keyword focus
