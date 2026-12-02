# SkinScan web app

React and TypeScript front end for the SkinScan API. It uploads a dermatoscopic image, shows the estimated melanoma probability, the flags at the screening (0.23) and default (0.5) thresholds, and the Grad-CAM overlay.

Research and educational use only. Not a medical device.

## Development

Start the API first (see `api/`), then in a second terminal:

```bash
cd web
npm install
npm run dev
```

The Vite dev server forwards `/api` requests to `http://localhost:8000`, so no CORS configuration is needed.

## Production build

Point the build at the hosted API, and allow the site's address in the API's `ALLOWED_ORIGINS` setting:

```bash
VITE_API_URL=https://your-api-address npm run build
```

The output is in `dist/`.
