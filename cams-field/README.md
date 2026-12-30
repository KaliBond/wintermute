# CAMS Field

Source for the CAMS Field instrument. Files are loose in this folder (not a zip) so they can be read one by one.

The model lives in `src/lib/cams/model.ts` (node value, bonds, Lambda, regimes). State is `src/lib/cams/store.ts`. The force-directed canvas is `src/components/cams/field.tsx`. Controls and the reading are `src/components/cams/dock.tsx`. The page is `src/routes/index.tsx`. Colours are the Neural Nations paper palette in `src/styles.css`.

`node_modules` is not included. From this tree, `npm install` then `npm run dev` starts it. Platform preview helpers under `scripts/` and `src/lib/auth` are the app shell, not the model.
