# DeepSearch Agents Frontend

React + Vite + Tailwind CSS + Ant Design frontend for the DeepSearch Agents FastAPI backend.

## Run

```bash
pnpm install
pnpm dev
```

By default the app talks to `http://localhost:8000` and `ws://localhost:8000`.
Override with `.env.local`:

```bash
VITE_API_BASE_URL=http://localhost:8000
VITE_WS_BASE_URL=ws://localhost:8000
```

## Backend Contract

- `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`
- `GET/POST /api/conversations`
- `GET/PATCH/DELETE /api/conversations/{conversation_id}`
- `POST /api/conversations/{conversation_id}/runs`
- `GET/POST /api/conversations/{conversation_id}/files`
- `WebSocket /ws/conversations/{conversation_id}`

All protected HTTP requests use an HttpOnly login cookie with `credentials: include`.
