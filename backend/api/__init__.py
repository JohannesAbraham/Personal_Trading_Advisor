"""FastAPI routers and WebSocket endpoints."""

from fastapi import HTTPException, Request, status

from backend.shared.config import Settings, get_settings


def require_dev_simulation(request: Request) -> None:
    """Gate dev-only simulation/fixture endpoints with 404 unless ENABLE_DEV_SIMULATION=true."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    if not settings.enable_dev_simulation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Not Found",
        )

