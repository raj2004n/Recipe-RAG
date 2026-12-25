import os
import signal

from fastapi import APIRouter, BackgroundTasks, Depends

from ..auth import require_role

router = APIRouter()


def _stop_process() -> None:
    """Ask the running server process to shut down."""
    os.kill(os.getpid(), signal.SIGTERM)


@router.post("/shutdown", dependencies=[Depends(require_role("public"))])
def shutdown(background_tasks: BackgroundTasks) -> dict[str, str]:
    """Schedule the service to stop after this response is sent."""
    background_tasks.add_task(_stop_process)
    return {"status": "shutting_down"}
