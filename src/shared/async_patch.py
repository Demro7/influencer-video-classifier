import sys
import logging

logger = logging.getLogger(__name__)

_patched = False

def apply_asyncio_patch():
    global _patched
    if _patched:
        return
    if sys.platform != 'win32':
        return

    try:
        from asyncio.proactor_events import _ProactorBasePipeTransport
        
        orig_call_connection_lost = _ProactorBasePipeTransport._call_connection_lost

        def silence_event_loop_closed(self, *args, **kwargs):
            try:
                return orig_call_connection_lost(self, *args, **kwargs)
            except (ConnectionResetError, ConnectionAbortedError):
                # Suppress harmless connection reset/abort errors on Windows socket cleanup
                pass
            except OSError as e:
                # Suppress specific WinError codes:
                # 10054: Connection reset
                # 995: Operation aborted
                # 1225: Connection refused
                if getattr(e, "winerror", None) in (10054, 995, 1225):
                    pass
                else:
                    raise

        _ProactorBasePipeTransport._call_connection_lost = silence_event_loop_closed
        _patched = True
        print("[Asyncio Patch] Idempotently applied Windows ProactorEventLoop cleanup patch.", flush=True)
    except Exception as exc:
        logger.debug("Failed to apply Windows asyncio cleanup patch: %s", exc)
