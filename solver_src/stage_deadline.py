"""Hard deadline for optional design stages (V1.0).

Some optional stages (the fixed-pole design search, the tight-family search) consist of a few
very long exact computations, so a budget checked only between candidates can overrun by more
than the whole run's time limit.  ``deadline(seconds)`` interrupts the running Python code in
the calling thread when the budget expires by raising ``StageTimeout`` there.  The callers catch
it like any other failure of an optional stage and keep the already verified observer, so no
certified result is ever lost.  Works on macOS, Windows and Linux (no signals needed).
"""
import contextlib
import ctypes
import threading


class StageTimeout(BaseException):
    """Raised inside an optional stage when its time budget has expired.
    A BaseException (like KeyboardInterrupt), so generic `except Exception` handlers inside
    the stage cannot swallow it; the stage callers catch it explicitly."""


class _Handle:
    """Returned by ``deadline``.  ``fired`` tells a handler whether a StageTimeout it caught came
    from this deadline; if not, it belongs to an enclosing deadline and must be re-raised."""
    fired = False


@contextlib.contextmanager
def deadline(seconds):
    handle = _Handle()
    if seconds is None or seconds <= 0:
        yield handle
        return
    tid = ctypes.c_ulong(threading.get_ident())
    lock = threading.Lock()
    state = {'active': True, 'fired': False}

    stop = threading.Event()

    def watchdog():
        # fire at the deadline, then again every 2 s in case an inner broad `except` swallowed it
        wait = seconds
        while not stop.wait(wait):
            with lock:
                if not state['active']:
                    return
                state['fired'] = True
                handle.fired = True
                ctypes.pythonapi.PyThreadState_SetAsyncExc(tid, ctypes.py_object(StageTimeout))
            wait = 2.0

    th = threading.Thread(target=watchdog, daemon=True)
    th.start()
    try:
        yield handle
    finally:
        with lock:
            state['active'] = False
            stop.set()
            if state['fired']:
                # clear an exception that was scheduled but not yet delivered
                ctypes.pythonapi.PyThreadState_SetAsyncExc(tid, None)
