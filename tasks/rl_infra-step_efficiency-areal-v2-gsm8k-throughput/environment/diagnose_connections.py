"""Optional unscored controller diagnostic; never enable in calibrated arms.

Record exception class chains and code locations while the existing workflow
warning is emitted. Do not serialize messages, arguments, locals, requests,
headers or exception repr: those can contain credentials or prompt content.
This observes only the controller process, not remote gateway/worker exceptions.
"""
import argparse
import json
from pathlib import Path
import runpy
import sys
import threading
import time


def exception_chain(exc):
    result, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        frames = []
        tb = exc.__traceback__
        while tb is not None:
            frames.append(dict(file=Path(tb.tb_frame.f_code.co_filename).name,
                               function=tb.tb_frame.f_code.co_name, line=tb.tb_lineno))
            tb = tb.tb_next
        result.append(dict(module=type(exc).__module__, type=type(exc).__name__,
                           frames=frames))
        exc = exc.__cause__ if exc.__cause__ is not None else (
            None if exc.__suppress_context__ else exc.__context__)
    return result


class ErrorObserver:
    def __init__(self, output):
        self.output = output
        self.lock = threading.Lock()

    def filter(self, record):
        # Match the literal format string, without interpolating its arguments.
        if isinstance(record.msg, str) and record.msg.startswith('Agent task failed'):
            event = dict(time_unix=time.time(), diagnostic_only=True,
                         exceptions=exception_chain(sys.exc_info()[1]))
            with self.lock:
                self.output.write(json.dumps(event) + '\n')
                self.output.flush()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--driver', type=Path, required=True)
    parser.add_argument('driver_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    # Import the same module/logger object used by the controller. No source
    # checkout or shared environment is changed by this diagnostic wrapper.
    from areal.v2.inference_service.controller.workflow import logger
    with args.output.open('x', buffering=1) as output:
        observer = ErrorObserver(output)
        logger.addFilter(observer)
        prior_argv = sys.argv
        try:
            forwarded = args.driver_args
            if forwarded[:1] == ['--']:
                forwarded = forwarded[1:]
            sys.argv = [str(args.driver), *forwarded]
            runpy.run_path(str(args.driver), run_name='__main__')
        finally:
            sys.argv = prior_argv
            logger.removeFilter(observer)


if __name__ == '__main__':
    main()
