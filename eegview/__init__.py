"""EEG recording viewer: data service.

The modules listed in WORKER_MODULES make up the service core. They run on Python 3.9+ with numpy only (pyarrow is
optional, for parquet), because the same code is sent to a remote worker process that has nothing else installed.
The remaining modules (registry, remote, server, model) run only in the local server process.
"""

__version__ = "0.1.0"

# Worker-side modules, sent to the remote worker as source (module name -> is package).
WORKER_MODULES = {
    "eegview": True,
    "eegview.cache": False,
    "eegview.errors": False,
    "eegview.frames": False,
    "eegview.edf": False,
    "eegview.montage": False,
    "eegview.dsp": False,
    "eegview.sources": False,
    "eegview.synthetic": False,
    "eegview.tiles": False,
    "eegview.qeeg": False,
    "eegview.service": False,
    "eegview.worker": False,
    "eegview.annotations": True,
    "eegview.annotations.base": False,
    "eegview.annotations.embedded": False,
    "eegview.annotations.seizures": False,
    "eegview.annotations.sleep": False,
    "eegview.annotations.clinical": False,
    "eegview.annotations.tuh": False,
    "eegview.annotations.generic": False,
}
