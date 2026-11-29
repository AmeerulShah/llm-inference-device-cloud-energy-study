"""Read Apple Silicon temperature sensors without sudo (IOHIDEventSystem, the same source macOS uses for thermal management).
Returns {sensor_name: deg C}. Used to log chip temperature with each measurement."""
import ctypes, ctypes.util
from ctypes import c_void_p, c_int, c_int32, c_int64, c_double, c_char_p, c_long
IOKit = ctypes.CDLL(ctypes.util.find_library("IOKit")); CF = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
CF.CFDictionaryCreateMutable.restype = c_void_p; CF.CFDictionaryCreateMutable.argtypes = [c_void_p, c_long, c_void_p, c_void_p]
CF.CFNumberCreate.restype = c_void_p; CF.CFNumberCreate.argtypes = [c_void_p, c_int, c_void_p]
CF.CFStringCreateWithCString.restype = c_void_p; CF.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_int]
CF.CFDictionarySetValue.argtypes = [c_void_p, c_void_p, c_void_p]
CF.CFArrayGetCount.restype = c_long; CF.CFArrayGetCount.argtypes = [c_void_p]
CF.CFArrayGetValueAtIndex.restype = c_void_p; CF.CFArrayGetValueAtIndex.argtypes = [c_void_p, c_long]
CF.CFStringGetCString.argtypes = [c_void_p, c_char_p, c_long, c_int]; CF.CFRelease.argtypes = [c_void_p]
IOKit.IOHIDEventSystemClientCreate.restype = c_void_p; IOKit.IOHIDEventSystemClientCreate.argtypes = [c_void_p]
IOKit.IOHIDEventSystemClientSetMatching.argtypes = [c_void_p, c_void_p]
IOKit.IOHIDEventSystemClientCopyServices.restype = c_void_p; IOKit.IOHIDEventSystemClientCopyServices.argtypes = [c_void_p]
IOKit.IOHIDServiceClientCopyProperty.restype = c_void_p; IOKit.IOHIDServiceClientCopyProperty.argtypes = [c_void_p, c_void_p]
IOKit.IOHIDServiceClientCopyEvent.restype = c_void_p; IOKit.IOHIDServiceClientCopyEvent.argtypes = [c_void_p, c_int64, c_int32, c_int64]
IOKit.IOHIDEventGetFloatValue.restype = c_double; IOKit.IOHIDEventGetFloatValue.argtypes = [c_void_p, c_int32]
kCFNumberSInt32Type, UTF8 = 3, 0x08000100
def _s(x): return CF.CFStringCreateWithCString(None, x.encode(), UTF8)
def _n(v): x = c_int32(v); return CF.CFNumberCreate(None, kCFNumberSInt32Type, ctypes.byref(x))
_client = None
def temps():
    global _client
    if _client is None:
        _client = IOKit.IOHIDEventSystemClientCreate(None)
        d = CF.CFDictionaryCreateMutable(None, 0, ctypes.addressof(c_void_p.in_dll(CF, "kCFTypeDictionaryKeyCallBacks")), ctypes.addressof(c_void_p.in_dll(CF, "kCFTypeDictionaryValueCallBacks")))
        CF.CFDictionarySetValue(d, _s("PrimaryUsagePage"), _n(0xff00)); CF.CFDictionarySetValue(d, _s("PrimaryUsage"), _n(5))
        IOKit.IOHIDEventSystemClientSetMatching(_client, d)
    svcs = IOKit.IOHIDEventSystemClientCopyServices(_client); out = {}
    if not svcs: return out
    for i in range(CF.CFArrayGetCount(svcs)):
        sc = CF.CFArrayGetValueAtIndex(svcs, i); nm = IOKit.IOHIDServiceClientCopyProperty(sc, _s("Product"))
        if not nm: continue
        buf = ctypes.create_string_buffer(128); CF.CFStringGetCString(nm, buf, 128, UTF8); CF.CFRelease(nm)
        ev = IOKit.IOHIDServiceClientCopyEvent(sc, 15, 0, 0)  # kIOHIDEventTypeTemperature
        if ev:
            out[buf.value.decode()] = round(IOKit.IOHIDEventGetFloatValue(ev, 15 << 16), 1); CF.CFRelease(ev)
    CF.CFRelease(svcs); return out
def summary():
    t = temps(); soc = [v for k, v in t.items() if "tdie" in k and -50 < v < 150]  # die sensors only (tdev entries read invalid values)
    return dict(t_max=max(soc) if soc else None, t_mean=round(sum(soc) / len(soc), 1) if soc else None, n=len(soc))
if __name__ == "__main__":
    t = temps(); print(len(t), "sensors"); print(sorted(t.items())[:40]); print(summary())
