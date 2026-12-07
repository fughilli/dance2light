# Run a script with sounddevice finding nix's PortAudio (NixOS has no /usr/lib).
import ctypes.util, runpy, sys
_f = ctypes.util.find_library
PA = '/nix/store/fb5jkwf85cml2m2yiqld53nvir9y4zyv-portaudio-190700_20210406/lib/libportaudio.so.2'
ctypes.util.find_library = lambda n: PA if 'portaudio' in n else _f(n)
sys.argv = sys.argv[1:]
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name='__main__')
