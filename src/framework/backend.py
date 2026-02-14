import os
import sys

def load_backend():
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    build_dir = os.path.join(repo_root, "build")
    if build_dir not in sys.path:
        sys.path.append(build_dir)

    import gnr638_backend  # built by CMake into build/
    return gnr638_backend
