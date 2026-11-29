from pathlib import Path

def legacy_raster_dir(root, filename):
    """Return the collection directory, with support for older flat downloads."""
    collection = {
        's1_': 'observations/sentinel1',
        's2_': 'observations/sentinel2/support_package',
        'ls_': 'observations/landsat',
        'static_': 'reference/static',
        'hengzhou_worldpop_': 'exposure/population',
    }
    for prefix, subdir in collection.items():
        if filename.startswith(prefix):
            candidate = root / subdir
            if candidate.is_dir():
                return candidate
            break
    return root


def legacy_raster_path(root, filename):
    return legacy_raster_dir(root, filename) / filename


def legacy_raster_files(root):
    """List the rasters of the original audit, in either storage layout."""
    files = set(root.glob('*.tif'))
    for pattern in ('s1_*.tif', 's2_*.tif', 'ls_*.tif', 'static_*.tif',
                    'hengzhou_worldpop_*.tif'):
        directory = legacy_raster_dir(root, pattern)
        if directory != root:
            files.update(directory.glob(pattern))
    return sorted(files)
