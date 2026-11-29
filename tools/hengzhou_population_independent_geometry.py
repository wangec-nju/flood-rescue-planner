"""Independent planar clipping primitives for later population-output audit.
No Shapely or producer imports. Coordinates are EPSG:32649 metres.
"""
import math


def area(polygon):
    if len(polygon) < 3:
        return 0.0
    # Translation avoids subtraction of ~10^12 UTM coordinate products.
    x0,y0=polygon[0]
    points=[(x-x0,y-y0) for x,y in polygon]
    return abs(math.fsum(points[i][0]*points[(i+1)%len(points)][1]-points[(i+1)%len(points)][0]*points[i][1] for i in range(len(points))))/2


def clip_rect(polygon, xmin, ymin, xmax, ymax):
    result=list(polygon)
    for axis, bound, keep_greater in ((0,xmin,True),(0,xmax,False),(1,ymin,True),(1,ymax,False)):
        source=result; result=[]
        if not source: break
        previous=source[-1]
        previous_inside=(previous[axis]>=bound if keep_greater else previous[axis]<=bound)
        for point in source:
            inside=(point[axis]>=bound if keep_greater else point[axis]<=bound)
            if inside != previous_inside:
                fraction=(bound-previous[axis])/(point[axis]-previous[axis])
                crossing=[previous[i]+fraction*(point[i]-previous[i]) for i in range(2)]
                crossing[axis]=bound
                result.append(tuple(crossing))
            if inside: result.append(tuple(point))
            previous=point; previous_inside=inside
    return result


def projected_cell(row, col, transform, transformer, subdivisions=4):
    points=[]
    corners=[(col,row),(col+1,row),(col+1,row+1),(col,row+1)]
    for i,start in enumerate(corners):
        end=corners[(i+1)%4]
        for j in range(subdivisions):
            fraction=j/subdivisions
            xy=transform*(start[0]+fraction*(end[0]-start[0]),start[1]+fraction*(end[1]-start[1]))
            points.append(transformer.transform(*xy))
    return points


def allocate_cell(polygon, people, maps, transform, shape, target_window=None):
    """Sparse per-class mass/area for one actual source cell, optionally one unit."""
    import numpy as np
    h,w=shape
    top,bottom,left,right=(0,h,0,w) if target_window is None else target_window
    xs,ys=zip(*polygon)
    c0=max(left,math.floor((min(xs)-transform.c)/transform.a))
    c1=min(right,math.ceil((max(xs)-transform.c)/transform.a))
    r0=max(top,math.floor((transform.f-max(ys))/-transform.e))
    r1=min(bottom,math.ceil((transform.f-min(ys))/-transform.e))
    source_area=area(polygon)
    if not source_area>0: raise ValueError('source polygon has no area')
    mass=np.zeros((len(maps),256)); support=np.zeros_like(mass)
    for r in range(r0,r1):
        ymax=transform.f+r*transform.e
        for c in range(c0,c1):
            xmin=transform.c+c*transform.a
            overlap=area(clip_rect(polygon,xmin,ymax+transform.e,xmin+transform.a,ymax))
            if overlap:
                for k,image in enumerate(maps):
                    code=int(image[r,c]); support[k,code]+=overlap
                    mass[k,code]+=people*overlap/source_area
    return mass,support
