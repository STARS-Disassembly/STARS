"""Versioned pure label predicates shared by capture/evaluation and VLM export."""
from bisect import bisect_left
import math

SCHEMA_ID='position_floor_rotation_right_closed.v1'
POSITION_EDGES=(.5,.8,1.,1.3,2.)
ROTATION_EDGES=(.5,1.,1.5)

def bin_index(value,edges):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:raise ValueError('normalized error must be finite and nonnegative')
    edges=tuple(edges)
    if not edges or any(not math.isfinite(x) or x<=0 for x in edges) or any(a>=b for a,b in zip(edges,edges[1:])):raise ValueError('strictly increasing positive bin edges required')
    return bisect_left(edges,float(value))

def position_eligibility(d_shape,error_base_z_m,floor_margin_m):
    for x in (d_shape,error_base_z_m,floor_margin_m):
        if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):raise ValueError('finite geometry values required')
    if d_shape<0 or floor_margin_m<=0:raise ValueError('invalid geometry scales')
    return max(float(d_shape),max(0.,-float(error_base_z_m))/float(floor_margin_m))

def inside(d_shape,rotation_error_rad,rotation_tolerance_rad,error_base_z_m,floor_margin_m):
    d=position_eligibility(d_shape,error_base_z_m,floor_margin_m)
    if not math.isfinite(rotation_error_rad) or rotation_error_rad<0 or not math.isfinite(rotation_tolerance_rad) or rotation_tolerance_rad<=0:raise ValueError('invalid rotation values')
    return d<=1. and rotation_error_rad<=rotation_tolerance_rad
